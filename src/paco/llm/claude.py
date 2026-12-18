"""The Anthropic client: PACo's ChatModel protocol over Anthropic's own
API, for Claude, beside the client of OpenAI's chat API (paco.llm.model). The host and PACo's agent
write the conversation in OpenAI's format; this client reads it into Anthropic's: the system prompt
apart, each call a tool_use block, each result a tool_result block in the user's next message, the
figures that follow a result inside it (Anthropic's API takes images in a tool's result, OpenAI's
in user messages only).

What Claude's API adds, used here:

- Prompt caching: the tools, the system prompt, the conversation's first turn and the whole
  conversation, to its last message, are marked for the cache, so that each call reads back all
  the one before it sent, each part written to the cache once; the host keeps the prompt's
  beginning the same from call to call. On Anthropic's own
  API the fixed parts (the tools, the system prompt, the first turn) are kept an hour: a tool that
  runs longer than the cache's 5 minutes leaves them read back.
- Thinking as the model takes it, which the models API says: adaptive where it can, else a budget
  of tokens; off as the model turns it off (disabled, or between tools where it refuses that); its
  blocks given back unchanged with the calls they led to, as the API asks within a tool loop. The
  same API says the model's context.

Its errors are raised as the OpenAI SDK's of the same kind, which the host tells apart."""

import json
import logging
import re
from collections.abc import Awaitable, Callable, Sequence
from typing import Any, cast

import anthropic
import anyio
import openai
from anthropic import AsyncAnthropic, omit
from anthropic.types import (
    Message,
    MessageParam,
    ModelCapabilities,
    StopReason,
    TextBlockParam,
    ThinkingConfigParam,
    ToolChoiceParam,
    ToolParam,
    Usage,
)
from openai.types.chat import ChatCompletionFunctionToolParam, ChatCompletionMessageParam

from paco.llm.protocol import RECONNECT_S, Ending, Reply, ToolCall
from paco.llm.reconnecting import reconnecting

logger = logging.getLogger(__name__)

# The tokens of a reply, its thinking included: past some 21 000 the SDK asks for a stream.
REPLY_TOKENS = 16_000
# Thinking's budget, where the model takes a budget rather than adaptive thinking.
THINKING_TOKENS = 8_000
CACHED: dict[str, Any] = {"type": "ephemeral"}
# The parts of the prompt fixed for a phase, kept an hour where the API takes it.
FIXED: dict[str, Any] = {"type": "ephemeral", "ttl": "1h"}
_DATA_URL = re.compile(r"data:(?P<type>[\w/+.-]+);base64,(?P<data>.+)", re.DOTALL)
# The OpenAI SDK's errors, by the status Anthropic's API answered.
_STATUS: dict[int, type[openai.APIStatusError]] = {
    400: openai.BadRequestError,
    401: openai.AuthenticationError,
    403: openai.PermissionDeniedError,
    404: openai.NotFoundError,
    409: openai.ConflictError,
    422: openai.UnprocessableEntityError,
    429: openai.RateLimitError,
}
# How a reply ended, by the stop_reason Anthropic's API gives; None for a turn paused (a server
# tool's, which this client offers none of).
_ENDINGS: dict[StopReason, Ending] = {
    "end_turn": "complete",
    "stop_sequence": "complete",
    "tool_use": "complete",
    "max_tokens": "cut",
    "model_context_window_exceeded": "cut",
    "refusal": "refused",
}


class AnthropicChat:
    """Claude through Anthropic's API, as PACo's ChatModel: `thinking` unless a call says
    otherwise, at the model's own effort. A server that refuses or drops the connection is asked
    again for up to `reconnect_s`, waiting with `sleep`, as the other client does. `hour`: the
    prompt's fixed parts cached an hour (Anthropic's own API), else 5 minutes as every part."""

    def __init__(
        self,
        client: AsyncAnthropic,
        model: str,
        *,
        thinking: bool = True,
        reconnect_s: float = RECONNECT_S,
        sleep: Callable[[float], Awaitable[None]] = anyio.sleep,
        hour: bool = False,
    ) -> None:
        self._client = client
        self._fixed = FIXED if hour else CACHED
        self.name = model
        # The model's context, as the models API says it once asked (None: not said).
        self.context: int | None = None
        self.thinking = thinking
        self._reconnect_s = reconnect_s
        self._sleep = sleep
        # What the models API says of the model, asked once: None when it did not answer.
        self._asked = False
        self._describing: anyio.Lock | None = None
        self._capabilities: ModelCapabilities | None = None
        self._max_tokens: int | None = None
        # Each reply that made calls, its content blocks as they came, by each call's id.
        self._replies: dict[str, list[dict[str, Any]]] = {}

    async def aclose(self) -> None:
        """Close the client's connections, in the loop it ran in: left to close itself once
        collected, it fails there, its loop gone."""
        await self._client.close()

    async def __call__(
        self,
        messages: list[ChatCompletionMessageParam],
        tools: list[ChatCompletionFunctionToolParam],
        *,
        thinking: bool | None = None,
    ) -> Reply:
        """The model's reply to `messages`, offered `tools`, one call a reply at most. It thinks
        first if `thinking` says so (None: the client's own)."""
        await self._described()
        think = self.thinking if thinking is None else thinking
        system, turns = self._converted(messages)
        offered = _tools(tools, self._fixed)
        choice: ToolChoiceParam = {"type": "auto", "disable_parallel_tool_use": True}
        config = self._thinking(think)
        response = await self._create(
            lambda: self._client.messages.create(
                model=self.name,
                max_tokens=self._tokens(REPLY_TOKENS),
                system=system,
                messages=turns,
                tools=offered or omit,
                tool_choice=choice if offered else omit,
                thinking=config if config is not None else omit,
            )
        )
        calls = tuple(
            ToolCall(id=block.id, name=block.name, arguments=json.dumps(block.input))
            for block in response.content
            if block.type == "tool_use"
        )
        if calls:
            kept = [block.model_dump(mode="json", exclude_none=True) for block in response.content]
            self._replies |= dict.fromkeys((call.id for call in calls), kept)
        prompt, cached, completion = _tokens(response.usage)
        stop = response.stop_reason
        return Reply(
            content=_text(response),
            tool_calls=calls,
            ending=_ENDINGS.get(stop) if stop is not None else None,
            prompt_tokens=prompt,
            completion_tokens=completion,
            cached_tokens=cached,
        )

    async def _described(self) -> None:
        """The model's capabilities, its context and its most tokens, from the models API, asked
        once, calls
        made at once waiting for that answer; its defaults where the API does not say (a proxy
        that does not serve it)."""
        if self._asked:
            return
        if self._describing is None:
            self._describing = anyio.Lock()
        async with self._describing:
            if self._asked:
                return
            try:
                info = await self._client.models.retrieve(self.name)
            except anthropic.APIError as error:
                logger.warning(
                    "Anthropic's models API did not describe %s (%s): its defaults are used",
                    self.name,
                    error,
                )
                return
            finally:
                self._asked = True
            self._capabilities = info.capabilities
            self.context = info.max_input_tokens
            self._max_tokens = info.max_tokens

    def _thinking(self, think: bool) -> ThinkingConfigParam | None:
        """Thinking as the model takes it: adaptive where it can, else a budget; off where it
        can be turned off, disabled or else between tools (Claude Sonnet 5.5 refuses disabled);
        None (the model's default) where the models API did not say."""
        capabilities = self._capabilities
        if capabilities is None:
            return None
        kinds = capabilities.thinking.types
        if think and capabilities.thinking.supported:
            if kinds.adaptive.supported:
                return {"type": "adaptive"}
            if kinds.enabled.supported:
                budget = max(1_024, min(THINKING_TOKENS, self._tokens(REPLY_TOKENS) // 2))
                return {"type": "enabled", "budget_tokens": budget}
            return None
        if not think and kinds.disabled.supported:
            return {"type": "disabled"}
        if not think and kinds.between_tools.supported:
            return {"type": "between_tools"}
        return None

    def _tokens(self, wanted: int) -> int:
        return min(wanted, self._max_tokens) if self._max_tokens else wanted

    async def _create(self, request: Callable[[], Awaitable[Message]]) -> Message:
        """`request`'s message; its errors raised as the OpenAI SDK's, asked again while the
        server refuses or drops the connection."""

        async def create() -> Message:
            try:
                return await request()
            except anthropic.APIError as error:
                raise as_openai(error) from error

        return await reconnecting(create, self._client.base_url, self._reconnect_s, self._sleep)

    def _converted(
        self, messages: list[ChatCompletionMessageParam]
    ) -> tuple[list[TextBlockParam], list[MessageParam]]:
        """`messages`, in OpenAI's format, as Anthropic's API takes them: the system prompt, and
        the turns, a role's messages in a row merged into one, each result first in its turn,
        the cache marked at the end of the system prompt and of the first turn (fixed for the
        phase), and at the end of the last message: the next call reads the whole conversation
        back."""
        system: list[dict[str, Any]] = []
        turns: list[dict[str, Any]] = []
        previous = ""
        for message in cast(list[dict[str, Any]], messages):
            role = str(message["role"])
            content = message.get("content")
            if role in ("system", "developer"):
                if text := _plain(content):
                    system.append({"type": "text", "text": text})
            elif role == "assistant":
                _join(turns, "assistant", self._assistant(message))
            elif role == "tool":
                result = {
                    "type": "tool_result",
                    "tool_use_id": str(message["tool_call_id"]),
                    "content": _plain(content) or "(empty)",
                }
                _join(turns, "user", [result])
            elif previous == "tool" and isinstance(content, list) and turns:
                # The figures that follow a result: inside it.
                last = cast(dict[str, Any], turns[-1]["content"][-1])
                if last.get("type") == "tool_result":
                    said = last["content"]
                    blocks = [{"type": "text", "text": said}] if isinstance(said, str) else said
                    last["content"] = [*blocks, *_user(content)]
                else:
                    _join(turns, "user", _user(content))
            else:
                _join(turns, "user", _user(content))
            previous = role
        if system:
            system[-1]["cache_control"] = self._fixed
        if len(turns) > 1 and turns[0]["role"] == "user":
            turns[0]["content"][-1]["cache_control"] = self._fixed
        if turns:
            turns[-1]["content"][-1]["cache_control"] = CACHED
        return cast(list[TextBlockParam], system), cast(list[MessageParam], turns)

    def _assistant(self, message: dict[str, Any]) -> list[dict[str, Any]]:
        """An assistant message as content blocks: the reply as it came when this client made it
        (its thinking given back with its calls), else its text and calls."""
        calls = cast(list[dict[str, Any]], message.get("tool_calls") or [])
        if calls and (kept := self._replies.get(str(calls[0]["id"]))) is not None:
            return [dict(block) for block in kept]
        blocks: list[dict[str, Any]] = []
        if text := _plain(message.get("content")).strip():
            blocks.append({"type": "text", "text": text})
        for call in calls:
            function = cast(dict[str, Any], call["function"])
            blocks.append(
                {
                    "type": "tool_use",
                    "id": str(call["id"]),
                    "name": str(function["name"]),
                    "input": _input(function.get("arguments")),
                }
            )
        return blocks


def as_openai(error: anthropic.APIError) -> openai.APIError:
    """`error` as the OpenAI SDK's error of the same kind."""
    if isinstance(error, anthropic.APITimeoutError):
        return openai.APITimeoutError(request=error.request)
    if isinstance(error, anthropic.APIConnectionError):
        return openai.APIConnectionError(message=error.message, request=error.request)
    if isinstance(error, anthropic.APIStatusError):
        status = error.status_code
        default = openai.InternalServerError if status >= 500 else openai.APIStatusError
        return _STATUS.get(status, default)(error.message, response=error.response, body=error.body)
    return openai.APIError(error.message, error.request, body=error.body)


def _tools(
    tools: Sequence[ChatCompletionFunctionToolParam], cached: dict[str, Any] = CACHED
) -> list[ToolParam]:
    """The tools as Anthropic's API takes them, the last marked for the cache (`cached`)."""
    converted: list[dict[str, Any]] = []
    for tool in tools:
        function = cast(dict[str, Any], tool["function"])
        converted.append(
            {
                "name": function["name"],
                "description": function.get("description") or "",
                "input_schema": function.get("parameters") or {"type": "object", "properties": {}},
            }
        )
    if converted:
        converted[-1]["cache_control"] = cached
    return cast(list[ToolParam], converted)


def _join(turns: list[dict[str, Any]], role: str, blocks: list[dict[str, Any]]) -> None:
    """`blocks` added to the turns: into the last one when it is `role`'s, the results first."""
    if not blocks:
        return
    if not turns or turns[-1]["role"] != role:
        turns.append({"role": role, "content": blocks})
        return
    merged = [*turns[-1]["content"], *blocks]
    results = [block for block in merged if block.get("type") == "tool_result"]
    turns[-1]["content"] = results + [
        block for block in merged if block.get("type") != "tool_result"
    ]


def _user(content: object) -> list[dict[str, Any]]:
    """A user message's content as blocks: its text, and its images from their data URLs."""
    if isinstance(content, str):
        return [{"type": "text", "text": content}] if content.strip() else []
    blocks: list[dict[str, Any]] = []
    for part in cast(list[dict[str, Any]], content or []):
        if part.get("type") == "text" and str(part.get("text") or "").strip():
            blocks.append({"type": "text", "text": str(part["text"])})
        elif part.get("type") == "image_url":
            url = str(cast(dict[str, Any], part["image_url"])["url"])
            if (found := _DATA_URL.fullmatch(url)) is not None:
                source = {"type": "base64", "media_type": found["type"], "data": found["data"]}
            else:
                source = {"type": "url", "url": url}
            blocks.append({"type": "image", "source": source})
    return blocks


def _plain(content: object) -> str:
    """A message's text: its string, or its text parts."""
    if isinstance(content, str):
        return content
    parts = cast(list[dict[str, Any]], content or [])
    return "\n".join(str(part.get("text") or "") for part in parts if part.get("type") == "text")


def _input(arguments: object) -> dict[str, Any]:
    """A call's arguments as a tool_use's input: an object, empty when they did not parse."""
    try:
        parsed = json.loads(str(arguments or "{}"))
    except json.JSONDecodeError:
        return {}
    return cast(dict[str, Any], parsed) if isinstance(parsed, dict) else {}


def _text(response: Message) -> str:
    return "\n".join(block.text for block in response.content if block.type == "text").strip()


def _tokens(usage: Usage) -> tuple[int, int, int]:
    """The prompt tokens the model read (those read from the cache and written to it included),
    those read from the cache, and the tokens it wrote."""
    read = usage.cache_read_input_tokens or 0
    written = usage.cache_creation_input_tokens or 0
    return usage.input_tokens + read + written, read, usage.output_tokens

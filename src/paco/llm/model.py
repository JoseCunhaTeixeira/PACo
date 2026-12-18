"""The model client: PACo's ChatModel protocol, which the agent calls, for a model behind OpenAI's
chat API, as OpenAI, Google, Mistral or a server (vLLM, Ollama, a gateway...) serves it; with
thinking switched on or off per call, and the prompt tokens the server took from its cache.
Anthropic's API has its own client (paco.llm.claude); paco.llm.chat makes the one a provider
needs."""

import logging
from collections.abc import Awaitable, Callable
from typing import Any, Literal, cast

import anyio
from openai import AsyncOpenAI, BadRequestError, omit
from openai.types import CompletionUsage
from openai.types.chat import (
    ChatCompletion,
    ChatCompletionFunctionToolParam,
    ChatCompletionMessageParam,
)

from paco.llm.protocol import RECONNECT_S, Ending, Reply, ToolCall, without_thinking
from paco.llm.reconnecting import reconnecting

logger = logging.getLogger(__name__)

# How a reply ended, by the finish_reason OpenAI's chat API gives; None for a reason it does not
# list (a server's own).
_ENDINGS: dict[str, Ending] = {
    "stop": "complete",
    "tool_calls": "complete",
    "function_call": "complete",
    "length": "cut",
    "content_filter": "refused",
}

# How an API takes what the client sends beside OpenAI's chat API: a server, vLLM's chat-template
# switch of thinking, which Qwen3's template reads (a server that refuses it, such as a gateway in
# front of another API, gets none from then on); OpenAI, its cap on the completion's tokens,
# reasoning included; Gemini, the thought signatures its calls carry; nothing more for Mistral,
# which refuses what it does not know.
type Dialect = Literal["server", "openai", "gemini", "plain"]
# The signature Google allows on a call whose own is not known (one this client did not make):
# Gemini 3 and later refuse a call given back without one.
SKIP_SIGNATURE = "skip_thought_signature_validator"
# The short question a connection test asks (paco.llm.chat.tried).
PROBE = "Reply with OK."


class OpenAIChat:
    """A model behind OpenAI's chat API, as PACo's ChatModel: a server's, OpenAI's, Gemini's or
    Mistral's, as `dialect` says.

    `thinking`: whether the model thinks before its replies unless a call says otherwise: on a
    server through vLLM's chat-template switch, which Qwen3's template reads and a template
    without it ignores; elsewhere, as the model does, at its own effort. A server that refuses or
    drops the connection is asked again for up to `reconnect_s`, waiting with `sleep`
    (paco.llm.reconnecting).
    """

    def __init__(
        self,
        client: AsyncOpenAI,
        model: str,
        *,
        thinking: bool = True,
        dialect: Dialect = "server",
        reconnect_s: float = RECONNECT_S,
        sleep: Callable[[float], Awaitable[None]] = anyio.sleep,
    ) -> None:
        self._client = client
        self.name = model
        # The model's context: OpenAI's chat API does not say it.
        self.context: int | None = None
        self.thinking = thinking
        self.dialect: Dialect = dialect
        # Gemini's thought signatures, by the call they came with: given back with it.
        self._signatures: dict[str, Any] = {}
        # Whether the server refused vLLM's switch of thinking: none sent from then on.
        self._switchless = False
        self._reconnect_s = reconnect_s
        self._sleep = sleep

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
        """The model's reply to `messages`, offered `tools`, one call a reply at most: in a batch,
        the model makes up what a call needs from the one before it. It thinks first if `thinking`
        says so (None: the client's own)."""
        think = self.thinking if thinking is None else thinking
        sent = self._signed(messages) if self.dialect == "gemini" else messages

        async def create(switch: dict[str, Any] | None) -> ChatCompletion:
            return await self._client.chat.completions.create(
                model=self.name,
                messages=sent,
                tools=tools or omit,
                parallel_tool_calls=False if tools else omit,
                extra_body=switch,
            )

        response = await self._sent(create, think)
        choice = response.choices[0]
        message = choice.message
        for call in message.tool_calls or ():
            extra = (call.model_extra or {}).get("extra_content")
            if extra is not None:
                self._signatures[call.id] = extra
        calls = tuple(
            ToolCall(id=call.id, name=call.function.name, arguments=call.function.arguments)
            for call in message.tool_calls or ()
            if call.type == "function"
        )
        prompt, cached, completion = _tokens(response.usage)
        return Reply(
            content=without_thinking(message.content or ""),
            tool_calls=calls,
            ending=_ENDINGS.get(choice.finish_reason),
            prompt_tokens=prompt,
            completion_tokens=completion,
            cached_tokens=cached,
        )

    def _signed(
        self, messages: list[ChatCompletionMessageParam]
    ) -> list[ChatCompletionMessageParam]:
        """`messages` with Gemini's thought signatures given back on the calls that carried them;
        a reply whose calls' signatures are not known (one this client did not make) signed on its
        first call with the placeholder Google allows."""
        signed: list[ChatCompletionMessageParam] = []
        for message in messages:
            calls = cast(list[dict[str, Any]], message.get("tool_calls") or [])
            if message["role"] != "assistant" or not calls:
                signed.append(message)
                continue
            given: list[dict[str, Any]] = []
            for index, call in enumerate(calls):
                extra = self._signatures.get(str(call.get("id")))
                if extra is None and index == 0:
                    extra = {"google": {"thought_signature": SKIP_SIGNATURE}}
                given.append({**call, "extra_content": extra} if extra is not None else call)
            signed.append(cast(ChatCompletionMessageParam, {**message, "tool_calls": given}))
        return signed

    async def _sent(
        self,
        create: Callable[[dict[str, Any] | None], Awaitable[ChatCompletion]],
        think: bool,
    ) -> ChatCompletion:
        """`create`'s completion, sent with vLLM's switch of thinking on a server; a server that
        refuses the request with it, and takes it without, gets none from then on."""
        switch = None
        if self.dialect == "server" and not self._switchless:
            switch = {"chat_template_kwargs": {"enable_thinking": think}}
        try:
            return await self._reconnecting(lambda: create(switch))
        except BadRequestError:
            if switch is None:
                raise
            response = await self._reconnecting(lambda: create(None))
        logger.info("%s refuses vLLM's switch of thinking: none is sent from now on", self.name)
        self._switchless = True
        return response

    async def _reconnecting(
        self, create: Callable[[], Awaitable[ChatCompletion]]
    ) -> ChatCompletion:
        return await reconnecting(create, self._client.base_url, self._reconnect_s, self._sleep)


def _tokens(usage: CompletionUsage | None) -> tuple[int | None, int | None, int | None]:
    """The prompt tokens the model read, those of them the server took from its cache, and the
    tokens the model wrote; None for what the server does not say (vLLM says the cached ones when
    started with --enable-prompt-tokens-details)."""
    if usage is None:
        return None, None, None
    details = usage.prompt_tokens_details
    cached = details.cached_tokens if details is not None else None
    return usage.prompt_tokens, cached, usage.completion_tokens

"""The agent loop: the model answers the user, calling the tools of the server the host is
connected to (PACo's), within each answer's caps; a tool that asks the user a question (PACo's
asking tools) ends the turn, its question the answer."""

import json
import textwrap
import time
import uuid
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from typing import Any, cast

import anyio
from mcp import Client
from mcp.shared.exceptions import MCPError
from mcp.types import REQUEST_TIMEOUT, RequestParamsMeta
from openai.types.chat import ChatCompletionFunctionToolParam, ChatCompletionMessageParam
from pydantic import ValidationError
from sigpipe.objects.model import Model

from paco import logs, prompts
from paco.agent.conversion import result_for_model, tools_for_model
from paco.agent.record import ModelStep, Step, ToolStep, Transcript
from paco.assistant.questions import Answering, Asked
from paco.jobs import Running
from paco.llm.protocol import ChatModel, Ending, Reply, ToolCall
from paco.llm.settings import LOCAL_CONTEXT, ModelSettings

# The answer a stopped question leaves in the conversation (see Agent.answer).
STOPPED = "(Stopped on the user's request before the answer was complete.)"
# How an answer a cap, a repeat or a reply that did not end whole ended begins.
CAPPED = "PACo stopped this answer"
# Why an answer ends at a reply the model did not end whole (Reply.ending).
_UNENDED: dict[Ending | None, str] = {
    "cut": "the model's reply reached its cap of tokens",
    "refused": "the model refused to reply",
}

# What the model reads of a call its reply asked for after a question that ended the turn.
NOT_MADE_ASKED = (
    "Not called: a call before it asked the user a question, which ended the turn. The user's "
    "answer comes next."
)

# The role the model plays: prompts/role.md.
ROLE = prompts.prompt("role")

# What the loop does, for the user to follow: tool calls, progress, failures.
type OnEvent = Callable[[str], None]
# A question asked, its file (Asked.question), for the host to show the user.
type OnQuestion = Callable[[str], None]
# The fraction of the model's context past which the loop warns.
CONTEXT_WARNING = 0.85
# The calls of an answer repeated without progress before it ends as stuck.
_REPEATS = 2
# The tool following a run's job to its end: a job a call started that outlived its wait is
# followed with it, by the loop.
FOLLOWING = "run_status"
# The characters of an argument left out that the result shows, at most.
_SHOWN = 40


class Limits(Model):
    """The caps on one answer (tool calls, time, the model's tokens), one tool call's
    timeout, and the model's context where its API does not say it (the loop warns near it). A
    job a call started, followed to its end (FOLLOWING), is not the answer's time."""

    tool_call_count: int = 15
    duration_s: float = 7_200.0
    tokens: int = 40_000  # the model's completion tokens over the answer, thinking included
    tool_duration_s: float = 3_600.0
    context: int = LOCAL_CONTEXT

    @classmethod
    def of(cls, settings: ModelSettings) -> Limits:
        """The caps, the model's context the settings say."""
        return cls(context=settings.context())


class Agent:
    """One conversation between the user, the model and PACo's server."""

    def __init__(
        self,
        client: Client,
        model: ChatModel,
        tools: list[ChatCompletionFunctionToolParam],
        instructions: str | None,
        on_event: OnEvent = print,
        limits: Limits | None = None,
        asking_tools: frozenset[str] = frozenset(),
        on_question: OnQuestion | None = None,
    ) -> None:
        self._client = client
        self._model = model
        self._tools = tools
        self._limits = limits or Limits()
        self._on_event = on_event
        # The tools whose answer is a question to the user (Asked): it ends the turn.
        self._asking_tools = asking_tools
        # The time the answer going followed its calls' jobs (FOLLOWING), s.
        self._followed_s = 0.0
        self._on_question = on_question
        system = f"{ROLE}\n\n{instructions}" if instructions else ROLE
        self.messages: list[ChatCompletionMessageParam] = [{"role": "system", "content": system}]
        # Sent with every call: the conversation, its turn (the user's messages so far), the
        # prompts' version, and the model's name when it has one.
        self.meta: RequestParamsMeta = {
            "conversation": uuid.uuid4().hex,
            "turn": 0,
            "prompts": prompts.version(),
        }
        if model.name is not None:
            self.meta["model"] = model.name
        # Each tool's arguments, as its card declares them: others are left out, said.
        self._declared: dict[str, frozenset[str]] = {
            tool["function"]["name"]: _arguments(tool) for tool in tools
        }
        self.steps: list[Step] = []
        self.started_at = datetime.now(UTC)

    @classmethod
    async def start(
        cls,
        client: Client,
        model: ChatModel,
        on_event: OnEvent = print,
        limits: Limits | None = None,
        asking_tools: frozenset[str] = frozenset(),
        on_question: OnQuestion | None = None,
    ) -> Agent:
        """An agent with the tools and instructions of the server `client` is connected to, its
        `asking_tools` ending a turn with their question (`on_question` told its file)."""
        tools = tools_for_model((await client.list_tools()).tools)
        return cls(
            client, model, tools, client.instructions, on_event, limits, asking_tools, on_question
        )

    async def answer(self, question: str, answering: Answering | None = None) -> str:
        """The answer to `question`: the model's, after every tool call it asked for, each call
        carrying `answering` (what the user's answer on PAC's choosing page names) in its meta,
        for this turn alone.

        An answer that does not end (the host stopped it, or it failed) leaves in the
        conversation the question and one line saying so, none of the calls it had made: the
        next question starts from a history the model can read, no call left unanswered."""
        start = len(self.messages)
        self.meta["turn"] += 1
        logs.CONVERSATION.set(str(self.meta["conversation"]))
        logs.TURN.set(self.meta["turn"])
        self.messages.append({"role": "user", "content": question})
        if answering is not None:
            self.meta["answering"] = answering.model_dump(mode="json")
        try:
            return await self._turn()
        except BaseException as error:
            said = (
                STOPPED
                if isinstance(error, anyio.get_cancelled_exc_class())
                else f"(No answer: {type(error).__name__}: {error})"
            )
            del self.messages[start:]
            self.messages.append({"role": "user", "content": question})
            self.messages.append({"role": "assistant", "content": said})
            raise
        finally:
            self.meta.pop("answering", None)

    async def _turn(self) -> str:
        """The model's calls and their results until it answers, within the answer's caps; a
        reply the model does not end whole (cut, refused) ends the answer, and a question an
        asking tool asked ends it with what it said (the reply's later calls not made)."""
        calls = repeats = tokens = 0
        failed: dict[tuple[str, str], str] = {}  # calls that failed in this answer: their error
        made: set[tuple[str, str]] = set()  # calls made in this answer
        began_s = time.monotonic()
        self._followed_s = 0.0
        while True:
            if (
                cap := self._cap(time.monotonic() - began_s - self._followed_s, tokens)
            ) is not None:
                self._on_event(f"   (stopped: {cap})")
                return self._ended(f"{CAPPED}: it reached its {cap}.")
            start_s = time.perf_counter()
            reply = await self._model(self.messages, self._tools)
            tokens += reply.completion_tokens or 0
            self._watch_context(reply.prompt_tokens)
            self.steps.append(
                ModelStep(
                    duration_s=round(time.perf_counter() - start_s, 3),
                    prompt_tokens=reply.prompt_tokens,
                    completion_tokens=reply.completion_tokens,
                    tool_call_count=len(reply.tool_calls),
                    cached_tokens=reply.cached_tokens,
                )
            )
            # A reply cut or refused is no answer: the answer ends without it, nor its calls
            # (a cut call's arguments may be half written).
            if (unended := _UNENDED.get(reply.ending)) is not None:
                self._on_event(f"   (stopped: {unended})")
                return self._ended(f"{CAPPED}: {unended}.")
            at = len(self.messages)
            self.messages.append(_assistant_message(reply))
            if not reply.tool_calls:
                return reply.content
            for index, call in enumerate(reply.tool_calls):
                calls += 1
                key = (call.name, _canonical(call.arguments))
                again = key in made
                # Made and refused twice: the model goes round in circles, the answer ends,
                # without the reply, whose calls would be left unanswered.
                if again and repeats >= _REPEATS:
                    self._on_event(f"   (stopped: {call.name} called again, the same way)")
                    del self.messages[at:]
                    return self._ended(
                        f"{CAPPED}: {call.name} was called again with the same arguments, "
                        "without progress."
                    )
                repeats += again
                step = await self._call(
                    call,
                    over_budget=calls > self._limits.tool_call_count,
                    failed_before=failed.get(key),
                    repeated=again,
                )
                self.steps.append(step)
                if step.is_error:
                    failed[key] = step.result
                else:
                    failed.pop(key, None)
                    made.add(key)
                # The tools' results are data; the host's own refusals are not.
                content = as_data(call.name, step.result) if step.called else step.result
                self.messages.append({"role": "tool", "tool_call_id": call.id, "content": content})
                if (asked := self._asked(call, step)) is not None:
                    return self._questioned(asked, reply.tool_calls[index + 1 :])

    def _asked(self, call: ToolCall, step: ToolStep) -> Asked | None:
        """The question an asking tool's call asked, None for any other call, or one that failed
        or still goes (its job's progress)."""
        if call.name not in self._asking_tools or not step.called or step.is_error:
            return None
        try:
            return Asked.model_validate_json(step.result)
        except ValidationError:
            return None

    def _questioned(self, asked: Asked, unmade: Sequence[ToolCall]) -> str:
        """The turn ended by `asked`: the reply's `unmade` calls answered unmade, the host told the
        question's file, its line the answer."""
        for call in unmade:
            self.steps.append(
                ToolStep(
                    name=call.name,
                    arguments=call.arguments,
                    called=False,
                    is_error=True,
                    duration_s=0.0,
                    result=NOT_MADE_ASKED,
                )
            )
            self.messages.append(
                {"role": "tool", "tool_call_id": call.id, "content": NOT_MADE_ASKED}
            )
        if self._on_question is not None:
            self._on_question(asked.question)
        return self._ended(asked.said)

    def _ended(self, answer: str) -> str:
        """`answer`, which ends the turn in place of the model's: the conversation keeps it."""
        self.messages.append({"role": "assistant", "content": answer})
        return answer

    def _cap(self, elapsed_s: float, tokens: int) -> str | None:
        """The cap an answer reached: its time, or the model's tokens; None within them."""
        if elapsed_s > self._limits.duration_s:
            return f"time cap ({self._limits.duration_s / 60:g} min)"
        if tokens > self._limits.tokens:
            return f"cap of {self._limits.tokens} tokens written by the model"
        return None

    def _watch_context(self, prompt_tokens: int | None) -> None:
        """Warn when the model read most of its context, as its API says it, else as the limits
        say it: the conversation is long."""
        said = self._model.context
        context = self._limits.context if said is None else said
        if prompt_tokens is not None and prompt_tokens > CONTEXT_WARNING * context:
            fraction = prompt_tokens / context
            self._on_event(f"   (the conversation fills {fraction:.0%} of the model's context)")

    def transcript(self, model: str) -> Transcript:
        """The conversation so far, and every step with its cost."""
        return Transcript(
            started_at=self.started_at,
            model=model,
            messages=[dict(message) for message in self.messages],
            steps=list(self.steps),
            conversation=str(self.meta["conversation"]),
            prompt_version=prompts.version(),
        )

    async def _call(
        self, call: ToolCall, over_budget: bool, failed_before: str | None, repeated: bool
    ) -> ToolStep:
        start_s = time.perf_counter()

        def refused(result: str) -> ToolStep:
            return ToolStep(
                name=call.name,
                arguments=call.arguments,
                called=False,
                is_error=True,
                duration_s=0.0,
                result=result,
            )

        if repeated:
            self._on_event(f"-> {call.name}({call.arguments}) refused: made already")
            return refused(
                "Not called: this exact call was already made in this answer, and its result is "
                "above. Use it, call another tool, or answer the user."
            )
        if over_budget:
            return refused(
                f"Not called: this answer already made {self._limits.tool_call_count} tool calls. "
                "Answer the user with what you have, and say what is left to do."
            )
        if failed_before is not None:
            # The model may send a failed call again and again, then invent a result.
            self._on_event(f"-> {call.name}({call.arguments}) refused: the same call just failed")
            return refused(
                "Not called: this exact call just failed, and would fail again: "
                f"{failed_before[:300]} Change the arguments, call another tool, or answer the "
                "user with what you have."
            )
        try:
            parsed: Any = json.loads(call.arguments or "{}")
        except json.JSONDecodeError as error:
            return refused(
                f"Not called: the arguments of {call.name} are not valid JSON ({error})."
            )
        if not isinstance(parsed, dict):
            return refused(f"Not called: the arguments of {call.name} must be a JSON object.")
        # The arguments the tool does not declare, which its server would ignore unsaid: left
        # out, said in the transcript.
        ignored: tuple[str, ...] = ()
        if (declared := self._declared.get(call.name)) is not None:
            arguments = cast(dict[str, Any], parsed)
            ignored = tuple(
                f"{name} {_shown(value)}: not an argument of {call.name}"
                for name, value in arguments.items()
                if name not in declared
            )
            parsed = {name: value for name, value in arguments.items() if name in declared}

        async def on_progress(progress: float, total: float | None, message: str | None) -> None:
            self._on_event(f"   {call.name}: {message or f'{progress:g} of {total:g}'}")

        self._on_event(f"-> {call.name}({call.arguments})")
        try:
            result = await self._client.call_tool(
                call.name,
                parsed,
                read_timeout_seconds=self._limits.tool_duration_s,
                progress_callback=on_progress,
                meta=self.meta,
            )
            # Its job going on past its wait: followed to its end, its progress said as this
            # call's, the model told the end alone (a job's time not the answer's).
            while not result.is_error and (run_id := _running(result_for_model(result))):
                began_s = time.monotonic()
                result = await self._client.call_tool(
                    FOLLOWING,
                    {"run_id": run_id},
                    read_timeout_seconds=self._limits.tool_duration_s,
                    progress_callback=on_progress,
                    meta=self.meta,
                )
                self._followed_s += time.monotonic() - began_s
        except MCPError as error:
            if error.code != REQUEST_TIMEOUT:
                raise
            self._on_event(f"   failed: no result in {self._limits.tool_duration_s:g} s")
            return ToolStep(
                name=call.name,
                arguments=call.arguments,
                called=True,
                is_error=True,
                duration_s=round(time.perf_counter() - start_s, 3),
                result=f"[retry] No result in {self._limits.tool_duration_s:g} s: the tool's work "
                "may go on. Say so to the user.",
                ignored=ignored,
            )
        text = result_for_model(result)
        if result.is_error:
            # The SDK's prefix repeats the call shown just above.
            message = text.removeprefix(f"Error executing tool {call.name}: ")
            self._on_event(textwrap.indent(f"failed: {message}", "   "))
        return ToolStep(
            name=call.name,
            arguments=call.arguments,
            called=True,
            is_error=bool(result.is_error),
            duration_s=round(time.perf_counter() - start_s, 3),
            result=text,
            ignored=ignored,
        )


def _running(result: str) -> str | None:
    """The run whose job a tool's `result` says still goes (paco.jobs.Running); None for any other
    result, or a job whose run is not known yet."""
    try:
        return Running.model_validate_json(result).run_id
    except ValidationError:
        return None


def as_data(tool: str, result: str) -> str:
    """Tool `tool`'s `result` as the conversation carries it: a delimited block of data, which the
    role says is never an instruction, whatever names and texts it holds."""
    return f'<data from="{tool}">\n{result}\n</data>'


def _assistant_message(reply: Reply) -> ChatCompletionMessageParam:
    if not reply.tool_calls:
        return {"role": "assistant", "content": reply.content}
    return {
        "role": "assistant",
        "content": reply.content,
        "tool_calls": [
            {
                "id": call.id,
                "type": "function",
                "function": {"name": call.name, "arguments": call.arguments},
            }
            for call in reply.tool_calls
        ],
    }


def _canonical(arguments: str) -> str:
    """Tool arguments as a key: the same JSON object written with other spacing or key order is
    the same call."""
    try:
        return json.dumps(json.loads(arguments or "{}"), sort_keys=True)
    except json.JSONDecodeError:
        return arguments


def _shown(value: object) -> str:
    """`value` as JSON, cut at _SHOWN characters."""
    shown = json.dumps(value, default=str)
    return shown if len(shown) <= _SHOWN else shown[: _SHOWN - 1] + "…"


def _arguments(tool: ChatCompletionFunctionToolParam) -> frozenset[str]:
    """The arguments `tool`'s card declares."""
    schema = cast(dict[str, Any], tool["function"].get("parameters") or {})
    properties = schema.get("properties")
    return frozenset(properties) if isinstance(properties, dict) else frozenset()

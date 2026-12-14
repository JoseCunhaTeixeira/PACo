"""The chat's agent (paco.agent): the model answers the user, calling the tools of the server the
host is connected to, within each answer's caps; on a scripted model and a small server in
memory."""

import json
import re
from typing import Any, cast

import anyio
import pytest
from mcp import Client
from mcp.server import MCPServer
from mcp.server.mcpserver import Context
from mcp.server.mcpserver.exceptions import ToolError
from mcp.shared.dispatcher import ProgressFnT
from mcp.shared.exceptions import MCPError
from mcp.types import REQUEST_TIMEOUT, CallToolResult
from openai.types.chat import ChatCompletionFunctionToolParam, ChatCompletionMessageParam

from paco import server
from paco.agent.loop import ROLE, STOPPED, Agent, Limits, as_data
from paco.agent.record import ModelStep, ToolStep
from paco.llm.protocol import Ending, Reply, ToolCall
from paco.prompts import prompt

# The workflow's tools, PACo's server's.
TOOLS = {"profiles", "settings", "run_workflow", "run_status", "stop_run", "runs", "invert_petro"}

# A tool's result as the conversation carries it (as_data): its tool, and the result.
DATA = re.compile(r'<data from="([^"]*)">\n(.*)\n</data>', re.DOTALL)

# A server with a few tools, in memory.
tools = MCPServer("tools", instructions="Add with add.")


@tools.tool()
def add(a: int, b: int) -> str:
    """a plus b."""
    return str(a + b)


@tools.tool()
def refuse(reason: str) -> str:
    """Fails, saying `reason`."""
    raise ToolError(reason)


@tools.tool()
def meta(ctx: Context) -> str:
    """The meta the call carried."""
    return json.dumps(ctx.request_context.meta or {}, sort_keys=True)


class ScriptedModel:
    """Stands in for the model: gives its replies in order, and keeps what it was sent."""

    def __init__(self, *replies: Reply, context: int | None = None) -> None:
        self._replies = list(replies)
        self.name: str | None = None  # a model behind a server names itself
        self.context = context  # the model's context, as its API says it
        self.seen: list[list[ChatCompletionMessageParam]] = []
        self.tools: list[ChatCompletionFunctionToolParam] = []

    async def __call__(
        self,
        messages: list[ChatCompletionMessageParam],
        tools: list[ChatCompletionFunctionToolParam],
        *,
        thinking: bool | None = None,  # noqa: ARG002
    ) -> Reply:
        self.seen.append(list(messages))
        self.tools = tools
        return self._replies.pop(0)


def _calls(*calls: tuple[str, dict[str, Any] | str], tokens: int | None = None) -> Reply:
    """A reply asking for tool calls, with their arguments as a dict, or as raw text."""
    return Reply(
        content="",
        tool_calls=tuple(
            ToolCall(
                id=f"call_{index}",
                name=name,
                arguments=arguments if isinstance(arguments, str) else json.dumps(arguments),
            )
            for index, (name, arguments) in enumerate(calls)
        ),
        completion_tokens=tokens,
    )


def _says(text: str, tokens: int | None = None) -> Reply:
    return Reply(content=text, tool_calls=(), completion_tokens=tokens)


def _converse(
    model: ScriptedModel, *questions: str, limits: Limits | None = None, on: MCPServer = tools
) -> tuple[list[str], Agent, list[str]]:
    """Questions to an agent on server `on`, in memory: the answers, the agent, and what the
    user saw of the tool calls."""
    events: list[str] = []

    async def conversation() -> tuple[list[str], Agent]:
        async with Client(on) as client:
            agent = await Agent.start(client, model, on_event=events.append, limits=limits)
            return [await agent.answer(question) for question in questions], agent

    answers, agent = anyio.run(conversation)
    return answers, agent, events


def _results(agent: Agent) -> list[str]:
    """The tool results the model read, out of their data blocks; a host's message as it is."""
    said = [str(message.get("content")) for message in agent.messages if message["role"] == "tool"]
    return [found.group(2) if (found := DATA.fullmatch(one)) else one for one in said]


def test_a_message_gets_the_model_s_answer_on_pacos_server() -> None:
    model = ScriptedModel(_says("Hello. Processing is in PAC's Active page."))

    (answer,), agent, events = _converse(model, "hello", on=server.server)

    assert answer == "Hello. Processing is in PAC's Active page."
    # Offered the workflow's tools, told how to use them by the server's instructions.
    assert {tool["function"]["name"] for tool in model.tools} == TOOLS and events == []
    assert model.seen[0] == [
        {"role": "system", "content": f"{ROLE}\n\n{prompt('instructions')}"},
        {"role": "user", "content": "hello"},
    ]
    assert [type(step) for step in agent.steps] == [ModelStep]


def test_the_agent_calls_tools_until_the_model_answers() -> None:
    model = ScriptedModel(_calls(("add", {"a": 2, "b": 3})), _says("2 and 3 make 5."))

    (answer,), agent, events = _converse(model, "What are 2 and 3?")

    assert answer == "2 and 3 make 5."
    # The server's cards and instructions reach the model.
    assert [tool["function"]["name"] for tool in model.tools] == ["add", "refuse", "meta"]
    assert model.seen[0][0] == {"role": "system", "content": f"{ROLE}\n\nAdd with add."}
    assert events == ['-> add({"a": 2, "b": 3})']
    # The result comes as data, which the role says is never an instruction.
    (tool_message,) = [message for message in agent.messages if message["role"] == "tool"]
    assert tool_message == {
        "role": "tool",
        "tool_call_id": "call_0",
        "content": as_data("add", "5"),
    }
    assert "<data>" in ROLE
    assert [type(step) for step in agent.steps] == [ModelStep, ToolStep, ModelStep]


def test_mistakes_go_back_to_the_model() -> None:
    model = ScriptedModel(
        _calls(("add", "{a: 2"), ("add", "[1]"), ("invent", {}), ("refuse", {"reason": "No."})),
        _says("Sorry."),
    )

    _, agent, events = _converse(model, "Add.")

    results = _results(agent)
    assert results[0].startswith("Not called: the arguments of add are not valid JSON")
    assert results[1] == "Not called: the arguments of add must be a JSON object."
    assert "invent" in results[2]
    assert results[3].endswith("No.")
    # The user sees the calls made, and why they failed; calls refused unmade stay silent.
    assert events[0] == "-> invent({})" and events[-1].endswith("No.")
    assert [step.is_error for step in agent.steps if isinstance(step, ToolStep)] == [True] * 4


def test_an_argument_the_tool_does_not_declare_is_left_out_and_said() -> None:
    model = ScriptedModel(_calls(("add", {"a": 2, "b": 3, "workers": 10})), _says("5."))

    _, agent, _ = _converse(model, "Add 2 and 3 on 10 workers.")

    (step,) = [step for step in agent.steps if isinstance(step, ToolStep)]
    assert (step.result, step.ignored) == ("5", ("workers 10: not an argument of add",))


def test_an_answer_has_a_tool_call_budget() -> None:
    model = ScriptedModel(
        _calls(("add", {"a": 1, "b": 1}), ("add", {"a": 2, "b": 2})), _says("Done.")
    )

    _, agent, _ = _converse(model, "Add twice.", limits=Limits(tool_call_count=1))

    assert _results(agent)[1] == (
        "Not called: this answer already made 1 tool calls. Answer the user with what you have, "
        "and say what is left to do."
    )


def test_a_call_that_just_failed_is_not_made_again() -> None:
    failing = _calls(("refuse", {"reason": "No."}))
    model = ScriptedModel(failing, failing, _says("It fails."))

    _, agent, _ = _converse(model, "Try.")

    first, second = _results(agent)
    assert first.endswith("No.")
    assert second.startswith("Not called: this exact call just failed, and would fail again")


def test_a_call_made_already_is_refused_and_a_third_ends_the_answer() -> None:
    again = _calls(("add", {"a": 1, "b": 2}))
    model = ScriptedModel(again, again, again, again)

    (answer,), agent, events = _converse(model, "Add.")

    made = [step for step in agent.steps if isinstance(step, ToolStep) and step.called]
    assert len(made) == 1
    assert all(text.startswith("Not called: this exact call") for text in _results(agent)[1:])
    assert events[-1] == "   (stopped: add called again, the same way)"
    assert answer == (
        "PACo stopped this answer: add was called again with the same arguments, without progress."
    )
    assert agent.messages[-1] == {"role": "assistant", "content": answer}


def test_an_answer_ended_by_a_repeat_leaves_no_call_unanswered() -> None:
    again = _calls(("add", {"a": 1, "b": 2}))
    both = _calls(("add", {"a": 2, "b": 2}), ("add", {"a": 1, "b": 2}))
    model = ScriptedModel(again, again, again, both)

    _converse_answers, agent, _ = _converse(model, "Add.")

    answered = {
        str(message.get("tool_call_id")) for message in agent.messages if message["role"] == "tool"
    }
    for message in agent.messages:
        if message["role"] == "assistant":
            for call in cast(list[dict[str, Any]], message.get("tool_calls") or []):
                assert call["id"] in answered


def test_every_call_carries_the_conversation_and_its_turn() -> None:
    model = ScriptedModel(
        _calls(("meta", {})), _says("Seen."), _calls(("meta", {})), _says("Seen again.")
    )
    model.name = "Qwen/Qwen3-14B-FP8"  # a model that names itself is named

    _, agent, _ = _converse(model, "Look.", "Look again.")

    first, second = (json.loads(result) for result in _results(agent))
    assert first["conversation"] == second["conversation"] == agent.meta["conversation"]
    assert (first["turn"], second["turn"]) == (1, 2)
    assert first["model"] == "Qwen/Qwen3-14B-FP8"
    assert first["prompts"].startswith("prompts-")


def test_an_answer_stops_at_its_caps() -> None:
    model = ScriptedModel(_calls(("add", {"a": 1, "b": 1}), tokens=30), _says("Never read."))

    (answer,), _, events = _converse(model, "Add.", limits=Limits(tokens=20))

    assert (
        answer == "PACo stopped this answer: it reached its cap of 20 tokens written by the model."
    )
    assert events[-1] == "   (stopped: cap of 20 tokens written by the model)"


@pytest.mark.parametrize(
    ("ending", "said"),
    [
        ("cut", "the model's reply reached its cap of tokens"),
        ("refused", "the model refused to reply"),
    ],
)
def test_a_reply_cut_or_refused_ends_the_answer_with_the_loops_line(
    ending: Ending, said: str
) -> None:
    # Half an answer and a call whose arguments the cap cut: neither the answer, nor made.
    cut = ToolCall(id="call_0", name="add", arguments='{"a": 1')
    model = ScriptedModel(Reply(content="2 and 3", tool_calls=(cut,), ending=ending))

    (answer,), agent, events = _converse(model, "What are 2 and 3?")

    assert answer == f"PACo stopped this answer: {said}."
    assert events == [f"   (stopped: {said})"]
    assert agent.messages[1:] == [
        {"role": "user", "content": "What are 2 and 3?"},
        {"role": "assistant", "content": answer},
    ]
    assert [type(step) for step in agent.steps] == [ModelStep]


def test_a_long_conversation_is_said() -> None:
    model = ScriptedModel(
        Reply(content="Yes.", tool_calls=(), prompt_tokens=900), _says("Still yes.")
    )

    _, _, events = _converse(model, "Long?", limits=Limits(context=1_000))

    assert events == ["   (the conversation fills 90% of the model's context)"]


def test_a_long_conversation_is_said_against_the_context_the_models_api_says() -> None:
    model = ScriptedModel(
        Reply(content="Yes.", tool_calls=(), prompt_tokens=900), _says("Still yes."), context=1_000
    )

    # The settings' context (assumed: they set none) gives way to the API's.
    _, _, events = _converse(model, "Long?", limits=Limits(context=1_000_000))

    assert events == ["   (the conversation fills 90% of the model's context)"]


class Endless:
    """Stands in for a server: every call outlives its timeout, or never ends."""

    def __init__(self, timeout: bool) -> None:
        self.timeout = timeout
        self.instructions = None

    async def call_tool(
        self,
        name: str,  # noqa: ARG002
        arguments: dict[str, Any],  # noqa: ARG002
        read_timeout_seconds: float | None = None,
        progress_callback: ProgressFnT | None = None,  # noqa: ARG002
        meta: dict[str, Any] | None = None,  # noqa: ARG002
    ) -> CallToolResult:
        if self.timeout:
            raise MCPError(REQUEST_TIMEOUT, f"no answer in {read_timeout_seconds} s")
        await anyio.sleep_forever()
        raise AssertionError  # never reached


def test_a_tool_call_has_a_timeout() -> None:
    model = ScriptedModel(_calls(("add", {"a": 1, "b": 1})), _says("The tool took too long."))
    events: list[str] = []
    agent = Agent(
        cast(Client, Endless(timeout=True)),
        model,
        [],
        None,
        events.append,
        Limits(tool_duration_s=2),
    )

    anyio.run(agent.answer, "Add.")

    (result,) = _results(agent)
    assert result.startswith("[retry] No result in 2 s")
    assert "   failed: no result in 2 s" in events


def test_an_answer_stopped_midway_leaves_a_conversation_the_model_can_read() -> None:
    model = ScriptedModel(_calls(("add", {"a": 1, "b": 1})))
    agent = Agent(cast(Client, Endless(timeout=False)), model, [], None, lambda _: None)

    async def ask() -> None:
        with anyio.move_on_after(0.5):
            await agent.answer("Add.")

    anyio.run(ask)

    # The call it had asked for, and its unanswered request, gone: the question and one line.
    assert agent.messages[1:] == [
        {"role": "user", "content": "Add."},
        {"role": "assistant", "content": STOPPED},
    ]


def test_an_answer_that_fails_leaves_the_question_and_why() -> None:
    class Broken(ScriptedModel):
        async def __call__(
            self,
            messages: list[ChatCompletionMessageParam],
            tools: list[ChatCompletionFunctionToolParam],
            *,
            thinking: bool | None = None,
        ) -> Reply:
            del messages, tools, thinking  # it fails whatever it is sent
            raise ConnectionError("the model's server is down")

    agent = Agent(cast(Client, Endless(timeout=True)), Broken(), [], None, lambda _: None)

    with pytest.raises(ConnectionError):
        anyio.run(agent.answer, "Hello?")

    assert agent.messages[1:] == [
        {"role": "user", "content": "Hello?"},
        {
            "role": "assistant",
            "content": "(No answer: ConnectionError: the model's server is down)",
        },
    ]


def test_the_transcript_holds_the_conversation_and_its_steps() -> None:
    model = ScriptedModel(_calls(("add", {"a": 2, "b": 3})), _says("5."))

    _, agent, _ = _converse(model, "Add.")

    transcript = agent.transcript("Qwen/Qwen3-14B-FP8")
    assert transcript.messages[-1] == {"role": "assistant", "content": "5."}
    assert [step.kind for step in transcript.steps] == ["model", "tool", "model"]
    assert transcript.conversation == agent.meta["conversation"]

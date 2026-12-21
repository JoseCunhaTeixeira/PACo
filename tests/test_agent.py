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
from scripted_model import ScriptedModel, asks_for, says

from paco import server
from paco.agent.loop import NOT_MADE_ASKED, ROLE, STOPPED, Agent, Limits, as_data
from paco.agent.record import ModelStep, ToolStep
from paco.assistant.questions import Asked
from paco.llm.protocol import Ending, Reply, ToolCall
from paco.prompts import prompt

# The assistant's tools, PACo's server's.
TOOLS = {
    "profiles",
    "settings",
    "run_status",
    "stop_run",
    "runs",
    "invert_petro",
    "guide",
    "start",
    "keep",
    "ask_again",
    "give",
    "fix_picks",
    "invert",
}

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


# A server whose tools ask the user, as the assistant's do: a question's file and what is said.
asking = MCPServer("asking")
QUESTION = "profile/assistant/1/questions/1.json"
SAID = "Window length, step 1 of 5: 4 rows at 12 places."
ASKING = frozenset({"start", "keep"})


@asking.tool()
def start(profile: str) -> Asked:
    """Asks the first step on `profile`."""
    return Asked(question=QUESTION.replace("profile", profile, 1), said=SAID)


@asking.tool()
def keep(row: int) -> Asked:
    """Keeps `row`, asking the next step; fails for a row the set does not hold."""
    if not 1 <= row <= 4:
        raise ToolError(f"Row {row}: the set has rows 1 to 4.")
    return Asked(question="profile/assistant/1/questions/2.json", said="Shots used, step 2 of 5.")


@asking.tool()
def going() -> dict[str, object]:
    """A job still going, as a waiting tool says it."""
    return {"run_id": None, "running": True, "progress": "imaging the mute set: 3 of 60"}


# A server whose tool's job outlives its wait, as the inversion's of a long profile does, run_status
# following it: still going twice, then ended; each call FOLLOW_S long.
jobs = MCPServer("jobs")
FOLLOWED: list[str] = []
FOLLOW_S = 0.2
RUNNING: dict[str, object] = {
    "run_id": "run_1",
    "running": True,
    "progress": "inverting the windows for Vs: 3 of 80",
}
ENDED: dict[str, object] = {"run_id": "run_1", "windows": 80}


@jobs.tool()
def invert() -> dict[str, object]:
    """Inverts the profile: its job still going as the tool stops waiting."""
    return RUNNING


@jobs.tool()
async def run_status(run_id: str, ctx: Context) -> dict[str, object]:
    """Where run `run_id` stands: going twice, then ended."""
    FOLLOWED.append(run_id)
    await ctx.report_progress(len(FOLLOWED), None, f"followed {len(FOLLOWED)}")
    await anyio.sleep(FOLLOW_S)
    return RUNNING if len(FOLLOWED) < 3 else ENDED


def _converse(
    model: ScriptedModel,
    *questions: str,
    limits: Limits | None = None,
    on: MCPServer = tools,
    asking_tools: frozenset[str] = frozenset(),
    asked: list[str] | None = None,
) -> tuple[list[str], Agent, list[str]]:
    """Questions to an agent on server `on`, in memory, `asking_tools` its tools that ask the
    user (each question's file put in `asked`): the answers, the agent, and what the user saw of
    the tool calls."""
    events: list[str] = []
    on_question = asked.append if asked is not None else None

    async def conversation() -> tuple[list[str], Agent]:
        async with Client(on) as client:
            agent = await Agent.start(
                client,
                model,
                on_event=events.append,
                limits=limits,
                asking_tools=asking_tools,
                on_question=on_question,
            )
            return [await agent.answer(question) for question in questions], agent

    answers, agent = anyio.run(conversation)
    return answers, agent, events


def _results(agent: Agent) -> list[str]:
    """The tool results the model read, out of their data blocks; a host's message as it is."""
    said = [str(message.get("content")) for message in agent.messages if message["role"] == "tool"]
    return [found.group(2) if (found := DATA.fullmatch(one)) else one for one in said]


def test_a_message_gets_the_model_s_answer_on_pacos_server() -> None:
    model = ScriptedModel(says("Hello. Processing is in PAC's Active page."))

    (answer,), agent, events = _converse(model, "hello", on=server.server)

    assert answer == "Hello. Processing is in PAC's Active page."
    # Offered the assistant's tools, told how to use them by the server's instructions.
    assert {tool["function"]["name"] for tool in model.tools} == TOOLS and events == []
    assert model.seen[0] == [
        {"role": "system", "content": f"{ROLE}\n\n{prompt('instructions')}"},
        {"role": "user", "content": "hello"},
    ]
    assert [type(step) for step in agent.steps] == [ModelStep]


def test_the_agent_calls_tools_until_the_model_answers() -> None:
    model = ScriptedModel(asks_for(("add", {"a": 2, "b": 3})), says("2 and 3 make 5."))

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
        asks_for(("add", "{a: 2"), ("add", "[1]"), ("invent", {}), ("refuse", {"reason": "No."})),
        says("Sorry."),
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
    model = ScriptedModel(asks_for(("add", {"a": 2, "b": 3, "workers": 10})), says("5."))

    _, agent, _ = _converse(model, "Add 2 and 3 on 10 workers.")

    (step,) = [step for step in agent.steps if isinstance(step, ToolStep)]
    assert (step.result, step.ignored) == ("5", ("workers 10: not an argument of add",))


def test_an_answer_has_a_tool_call_budget() -> None:
    model = ScriptedModel(
        asks_for(("add", {"a": 1, "b": 1}), ("add", {"a": 2, "b": 2})), says("Done.")
    )

    _, agent, _ = _converse(model, "Add twice.", limits=Limits(tool_call_count=1))

    assert _results(agent)[1] == (
        "Not called: this answer already made 1 tool calls. Answer the user with what you have, "
        "and say what is left to do."
    )


def test_a_call_that_just_failed_is_not_made_again() -> None:
    failing = asks_for(("refuse", {"reason": "No."}))
    model = ScriptedModel(failing, failing, says("It fails."))

    _, agent, _ = _converse(model, "Try.")

    first, second = _results(agent)
    assert first.endswith("No.")
    assert second.startswith("Not called: this exact call just failed, and would fail again")


def test_a_call_made_already_is_refused_and_a_third_ends_the_answer() -> None:
    again = asks_for(("add", {"a": 1, "b": 2}))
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
    again = asks_for(("add", {"a": 1, "b": 2}))
    both = asks_for(("add", {"a": 2, "b": 2}), ("add", {"a": 1, "b": 2}))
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
        asks_for(("meta", {})), says("Seen."), asks_for(("meta", {})), says("Seen again.")
    )
    model.name = "Qwen/Qwen3-14B-FP8"  # a model that names itself is named

    _, agent, _ = _converse(model, "Look.", "Look again.")

    first, second = (json.loads(result) for result in _results(agent))
    assert first["conversation"] == second["conversation"] == agent.meta["conversation"]
    assert (first["turn"], second["turn"]) == (1, 2)
    assert first["model"] == "Qwen/Qwen3-14B-FP8"
    assert first["prompts"].startswith("prompts-")


def test_an_answer_stops_at_its_caps() -> None:
    model = ScriptedModel(asks_for(("add", {"a": 1, "b": 1}), tokens=30), says("Never read."))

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
        Reply(content="Yes.", tool_calls=(), prompt_tokens=900), says("Still yes.")
    )

    _, _, events = _converse(model, "Long?", limits=Limits(context=1_000))

    assert events == ["   (the conversation fills 90% of the model's context)"]


def test_a_long_conversation_is_said_against_the_context_the_models_apisays() -> None:
    model = ScriptedModel(
        Reply(content="Yes.", tool_calls=(), prompt_tokens=900), says("Still yes."), context=1_000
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
    model = ScriptedModel(asks_for(("add", {"a": 1, "b": 1})), says("The tool took too long."))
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
    model = ScriptedModel(asks_for(("add", {"a": 1, "b": 1})))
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
    model = ScriptedModel(asks_for(("add", {"a": 2, "b": 3})), says("5."))

    _, agent, _ = _converse(model, "Add.")

    transcript = agent.transcript("Qwen/Qwen3-14B-FP8")
    assert transcript.messages[-1] == {"role": "assistant", "content": "5."}
    assert [step.kind for step in transcript.steps] == ["model", "tool", "model"]
    assert transcript.conversation == agent.meta["conversation"]


def test_an_asking_tool_ends_the_turn() -> None:
    model = ScriptedModel(asks_for(("start", {"profile": "profile"})))
    asked: list[str] = []

    (answer,), agent, events = _converse(
        model, "Process profile.", on=asking, asking_tools=ASKING, asked=asked
    )

    # The question is the answer: the model is not called again.
    assert answer == SAID and len(model.seen) == 1
    assert asked == [QUESTION]
    assert events == ['-> start({"profile": "profile"})']
    assert agent.messages[-1] == {"role": "assistant", "content": SAID}
    # The next turn reads the question's data, then the user's answer.
    assert _results(agent) == [Asked(question=QUESTION, said=SAID).model_dump_json()]


def test_a_reply_s_calls_after_a_question_are_not_made() -> None:
    model = ScriptedModel(asks_for(("start", {"profile": "profile"}), ("keep", {"row": 2})))
    asked: list[str] = []

    (answer,), agent, events = _converse(
        model, "Process profile, keep row 2.", on=asking, asking_tools=ASKING, asked=asked
    )

    assert answer == SAID and asked == [QUESTION]
    assert events == ['-> start({"profile": "profile"})']
    # Every call of the reply answered: the history stays one the model's API takes.
    assert _results(agent)[1] == NOT_MADE_ASKED
    (_, unmade) = [step for step in agent.steps if isinstance(step, ToolStep)]
    assert (unmade.name, unmade.called, unmade.result) == ("keep", False, NOT_MADE_ASKED)


def test_an_asking_tool_that_fails_or_still_goes_lets_the_model_answer() -> None:
    model = ScriptedModel(
        asks_for(("keep", {"row": 7})), asks_for(("going", {})), says("Row 7 is not a row.")
    )
    asked: list[str] = []

    (answer,), _, _ = _converse(
        model,
        "Row 7.",
        on=asking,
        asking_tools=ASKING | {"going"},
        asked=asked,
    )

    assert answer == "Row 7 is not a row." and asked == []


def test_a_job_outliving_its_tools_wait_is_followed_to_its_end_the_model_told_the_end() -> None:
    FOLLOWED.clear()
    model = ScriptedModel(asks_for(("invert", {})), says("The profile is inverted."))

    (answer,), agent, events = _converse(model, "Invert.", on=jobs)

    assert answer == "The profile is inverted."
    assert FOLLOWED == ["run_1"] * 3
    (result,) = _results(agent)
    assert json.loads(result) == ENDED
    # One call, the user sees: its progress as it goes, the following the host's.
    assert [event for event in events if event.startswith("->")] == ["-> invert({})"]
    assert [f"   invert: followed {count}" for count in (1, 2, 3)] == [
        event for event in events if "followed" in event
    ]


def test_a_job_followed_is_not_the_answers_time() -> None:
    FOLLOWED.clear()
    model = ScriptedModel(asks_for(("invert", {})), says("The profile is inverted."))

    # Followed three times FOLLOW_S long: longer than the answer may take.
    (answer,), _, _ = _converse(model, "Invert.", on=jobs, limits=Limits(duration_s=2 * FOLLOW_S))

    assert answer == "The profile is inverted."

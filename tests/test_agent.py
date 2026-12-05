import json
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any, cast

import anyio
import httpx2
import openai
import pytest
from mcp import Client
from mcp.shared.dispatcher import ProgressFnT
from mcp.shared.exceptions import MCPError
from mcp.types import (
    REQUEST_TIMEOUT,
    CallToolResult,
    ReadResourceResult,
    TextContent,
    TextResourceContents,
)
from openai import AsyncOpenAI
from openai.types.chat import ChatCompletionFunctionToolParam, ChatCompletionMessageParam

from paco import inspection, server
from paco.agent import (
    Agent,
    Filled,
    Limits,
    OpenAIChat,
    Reply,
    ScopeStep,
    ToolCall,
    chat,
    host,
    result_for_model,
    without_thinking,
)
from paco.agent.answer import SCHEMA as ANSWER_SCHEMA
from paco.agent.loop import ROLE, UNREAD, as_data, from_data
from paco.agent.record import ToolStep
from paco.agent.scope import SCHEMA, Scope
from paco.settings import Settings

# Four 24-receiver windows along the active test line, as in test_runs.py.
SMALL_WINDOWS = {"masw": {"length": 24, "step": 24}}
# A short sampler: every step of an inversion, in about a second per window.
SHORT = {"n_iterations": 500, "n_burnin_iterations": 50, "n_chains": 2}  # two at least


# A message asking every stage: the tools behave as without a scope.
EVERYTHING = Scope(
    process=True,
    pick=True,
    invert=True,
    soils=True,
    profile=None,
    run_id=None,
    positions_m=[],
    length_receivers=None,
    length_m=None,
    step_receivers=None,
    step_m=None,
    compare_lengths_receivers=[],
    compare_lengths_m=[],
    redo=False,
    replace_hand_work=False,
    option=None,
    workers=None,
    mode=None,
)


# A question about what exists, and a request to invert: the scopes those messages have.
LOOK = EVERYTHING.model_copy(
    update={"process": False, "pick": False, "invert": False, "soils": False}
)
INVERT = EVERYTHING.model_copy(update={"process": False, "pick": False, "soils": False})


def _scoped(answer: str, scope: Scope = EVERYTHING) -> str:
    """`answer` as the user reads it: after the scope's line."""
    return f"{scope.line()}\n\n{answer}"


def _answer_form(messages: list[ChatCompletionMessageParam]) -> str:
    """The answer form a stand-in fills from the draft it was sent: its statements, and its
    last question apart."""
    draft = str(messages[-1].get("content")).split("\nAnswer: ", 1)[1]
    sentences = re.split(r"(?<=[.?!])\s+", draft)
    asked = [sentence for sentence in sentences if sentence.endswith("?")]
    said = " ".join(sentence for sentence in sentences if not sentence.endswith("?"))
    return json.dumps({"said": said, "question": asked[-1] if asked else None})


class ScriptedModel:
    """Stands in for Qwen: gives its replies in order, fills every form with its scopes (the
    last one again once they run out), and keeps what it was sent."""

    def __init__(self, *replies: Reply, scopes: tuple[Scope | str, ...] = (EVERYTHING,)) -> None:
        self._replies = list(replies)
        self._scopes = list(scopes)
        self.name: str | None = None  # a model behind a server names itself
        self.seen: list[list[ChatCompletionMessageParam]] = []
        self.forms: list[list[ChatCompletionMessageParam]] = []
        self.tools: list[ChatCompletionFunctionToolParam] = []

    async def fill(
        self,
        messages: list[ChatCompletionMessageParam],
        schema: dict[str, Any],
    ) -> Filled:
        if schema == ANSWER_SCHEMA:
            return Filled(content=_answer_form(messages))
        assert schema == SCHEMA
        self.forms.append(list(messages))
        scope = self._scopes.pop(0) if len(self._scopes) > 1 else self._scopes[0]
        return Filled(content=scope if isinstance(scope, str) else scope.model_dump_json())

    async def __call__(
        self,
        messages: list[ChatCompletionMessageParam],
        tools: list[ChatCompletionFunctionToolParam],
    ) -> Reply:
        self.seen.append(list(messages))
        self.tools = tools
        return self._replies.pop(0)


def _calls(*calls: tuple[str, dict[str, Any] | str]) -> Reply:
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
    )


def _says(text: str) -> Reply:
    return Reply(content=text, tool_calls=())


def _tool_results(messages: list[ChatCompletionMessageParam]) -> list[str]:
    """The tool messages' results, out of their data blocks."""
    return [from_data(str(message["content"])) for message in messages if message["role"] == "tool"]


def _converse(
    model: ScriptedModel, question: str, max_tool_calls: int = 15
) -> tuple[str, list[str], list[ChatCompletionMessageParam]]:
    """One question to an agent on PACo's server, in memory: the answer, what the user saw of the
    tool calls, and the conversation."""
    events: list[str] = []

    async def conversation() -> tuple[str, list[ChatCompletionMessageParam]]:
        async with Client(server.server) as client:
            agent = await Agent.start(client, model, max_tool_calls, on_event=events.append)
            return await agent.answer(question), agent.messages

    answer, messages = anyio.run(conversation)
    return answer, events, messages


# ---------------------------------------------------------------- what the model gets


def test_the_model_gets_every_tool_card_and_the_workflow() -> None:
    model = ScriptedModel(_says("Hello."))

    _, _, messages = _converse(model, "Hello?")

    assert all(tool["type"] == "function" for tool in model.tools)
    assert [tool["function"]["name"] for tool in model.tools] == [
        "inspect",
        "preset_settings",
        "run_processing",
        "compare",
        "pick",
        "judge",
        "inversion_settings",
        "invert",
        "job_status",
        "petro_models",
        "invert_petro",
        "redo",
    ]
    assert messages[0] == {"role": "system", "content": f"{ROLE}\n\n{server.INSTRUCTIONS}"}


def test_the_agent_calls_tools_until_the_model_answers(paco_env: Settings) -> None:
    model = ScriptedModel(
        _calls(("inspect", {"what": "profiles"})),
        _calls(("inspect", {"what": "profile", "profile": "active_test_profile"})),
        _says("Two profiles; active_test_profile is an active line of 96 receivers."),
        scopes=(LOOK,),
    )

    answer, events, messages = _converse(model, "What can I process?")

    assert answer == _scoped(
        "Two profiles; active_test_profile is an active line of 96 receivers.", LOOK
    )
    assert events == [
        '-> inspect({"what": "profiles"})',
        '-> inspect({"what": "profile", "profile": "active_test_profile"})',
    ]
    # The inspection's own text, as the tool writes it.
    assert _tool_results(messages) == [
        inspection.profiles_text(paco_env),
        inspection.profile_text("active_test_profile", paco_env),
    ]
    # Each reply saw the results before it.
    assert model.seen[2][-1] == messages[-2]


@pytest.mark.usefixtures("paco_env")
def test_settings_tools_give_their_schema_as_it_is() -> None:
    async def call() -> str:
        async with Client(server.server) as client:
            return result_for_model(await client.call_tool("inversion_settings", {}))

    text = anyio.run(call)

    assert json.loads(text)["properties"]["n_layers"]["default"] == 2
    assert '\\"' not in text  # not a JSON string inside JSON


# ---------------------------------------------------------------- mistakes


@pytest.mark.usefixtures("paco_env")
def test_mistakes_go_back_to_the_model() -> None:
    model = ScriptedModel(
        _calls(
            ("inspect", "{what: profile"),
            ("inspect", "[1]"),
            ("invent_curve", {}),
            ("inspect", {"what": "profile", "profile": "active_p3"}),
        ),
        _says("Sorry, I will check the profile's name."),
    )

    _, events, messages = _converse(model, "Inspect active_p3.")

    # The user sees the calls made, and why they failed; calls refused unmade stay silent.
    assert events == [
        "-> invent_curve({})",
        "   failed: Unknown tool: invent_curve",
        '-> inspect({"what": "profile", "profile": "active_p3"})',
        "   failed: [bad argument] Unknown profile 'active_p3'. Available profiles: active_test_profile, "
        "passive_test_profile.",
    ]
    results = _tool_results(messages)
    assert results[0].startswith("Not called: the arguments of inspect are not valid JSON")
    assert results[1] == "Not called: the arguments of inspect must be a JSON object."
    assert results[2] == "Unknown tool: invent_curve"
    assert results[3] == (
        "Error executing tool inspect: [bad argument] Unknown profile 'active_p3'. Available "
        "profiles: active_test_profile, passive_test_profile."
    )
    # What the server said comes as data; what the host says, as it is.
    raw = [str(message["content"]) for message in messages if message["role"] == "tool"]
    assert raw[1] == results[1]
    assert raw[3] == as_data("inspect", results[3])
    assert raw[3].startswith('<data from="inspect">\n') and raw[3].endswith("\n</data>")


@pytest.mark.usefixtures("paco_env")
def test_an_answer_has_a_tool_call_budget() -> None:
    model = ScriptedModel(
        _calls(
            ("inspect", {"what": "profiles"}),
            ("inspect", {"what": "runs"}),
            ("inspect", {"what": "profile", "profile": "active_test_profile"}),
        ),
        _says("Two profiles."),
    )

    _, events, messages = _converse(model, "List the profiles.", max_tool_calls=2)

    assert len(events) == 2
    assert _tool_results(messages)[2] == (
        "Not called: this answer already made 2 tool calls. Answer the user with what you have, "
        "and say what is left to do."
    )


# ---------------------------------------------------------------- a call that just failed


@pytest.mark.usefixtures("paco_env")
def test_a_call_that_just_failed_is_not_made_again() -> None:
    model = ScriptedModel(
        _calls(("inspect", {"what": "profile", "profile": "active_p3"})),
        # The same call again, its JSON written otherwise: refused, unmade.
        _calls(("inspect", '{ "profile" :"active_p3", "what": "profile" }')),
        _calls(("inspect", {"what": "profile", "profile": "active_test_profile"})),
        _says("active_p3 does not exist; active_test_profile has 96 receivers."),
    )

    _, events, messages = _converse(model, "Inspect active_p3.")

    results = _tool_results(messages)
    assert results[1].startswith(
        "Not called: this exact call just failed, and would fail again: Error executing tool "
        "inspect: [bad argument] Unknown profile 'active_p3'."
    )
    assert results[1].endswith(
        "Change the arguments, call another tool, or answer the user with what you have."
    )
    assert events[2] == (
        '-> inspect({ "profile" :"active_p3", "what": "profile" }) refused: the same call just '
        "failed"
    )
    # Another call goes through.
    assert results[2].startswith("active_test_profile: active, 7 records, 96 receivers")


# ---------------------------------------------------------------- no question for the user


def test_the_agent_asks_what_the_request_leaves_open_or_when_stuck() -> None:
    # The go or no-go before an inversion is G4's verdict (docs/qc_workflow.md). The model asks,
    # in its answer, what the request leaves to the user (work already there, work made by
    # hand) or what the data cannot decide; the settings are its own.
    assert "Ask the user when the request leaves open what they want" in ROLE
    # The run and the plan are PACo's to say; the user's choice of the run, PACo's to ask.
    assert "Make the plan's calls, all of them and nothing more, on that" in ROLE
    assert "When the user must choose the run, PACo asks them itself" in ROLE
    assert "the work they made by hand in PAC's pages, verified by them" in ROLE
    assert "2 to 4 concrete options, your choice first" in ROLE
    # Rejected windows are gaps to report; PACo writes what was done and what next.
    assert "rejected windows (gaps to report), are never a reason to ask" in ROLE
    assert "do not repeat them, and offer nothing" in ROLE
    assert "Answer in the user's language" in ROLE
    assert "gives the user's options first, doing nothing: ask the user with them" in (
        server.INSTRUCTIONS
    )


def test_the_role_has_a_fixed_structure() -> None:
    # The role, what the agent cannot do and where the user does it, who decides, the answer,
    # and when to ask and stop.
    headings = [line for line in ROLE.splitlines() if line.startswith("## ")]
    assert headings == [
        "## How you work",
        "## What you cannot do, and where the user does it",
        "## Who decides",
        "## Your answer",
        "## When you ask, and when you stop",
    ]


# ---------------------------------------------------------------- what the host guarantees


def test_the_host_reads_the_tools_results() -> None:
    assert host.starts_inversion("invert", "{}")
    assert host.starts_inversion("redo", '{"run_id": "r", "stage": "inversion"}')
    assert not host.starts_inversion("redo", '{"run_id": "r", "stage": "picking"}')
    assert host.job_running('{"state": "running"}')
    assert not host.job_running('{"state": "succeeded"}')


class PolicyModel(ScriptedModel):
    """Stands in for Qwen with a policy: its reply read from the conversation so far."""

    def __init__(
        self,
        policy: Callable[[list[ChatCompletionMessageParam]], Reply],
        scopes: tuple[Scope | str, ...] = (EVERYTHING,),
    ) -> None:
        super().__init__(scopes=scopes)
        self._policy = policy

    async def __call__(
        self,
        messages: list[ChatCompletionMessageParam],
        tools: list[ChatCompletionFunctionToolParam],
    ) -> Reply:
        self.seen.append(list(messages))
        self.tools = tools
        return self._policy(messages)


@pytest.mark.slow
@pytest.mark.usefixtures("paco_env")
def test_the_host_lists_the_parameters_used_and_the_settings_the_gates_changed() -> None:
    def picks(messages: list[ChatCompletionMessageParam]) -> Reply:
        results = _tool_results(messages)
        if not results:
            return _calls(
                ("run_processing", {"profile": "active_test_profile", "overrides": SMALL_WINDOWS})
            )
        if len(results) == 1:
            return _calls(("pick", {"run_id": json.loads(results[0])["run_id"]}))
        return _says("3 curves passed G3 and G4.")

    answer, _, messages = _converse(
        PolicyModel(picks), "Process active_test_profile and pick the curves."
    )

    head, listed = answer.split("\n\nSettings the gates changed:\n")
    said, used = head.split("\n\nParameters used:\n")
    # The model's text, then what the tools did, as their results say it.
    assert said.startswith(_scoped("3 curves passed G3 and G4.\n\nDone:\n- Processed run "))
    assert "\n- Picked run " in said
    # The window length and the band first, then the picker's settings.
    # Each with why: the window length as given, with how its images read.
    assert used.splitlines()[1].startswith(
        "- MASW windows of 24 receivers (34.5 m), 4 windows, xmid 17.25 to 125.25 m: given (in "
        "your request, or chosen by the agent)"
    )
    assert used.splitlines()[-1].startswith("- picking: the line's modes labelled together")
    # The shots' trigger where their first breaks put them: the files say the shot comes 20 ms
    # in, G1 puts the shots' first breaks 18 ms earlier.
    # First the records G1 left out of every window, then the line's rules: the shots' reach, the
    # length as given, the trigger and the mute trial's standard mute; no near field, and nothing
    # left for the line loop to try. No trace left out for its amplitude in one record: the line
    # judges its receivers over them all.
    records, rules = listed.splitlines()[:2]
    assert records == "- 101.dat, 117.dat, 133.dat: left out of every window"
    assert rules.startswith("- line: masw distance_max ")
    assert "near_field" not in rules
    assert "muting mute 80 to 1500 m/s: the mute trial " in rules
    assert rules.endswith("the tight cone 134.5 to 302.7 m/s 23.")
    assert "Tried for the line" not in rules
    assert "\n- trigger t0 0.0016 s: where the first breaks put the shots, " in used
    assert "left out of the windows" not in listed
    # What the user saw is what the conversation keeps.
    assert messages[-1] == {"role": "assistant", "content": answer}


@pytest.mark.slow
@pytest.mark.usefixtures("paco_env")
def test_after_the_work_an_offer_gives_way_to_what_the_user_can_do_next() -> None:
    # No word is read: the turn did the work it was asked, no tool left the user a choice, so
    # the model's question is not shown; code says what the user can ask next.
    def offers(messages: list[ChatCompletionMessageParam]) -> Reply:
        if not _tool_results(messages):
            return _calls(
                ("run_processing", {"profile": "active_test_profile", "overrides": SMALL_WINDOWS})
            )
        return _says("The images are ready. Shall I pick the curves?")

    process = EVERYTHING.model_copy(update={"pick": False, "invert": False, "soils": False})
    answer, events, messages = _converse(
        PolicyModel(offers, (process,)), "Process active_test_profile."
    )

    said, rest = answer.split("\n\nDone:\n", 1)
    assert said == _scoped("The images are ready.", process)
    assert "Shall I" not in answer
    assert (
        "\n\nNext: the curves (ask to pick them); the results in PAC's Visualization page." in rest
    )
    assert [message["role"] for message in messages].count("user") == 1
    assert events[0].startswith("-> run_processing(")


@pytest.mark.usefixtures("paco_env")
def test_a_question_before_any_work_reaches_the_user() -> None:
    # The request's clarification: no stage tool ran, so the question is the model's to ask.
    model = ScriptedModel(
        _calls(("inspect", {"what": "profiles"})),
        _says(
            "Two profiles hold an active line. Which one, active_test_profile or passive_test_profile?"
        ),
    )

    answer, _, _ = _converse(model, "Process my active line.")

    assert answer == _scoped(
        "Two profiles hold an active line.\n\nWhich one, active_test_profile or passive_test_profile?"
    )


class MetaServer:
    """Stands in for PACo's server: keeps each call and what it carried, and answers {}; its
    runs (`runs`: by profile, the newest first, each id with its label) listed as PACo's
    resources list them."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.metas: list[dict[str, Any]] = []
        self.runs: dict[str, dict[str, str]] = {}

    async def read_resource(self, uri: str) -> ReadResourceResult:
        listed = [
            {"run_id": run_id, "profile": profile, "label": label, "went": label.split(", ")[-1]}
            for profile, runs in self.runs.items()
            for run_id, label in runs.items()
        ]
        if uri.startswith("paco://runs/"):
            found = [one for one in listed if one["run_id"] == uri.removeprefix("paco://runs/")]
            if not found:
                raise MCPError(-32_002, f"Unknown run: {uri}")
            text = json.dumps(found[0])
        elif uri == "paco://runs":
            text = json.dumps({"runs": listed})
        else:
            profile = uri.removeprefix("paco://profiles/").removesuffix("/runs")
            text = json.dumps({"runs": [one for one in listed if one["profile"] == profile]})
        return ReadResourceResult(contents=[TextResourceContents(uri=uri, text=text)])

    async def call_tool(
        self,
        name: str,
        arguments: dict[str, Any],
        read_timeout_seconds: float | None = None,  # noqa: ARG002
        progress_callback: ProgressFnT | None = None,  # noqa: ARG002
        meta: dict[str, Any] | None = None,
    ) -> CallToolResult:
        assert meta is not None
        self.calls.append((name, arguments))
        self.metas.append(dict(meta))
        return _structured({})


def test_every_call_carries_the_conversation_and_its_turn() -> None:
    # The server replaces work made by hand only once the user could reply to its question: a
    # later turn of the same conversation (paco.choices).
    model = ScriptedModel(
        _calls(("inspect", {"what": "runs"}), ("inspect", {"what": "profiles"})),
        _says("One run."),
        _calls(("inspect", {"what": "runs"})),
        _says("Still one run."),
    )
    server_ = MetaServer()

    async def conversation() -> None:
        agent = Agent(server_, model, [], None, on_event=lambda _: None)  # pyright: ignore[reportArgumentType]
        await agent.answer("Which runs are there?")
        await agent.answer("And now?")

    anyio.run(conversation)

    assert [name for name, _ in server_.calls] == ["inspect", "inspect", "inspect"]
    first, second, third = server_.metas
    assert first["conversation"] == second["conversation"] == third["conversation"]
    assert (first["turn"], second["turn"], third["turn"]) == (1, 1, 2)
    # With the scope of the turn's message, for the server's rules.
    assert first["scope"] == {**EVERYTHING.for_server(), "chosen": None}
    # A model that names itself is named, for what its calls make.
    model.name = "Qwen/Qwen3-14B-FP8"
    named = MetaServer()
    agent = Agent(named, model, [], None, on_event=lambda _: None)  # pyright: ignore[reportArgumentType]
    assert agent.meta["model"] == "Qwen/Qwen3-14B-FP8"


def test_an_argument_the_tool_does_not_declare_is_left_out_and_said() -> None:
    # The server would ignore it unsaid: the host leaves it out and the answer says it.
    card: ChatCompletionFunctionToolParam = {
        "type": "function",
        "function": {
            "name": "inspect",
            "description": "",
            "parameters": {"type": "object", "properties": {"what": {}, "profile": {}}},
        },
    }
    model = ScriptedModel(
        _calls(("inspect", {"what": "profiles", "n_workers": 10})),
        _says("Two profiles."),
        scopes=(LOOK,),
    )
    server_ = MetaServer()

    async def conversation() -> str:
        agent = Agent(server_, model, [card], None, on_event=lambda _: None)  # pyright: ignore[reportArgumentType]
        return await agent.answer("Which profiles are there?")

    answer = anyio.run(conversation)

    assert server_.calls == [("inspect", {"what": "profiles"})]
    assert (
        "Ignored:\n- n_workers 10: not an argument of inspect: the workers are your message's, "
        "which PACo gives every stage"
    ) in answer


def test_the_workers_asked_hold_until_a_message_asks_others() -> None:
    model = ScriptedModel(
        _calls(("inspect", {"what": "runs"})),
        _says("One run."),
        _calls(("inspect", {"what": "runs"})),
        _says("Still one run."),
        _calls(("inspect", {"what": "runs"})),
        _says("Still one."),
        scopes=(
            LOOK.model_copy(update={"workers": 10}),
            LOOK,
            LOOK.model_copy(update={"workers": 4}),
        ),
    )
    server_ = MetaServer()
    answers: list[str] = []

    async def conversation() -> None:
        agent = Agent(server_, model, [], None, on_event=lambda _: None)  # pyright: ignore[reportArgumentType]
        for question in ("Use 10 workers: which runs are there?", "And now?", "With 4 workers?"):
            answers.append(await agent.answer(question))

    anyio.run(conversation)

    # The second message names none: the first's hold, said on its scope's line.
    assert [meta["scope"]["workers"] for meta in server_.metas] == [10, 10, 4]
    assert "10 workers" in answers[1].splitlines()[0]


class OfferServer(MetaServer):
    """Stands in for PACo's server: pick without windows offers two options, doing nothing;
    every other call answers {}."""

    async def call_tool(
        self,
        name: str,
        arguments: dict[str, Any],
        read_timeout_seconds: float | None = None,  # noqa: ARG002
        progress_callback: ProgressFnT | None = None,
        meta: dict[str, Any] | None = None,
    ) -> CallToolResult:
        await super().call_tool(name, arguments, None, progress_callback, meta)
        if name != "pick":
            return _structured({})
        if "windows" in arguments:
            return _structured({"run_id": "r", "did": "Picked run r, 4 windows: G3 4 pass."})
        options = [
            {
                "label": "complete the 1 windows without a curve",
                "call": 'pick(run_id="r", windows="missing")',
            },
            {"label": "pick every window again", "call": 'pick(run_id="r", windows="all")'},
        ]
        return _structured({"run_id": "r", "summary": "Run r holds 3 curves.", "options": options})


def test_once_a_tool_offered_options_only_reading_runs_until_the_user_chooses() -> None:
    # The model goes round the options: it inverts the curves as they are, one of them, and
    # lists the runs; the choice is the user's.
    model = ScriptedModel(
        _calls(("pick", {"run_id": "r"})),
        _calls(("invert", {"run_id": "r"}), ("inspect", {"what": "runs"})),
        _says("Run r holds 3 curves."),
    )
    server_ = OfferServer()

    answer, agent, events = _played(model, server_, "Pick and invert run r.")

    assert [name for name, _ in server_.calls] == ["pick", "inspect"]
    assert '-> invert({"run_id": "r"}) refused: the user chooses first' in events
    (refused,) = [step for step in agent.steps if isinstance(step, ToolStep) and not step.called]
    assert refused.result.startswith("Not called: a tool offered the user options above")
    # The options stand in the answer, the listing after them notwithstanding.
    assert answer.endswith(
        "Which do you choose?\n(1) complete the 1 windows without a curve\n"
        "(2) pick every window again"
    )


def test_calls_outside_the_messages_scope_are_refused_unmade() -> None:
    look = EVERYTHING.model_copy(
        update={"process": False, "pick": False, "invert": False, "soils": False}
    )
    model = ScriptedModel(
        _calls(("invert", {"run_id": "r"})),
        _calls(("inspect", {"what": "runs"})),
        _says("One run."),
        scopes=(look,),
    )
    server_ = MetaServer()
    events: list[str] = []

    async def conversation() -> Agent:
        agent = Agent(server_, model, [], None, on_event=events.append)  # pyright: ignore[reportArgumentType]
        await agent.answer("Which runs are there?")
        return agent

    agent = anyio.run(conversation)

    assert [name for name, _ in server_.calls] == ["inspect"]  # the refused call never ran
    assert events[0] == '-> invert({"run_id": "r"}) refused: outside the scope'
    (refused, _) = _tool_results(agent.messages)
    assert refused.startswith("Not called: this message asks to look at what exists")
    # The model read the scope after the message; the user reads it before the answer.
    assert agent.messages[1] == {
        "role": "user",
        "content": f"Which runs are there?\n\n{look.for_model(None)}",
    }
    assert agent.messages[-1].get("content") == _scoped("One run.", look)
    (scope_step,) = [step for step in agent.steps if isinstance(step, ScopeStep)]
    assert scope_step.scope == look.model_dump() and scope_step.tries == 1
    assert scope_step.prompt_version.startswith("prompts-")


def test_compare_serves_a_message_asking_to_process_and_nothing_else() -> None:
    # Comparing settings is processing a sample of the line: refused to a message that only
    # looks, made for one that asks to process (the scope guard knows its stage).
    look = EVERYTHING.model_copy(
        update={"process": False, "pick": False, "invert": False, "soils": False}
    )
    process = look.model_copy(update={"process": True})
    variants = {"profile": "active_test_profile", "variants": [{}, {}], "metric": "depth"}
    for scope, ran in ((look, []), (process, ["compare"])):
        model = ScriptedModel(_calls(("compare", variants)), _says("Compared."), scopes=(scope,))
        server_ = MetaServer()

        _, _, events = _played(model, server_, "Compare two lengths on active_test_profile.")

        assert [name for name, _ in server_.calls] == ran
        assert bool(ran) != events[0].endswith("refused: outside the scope")


def test_an_option_chosen_is_made_by_the_host() -> None:
    first = EVERYTHING.model_copy(update={"process": False, "soils": False, "invert": False})
    second = first.model_copy(update={"option": 2})
    model = ScriptedModel(
        _calls(("pick", {"run_id": "r"})),
        _says("Run r has 3 curves: complete the missing one, or pick every window again?"),
        _says("Picked again."),
        scopes=(first, second),
    )
    server_ = OfferServer()
    pending: list[int] = []
    events: list[str] = []

    async def conversation() -> Agent:
        agent = Agent(server_, model, [], None, on_event=events.append)  # pyright: ignore[reportArgumentType]
        await agent.answer("Pick run r.")
        pending.append(len(agent.offers))  # the answer asks the user to choose
        await agent.answer("The second.")
        pending.append(len(agent.offers))
        return agent

    agent = anyio.run(conversation)

    assert pending == [2, 0]
    # The form read "the second" among the options offered.
    offered = model.forms[1][-1].get("content")
    assert isinstance(offered, str) and offered.startswith(
        'Offered last: (1) complete the 1 windows without a curve: pick(run_id="r", '
        'windows="missing"); (2) pick every window again: pick(run_id="r", windows="all").'
    )
    # The host made the call the user chose, the model told so; it read the result, answered.
    assert server_.calls[-1] == ("pick", {"run_id": "r", "windows": "all"})
    assert events[-1] == '-> pick({"run_id": "r", "windows": "all"})'
    told = str(agent.messages[-4].get("content"))
    assert told.endswith(
        "The user chose (2) pick every window again: PACo makes it below. Work on run r, and on "
        "no other run: pick."
    )
    assert server_.metas[-1]["scope"]["chosen"] == 'pick(run_id="r", windows="all")'


def test_options_wait_through_a_message_that_chooses_none() -> None:
    # Options, a typo, then the choice: the options still offered, read against the choice,
    # which goes on with what the message that got them asked (here, the inversion too).
    asks = EVERYTHING.model_copy(update={"process": False, "soils": False})
    choice = LOOK.model_copy(update={"pick": True, "redo": True, "option": 2})
    model = ScriptedModel(
        _calls(("pick", {"run_id": "r"})),
        _says("Run r holds 3 curves."),
        _calls(("inspect", {"what": "runs"})),
        _says("One run, r."),
        _calls(("invert", {"run_id": "r"})),
        _says("Picked and inverted."),
        # "%" fills no form: a sign is read in code, as asking nothing.
        scopes=(asks, choice),
    )
    server_ = WorkServer()
    pending: list[int] = []

    async def conversation() -> list[str]:
        agent = Agent(server_, model, [], None, on_event=lambda _: None)  # pyright: ignore[reportArgumentType]
        answers: list[str] = []
        for message in ("Pick and invert run r.", "%", "2"):
            answers.append(await agent.answer(message))
            pending.append(len(agent.offers))
        return answers

    answers = anyio.run(conversation)

    assert pending == [2, 2, 0]
    # The message between asked nothing: its answer gives the options again.
    assert answers[1].endswith(
        "Which do you choose?\n(1) complete the 1 windows without a curve\n"
        "(2) pick every window again"
    )
    offered = model.forms[1][-1].get("content")
    assert isinstance(offered, str) and offered.startswith("Offered last: (1) complete the 1")
    assert [name for name, _ in server_.calls] == ["pick", "inspect", "pick", "invert"]
    # The choice's scope: its stage on, the stages the first message asked.
    assert server_.metas[-1]["scope"]["asked"] == ["pick", "invert"]
    assert answers[2].startswith("Scope: pick, invert")


class WorkServer(OfferServer):
    """Stands in for PACo's server: as OfferServer, and invert does its work."""

    async def call_tool(
        self,
        name: str,
        arguments: dict[str, Any],
        read_timeout_seconds: float | None = None,
        progress_callback: ProgressFnT | None = None,
        meta: dict[str, Any] | None = None,
    ) -> CallToolResult:
        offered = await super().call_tool(
            name, arguments, read_timeout_seconds, progress_callback, meta
        )
        if name != "invert":
            return offered
        return _structured({"run_id": "r", "did": "Inverted run r, 3 windows: G5 3 pass."})


def test_options_give_way_to_a_message_that_asks_for_work() -> None:
    model = ScriptedModel(
        _calls(("pick", {"run_id": "r"})),
        _says("Run r holds 3 curves."),
        _calls(("invert", {"run_id": "r"})),
        _says("Inverted."),
        scopes=(EVERYTHING.model_copy(update={"process": False, "soils": False}), INVERT),
    )
    server_ = WorkServer()
    pending: list[int] = []

    async def conversation() -> None:
        agent = Agent(server_, model, [], None, on_event=lambda _: None)  # pyright: ignore[reportArgumentType]
        for message in ("Pick and invert run r.", "Invert the curves as they are."):
            await agent.answer(message)
            pending.append(len(agent.offers))

    anyio.run(conversation)

    # The work the second message asked done, the options are no longer offered.
    assert pending == [2, 0]


class PlanServer(MetaServer):
    """Stands in for PACo's server: its stages do their work and say it, run_processing making
    run MADE; every other call answers {}."""

    made = "20261004-090000-cccc"

    async def call_tool(
        self,
        name: str,
        arguments: dict[str, Any],
        read_timeout_seconds: float | None = None,  # noqa: ARG002
        progress_callback: ProgressFnT | None = None,
        meta: dict[str, Any] | None = None,
    ) -> CallToolResult:
        await super().call_tool(name, arguments, None, progress_callback, meta)
        run_id = str(arguments.get("run_id", self.made))
        did = {"run_processing": "Processed", "pick": "Picked", "invert": "Inverted"}.get(name)
        if did is None:
            return _structured({})
        return _structured({"run_id": run_id, "did": f"{did} run {run_id}, 4 windows."})


# Two runs of active_test_profile, the newest first, as the server labels them.
RUN_A, RUN_B = "20261004-070000-aaaa", "20261003-070000-bbbb"
TWO_RUNS = {
    "active_test_profile": {
        RUN_A: "active, windows of 24 receivers, curves",
        RUN_B: "active, windows of 12 receivers, images",
    }
}


def _on(*stages: str, **fields: Any) -> Scope:  # noqa: ANN401
    """A message's scope asking `stages` of active_test_profile, with `fields`."""
    asked = {stage: stage in stages for stage in ("process", "pick", "invert", "soils")}
    return LOOK.model_copy(update={"profile": "active_test_profile", **asked, **fields})


def test_calls_stay_on_the_run_settled() -> None:
    # The message names run A: a call on another run is refused, A's goes through.
    server_ = PlanServer()
    server_.runs = TWO_RUNS
    model = ScriptedModel(
        _calls(("invert", {"run_id": RUN_B})),
        _calls(("invert", {"run_id": RUN_A})),
        _says("Inverted."),
        scopes=(_on("invert", run_id=RUN_A),),
    )

    _, _, events = _played(model, server_, f"Invert run {RUN_A}.")

    assert [name for name, _ in server_.calls] == ["invert"]
    assert events[0] == f'-> invert({{"run_id": "{RUN_B}"}}) refused: outside the scope'


def test_a_new_run_the_turn_makes_is_the_one_it_goes_on_with() -> None:
    # Asked to process run A's profile again and pick: the new run made, picked, A untouched.
    server_ = PlanServer()
    server_.runs = TWO_RUNS
    model = ScriptedModel(
        _calls(("run_processing", {"profile": "active_test_profile", "again": True})),
        _calls(("pick", {"run_id": PlanServer.made})),
        _says("Processed and picked."),
        scopes=(_on("process", "pick", run_id=RUN_A, redo=True),),
    )

    _played(model, server_, f"Process run {RUN_A}'s profile again, and pick it.")

    assert [name for name, _ in server_.calls] == ["run_processing", "pick"]
    # After each result, the host's next step, as the model read it (the history keeps
    # results short, without it).
    processed, picked = (str(seen[-1].get("content")) for seen in model.seen[1:3])
    assert processed.endswith(f"[PACo] Next: pick on run {PlanServer.made}.")
    assert picked.endswith("[PACo] The plan is done: answer the user.")


def test_a_run_named_that_does_not_exist_is_said_with_the_runs_there() -> None:
    server_ = MetaServer()
    server_.runs = TWO_RUNS
    model = ScriptedModel(scopes=(_on("invert", run_id="20990101-000000-abcd"),))

    answer, agent, _ = _played(model, server_, "Invert run 20990101-000000-abcd.")

    # Said by code: the model is not called, nothing runs; the runs there to choose from.
    assert answer.endswith(
        "Run 20990101-000000-abcd does not exist. active_test_profile has 2 runs.\n\nWhich run?\n"
        f"(1) work on run {RUN_A} (active, windows of 24 receivers, curves)\n"
        f"(2) work on run {RUN_B} (active, windows of 12 receivers, images)"
    )
    assert model.seen == [] and server_.calls == []
    assert [offer.run_id for offer in agent.offers] == [RUN_A, RUN_B]


def test_processing_a_profile_with_runs_asks_a_new_run_or_which() -> None:
    server_ = PlanServer()
    server_.runs = TWO_RUNS
    model = ScriptedModel(
        _calls(("invert", {"run_id": RUN_A})),
        _says("Inverted."),
        scopes=(_on("process", "invert"), _on("invert", option=2)),
    )
    answers: list[str] = []

    async def conversation() -> Agent:
        agent = Agent(server_, model, [], None, on_event=lambda _: None)  # pyright: ignore[reportArgumentType]
        answers.append(await agent.answer("Process active_test_profile and invert it."))
        answers.append(await agent.answer("2"))
        return agent

    agent = anyio.run(conversation)

    assert answers[0].endswith(
        "active_test_profile has 2 runs.\n\nA new run, or a run to work on?\n(1) a new run\n"
        f"(2) work on run {RUN_A} (active, windows of 24 receivers, curves)\n"
        f"(3) work on run {RUN_B} (active, windows of 12 receivers, images)"
    )
    # The run chosen: the model told it and the plan, its curves inverted, nothing processed.
    told = str(agent.messages[-4].get("content"))
    assert f"Work on run {RUN_A} of active_test_profile, and on no other run: invert." in told
    assert [name for name, _ in server_.calls] == ["invert"]


def test_a_new_run_chosen_is_made_by_the_model_with_the_request_s_settings() -> None:
    # The host asks before the model has read the request: its option holds the profile and
    # the mode, not the stacking, which the model gives, the request quoted to it.
    server_ = PlanServer()
    server_.runs = TWO_RUNS
    request = "Process active_test_profile using passive-active method but phase-weighted stack at power 1."
    processing = {
        "profile": "active_test_profile",
        "mode": "passive-active",
        "overrides": {"stacking": {"method": "phase_weighted", "nu": 1}},
        "again": True,
    }
    model = ScriptedModel(
        _calls(("run_processing", processing)),
        _says("Processed."),
        scopes=(_on("process", mode="passive-active"), _on("process", option=1)),
    )

    async def conversation() -> Agent:
        agent = Agent(server_, model, [], None, on_event=lambda _: None)  # pyright: ignore[reportArgumentType]
        await agent.answer(request)
        await agent.answer("1")
        return agent

    agent = anyio.run(conversation)

    # The model's call, the host's none.
    assert server_.calls == [("run_processing", processing)]
    told = str(agent.messages[-4].get("content"))
    offered = 'run_processing(profile="active_test_profile", mode="passive-active", again=true)'
    assert told.endswith(
        f'The user chose (1) a new run. Their request: "{request}"; every setting it gives goes '
        f"into the calls. A new run of active_test_profile first ({offered}, with the request's settings)."
    )
    assert server_.metas[-1]["scope"]["chosen"] == offered


def test_later_stages_ask_which_of_several_runs_and_go_on_with_one() -> None:
    several = MetaServer()
    several.runs = TWO_RUNS
    asked, _, _ = _played(
        ScriptedModel(scopes=(_on("invert"),)), several, "Invert active_test_profile."
    )
    assert asked.endswith(
        "active_test_profile has 2 runs.\n\nWhich run?\n"
        + f"(1) work on run {RUN_A} (active, windows of 24 receivers, curves)\n"
        + f"(2) work on run {RUN_B} (active, windows of 12 receivers, images)"
    )

    one = PlanServer()
    one.runs = {"active_test_profile": {RUN_A: TWO_RUNS["active_test_profile"][RUN_A]}}
    model = ScriptedModel(
        _calls(("invert", {"run_id": RUN_A})), _says("Inverted."), scopes=(_on("invert"),)
    )
    _, agent, _ = _played(model, one, "Invert active_test_profile.")
    assert str(agent.messages[1].get("content")).endswith(
        f"Work on run {RUN_A} of active_test_profile, and on no other run: invert."
    )


def test_the_model_is_sent_back_once_when_it_stops_before_the_plan_is_done() -> None:
    server_ = PlanServer()
    server_.runs = {"active_test_profile": {RUN_A: TWO_RUNS["active_test_profile"][RUN_B]}}
    model = ScriptedModel(
        _calls(("pick", {"run_id": RUN_A})),
        _says("Picked: the inversion can now proceed."),
        _calls(("invert", {"run_id": RUN_A})),
        _says("Picked and inverted."),
        scopes=(_on("pick", "invert"),),
    )

    answer, agent, _ = _played(model, server_, "Pick and invert active_test_profile.")

    assert [name for name, _ in server_.calls] == ["pick", "invert"]
    assert {
        "role": "user",
        "content": (
            f"[PACo] Not done yet: invert on run {RUN_A}, which this message asks. Make those calls, "
            "or say why they cannot run."
        ),
    } in agent.messages
    assert "Picked and inverted." in answer


def test_a_message_whose_scope_cannot_be_read_runs_nothing() -> None:
    model = ScriptedModel(scopes=('{"pick": true}',))
    server_ = MetaServer()

    async def conversation() -> tuple[str, Agent]:
        agent = Agent(server_, model, [], None, on_event=lambda _: None)  # pyright: ignore[reportArgumentType]
        return await agent.answer("Pick active_test_profile."), agent

    answer, agent = anyio.run(conversation)

    assert answer.startswith(UNREAD.split("(")[0]) and "Field required" in answer
    assert server_.calls == [] and model.seen == []
    (scope_step,) = agent.steps
    assert isinstance(scope_step, ScopeStep) and scope_step.scope is None
    assert scope_step.tries == 2


class JobServer:
    """Stands in for PACo's server: invert starts a job, which job_status finds running twice,
    reporting its progress, then finished."""

    def __init__(self) -> None:
        self.calls: list[str] = []
        self._running = 2

    async def call_tool(
        self,
        name: str,
        arguments: dict[str, Any],
        read_timeout_seconds: float | None = None,  # noqa: ARG002
        progress_callback: ProgressFnT | None = None,
        meta: dict[str, Any] | None = None,
    ) -> CallToolResult:
        # Every call carries the conversation, the job's follow-up too.
        assert meta is not None and "conversation" in meta
        self.calls.append(name)
        if name == "invert":
            return _structured({"job_id": "job-1", "state": "queued", "done": 0, "total": 4})
        assert arguments == {"job_id": "job-1"}
        if self._running:
            self._running -= 1
            assert progress_callback is not None
            await progress_callback(
                2 - self._running, 4, f"inverted: {2 - self._running} of 4 windows"
            )
            return _structured({"job_id": "job-1", "state": "running", "done": 1, "total": 4})
        return _structured(
            {
                "job_id": "job-1",
                "state": "succeeded",
                "done": 4,
                "total": 4,
                "changed": ["n_layers 4 -> 5"],
                "did": "Inverted run 20260925-100000-abcd, 4 windows: G5 4 pass.",
            }
        )


def _structured(value: dict[str, Any]) -> CallToolResult:
    return CallToolResult(
        content=[TextContent(type="text", text=json.dumps(value))], structured_content=value
    )


def test_an_inversion_is_followed_to_its_end_before_the_model_reads_on() -> None:
    model = ScriptedModel(
        _calls(("invert", {"run_id": "20260925-100000-abcd"})),
        _says("Four models."),
        scopes=(INVERT,),
    )
    server_ = JobServer()
    events: list[str] = []

    async def conversation() -> tuple[str, Agent]:
        agent = Agent(server_, model, [], None, on_event=events.append)  # pyright: ignore[reportArgumentType]
        return await agent.answer("Invert run 20260925-100000-abcd."), agent

    answer, agent = anyio.run(conversation)

    # The host called job_status until the job ended; the model saw only its end, as invert's
    # result, and answered once.
    assert server_.calls == ["invert", "job_status", "job_status", "job_status"]
    (result,) = _tool_results(agent.messages)
    assert json.loads(result)["state"] == "succeeded"
    assert len(model.seen) == 2
    assert events == [
        '-> invert({"run_id": "20260925-100000-abcd"})',
        '-> job_status({"job_id": "job-1"})',
        "   job_status: inverted: 1 of 4 windows",
        "   job_status: inverted: 2 of 4 windows",
    ]
    # The settings the job changed are listed after the answer.
    assert answer == _scoped(
        "Four models.\n\n"
        "Done:\n- Inverted run 20260925-100000-abcd, 4 windows: G5 4 pass.\n\n"
        "Next: the soils and the water table (ask for them); the results in PAC's Visualization "
        "page.\n\n"
        "Settings the gates changed:\n- n_layers 4 -> 5",
        INVERT,
    )
    (followed,) = [step for step in agent.steps if isinstance(step, ToolStep) and step.by_host]
    assert isinstance(followed, ToolStep)
    assert (followed.name, followed.by_host) == ("job_status", True)


# ---------------------------------------------------------------- the model behind vLLM's API


def test_openai_chat_sends_the_conversation_and_reads_tool_calls() -> None:
    requests: list[httpx2.Request] = []

    def vllm(request: httpx2.Request) -> httpx2.Response:
        requests.append(request)
        message = {
            "role": "assistant",
            "content": "<think>\nThe user wants the profiles.\n</think>\n\n",
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "list_profiles", "arguments": "{}"},
                }
            ],
        }
        return httpx2.Response(
            200,
            json={
                "id": "chatcmpl-1",
                "object": "chat.completion",
                "created": 0,
                "model": "Qwen/Qwen3-14B-FP8",
                "choices": [{"index": 0, "finish_reason": "tool_calls", "message": message}],
            },
        )

    client = AsyncOpenAI(
        base_url="http://vllm.test/v1",
        api_key="secret",
        http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(vllm)),
    )
    messages: list[ChatCompletionMessageParam] = [{"role": "user", "content": "Profiles?"}]
    tools: list[ChatCompletionFunctionToolParam] = [
        {"type": "function", "function": {"name": "list_profiles", "parameters": {}}}
    ]

    async def ask() -> Reply:
        return await OpenAIChat(client, "Qwen/Qwen3-14B-FP8")(messages, tools)

    reply = anyio.run(ask)

    assert reply == Reply(content="", tool_calls=(ToolCall("call_1", "list_profiles", "{}"),))
    (request,) = requests
    assert request.url.path == "/v1/chat/completions"
    assert request.headers["authorization"] == "Bearer secret"
    body = json.loads(request.content)
    assert (body["model"], body["messages"], body["tools"]) == (
        "Qwen/Qwen3-14B-FP8",
        messages,
        tools,
    )
    # Each call is chosen after the result of the one before.
    assert body["parallel_tool_calls"] is False


def test_openai_chat_asks_again_while_the_server_refuses_the_connection() -> None:
    # The tunnel to the model's server restarting: refused, then there again.
    answers: list[str] = []

    def vllm(request: httpx2.Request) -> httpx2.Response:
        answer = answers.pop(0) if answers else "refused"
        if answer == "refused":
            raise httpx2.ConnectError("All connection attempts failed", request=request)
        if answer == "slow":
            raise httpx2.ReadTimeout("The model took too long", request=request)
        return httpx2.Response(
            200,
            json={
                "id": "chatcmpl-3",
                "object": "chat.completion",
                "created": 0,
                "model": "Qwen/Qwen3-14B-FP8",
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": '{"pick": true}'},
                    }
                ],
            },
        )

    client = AsyncOpenAI(
        base_url="http://vllm.test/v1",
        api_key="secret",
        max_retries=0,
        http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(vllm)),
    )
    messages: list[ChatCompletionMessageParam] = [{"role": "user", "content": "Pick it."}]
    waits: list[float] = []

    async def sleep(seconds: float) -> None:
        waits.append(seconds)

    async def fill(reconnect_s: float = 30.0) -> Filled:
        model = OpenAIChat(client, "Qwen/Qwen3-14B-FP8", reconnect_s=reconnect_s, sleep=sleep)
        return await model.fill(messages, SCHEMA)

    answers[:] = ["refused", "refused", "form"]
    assert anyio.run(fill).content == '{"pick": true}'
    assert waits == [1.0, 2.0]
    # Refused past its budget: the error, the waits doubling up to it.
    waits.clear()
    with pytest.raises(openai.APIConnectionError):
        anyio.run(fill, 10.0)
    assert waits == [1.0, 2.0, 4.0, 3.0]
    # A timeout is not asked again: the server was there.
    waits.clear()
    answers[:] = ["slow", "form"]
    with pytest.raises(openai.APITimeoutError):
        anyio.run(fill)
    assert waits == []


def test_openai_chat_fills_a_form_under_its_schema() -> None:
    requests: list[httpx2.Request] = []

    def vllm(request: httpx2.Request) -> httpx2.Response:
        requests.append(request)
        return httpx2.Response(
            200,
            json={
                "id": "chatcmpl-2",
                "object": "chat.completion",
                "created": 0,
                "model": "Qwen/Qwen3-14B-FP8",
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": '{"pick": true}'},
                    }
                ],
                "usage": {"prompt_tokens": 400, "completion_tokens": 90, "total_tokens": 490},
            },
        )

    client = AsyncOpenAI(
        base_url="http://vllm.test/v1",
        api_key="secret",
        http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(vllm)),
    )
    messages: list[ChatCompletionMessageParam] = [{"role": "user", "content": "Pick it."}]

    async def fill() -> Filled:
        return await OpenAIChat(client, "Qwen/Qwen3-14B-FP8").fill(messages, SCHEMA)

    filled = anyio.run(fill)

    assert filled == Filled(content='{"pick": true}', prompt_tokens=400, completion_tokens=90)
    body = json.loads(requests[0].content)
    # Constrained to the schema, greedy, without thinking, and capped.
    assert body["response_format"]["json_schema"]["schema"] == SCHEMA
    assert body["response_format"]["json_schema"]["strict"] is True
    assert body["temperature"] == 0 and "seed" not in body
    assert body["chat_template_kwargs"] == {"enable_thinking": False}
    assert body["max_tokens"] > 0


@pytest.mark.parametrize(
    ("text", "kept"),
    [
        ("<think>\nplan\n</think>\n\nTwo profiles.", "Two profiles."),
        ("Two profiles.", "Two profiles."),
    ],
)
def test_thinking_is_not_kept(text: str, kept: str) -> None:
    assert without_thinking(text) == kept


def test_chat_says_which_settings_are_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)  # no .env
    for name in ("PACO_LLM_BASE_URL", "PACO_LLM_MODEL"):
        monkeypatch.delenv(name, raising=False)

    anyio.run(chat)

    assert capsys.readouterr().out == (
        "Set PACO_LLM_BASE_URL, PACO_LLM_MODEL in .env (the model: its server and name).\n"
    )


# ---------------------------------------------------------------- the loop's caps and state


def _with_tokens(reply: Reply, prompt: int, written: int) -> Reply:
    return Reply(reply.content, reply.tool_calls, prompt_tokens=prompt, completion_tokens=written)


def _played(
    model: ScriptedModel,
    server_: object,
    question: str = "Which runs?",
    limits: Limits | None = None,
) -> tuple[str, Agent, list[str]]:
    """The answer of an agent on the stand-in server `server_`, the agent, and its events."""
    events: list[str] = []

    async def conversation() -> tuple[str, Agent]:
        client = cast(Client, server_)
        agent = Agent(client, model, [], None, on_event=events.append, limits=limits)
        return await agent.answer(question), agent

    answer, agent = anyio.run(conversation)
    return answer, agent, events


def test_a_call_made_already_is_refused_and_a_third_ends_the_answer() -> None:
    runs = _calls(("inspect", {"what": "runs"}))
    server_ = MetaServer()

    answer, agent, events = _played(ScriptedModel(runs, runs, runs, runs, scopes=(LOOK,)), server_)

    assert [name for name, _ in server_.calls] == ["inspect"]  # made once
    refused = _tool_results(agent.messages)[1:]
    assert len(refused) == 2 and all(
        text.startswith("Not called: this exact call") for text in refused
    )
    assert events[-1] == "   (stopped: inspect called again, the same way)"
    assert answer == _scoped(
        "PACo stopped this answer: inspect was called again with the same arguments, without "
        "progress.",
        LOOK,
    )


def test_a_call_refused_and_made_again_ends_the_answer() -> None:
    # Refused outside the message's scope, the same call again: refused again it would be.
    invert = _calls(("invert", {"run_id": "r"}))
    server_ = MetaServer()

    answer, _, events = _played(ScriptedModel(invert, invert, scopes=(LOOK,)), server_)

    assert server_.calls == []
    assert events == [
        '-> invert({"run_id": "r"}) refused: outside the scope',
        "   (stopped: invert called again, the same way)",
    ]
    assert answer == _scoped(
        "PACo stopped this answer: invert was called again with the same arguments, without "
        "progress.",
        LOOK,
    )


def test_an_answer_stops_at_its_caps() -> None:
    model = ScriptedModel(
        _with_tokens(_calls(("inspect", {"what": "runs"})), 100, 30),
        _with_tokens(_says("Never read."), 100, 30),
        scopes=(LOOK,),
    )

    answer, _, events = _played(model, MetaServer(), limits=Limits(tokens=20))

    assert answer == _scoped(
        "PACo stopped this answer: it reached its cap of 20 tokens written by the model.", LOOK
    )
    assert events[-1] == "   (stopped: cap of 20 tokens written by the model)"


class SlowServer(MetaServer):
    """Stands in for PACo's server: every call outlives its timeout."""

    async def call_tool(
        self,
        name: str,  # noqa: ARG002
        arguments: dict[str, Any],  # noqa: ARG002
        read_timeout_seconds: float | None = None,
        progress_callback: ProgressFnT | None = None,  # noqa: ARG002
        meta: dict[str, Any] | None = None,  # noqa: ARG002
    ) -> CallToolResult:
        raise MCPError(REQUEST_TIMEOUT, f"no answer in {read_timeout_seconds} s")


def test_a_tool_call_has_a_timeout() -> None:
    model = ScriptedModel(_calls(("inspect", {"what": "runs"})), _says("The tool took too long."))

    _, agent, events = _played(model, SlowServer(), limits=Limits(tool_seconds=2))

    (result,) = _tool_results(agent.messages)
    assert result.startswith('{"error"') or "No result in 2 s" in result
    assert "   failed: no result in 2 s" in events


class AliasServer(PlanServer):
    """Stands in for PACo's server: pick also says where the images alias, which the history
    does not keep."""

    async def call_tool(
        self,
        name: str,
        arguments: dict[str, Any],
        read_timeout_seconds: float | None = None,  # noqa: ARG002
        progress_callback: ProgressFnT | None = None,
        meta: dict[str, Any] | None = None,
    ) -> CallToolResult:
        result = await super().call_tool(name, arguments, None, progress_callback, meta)
        if name != "pick":
            return result
        said = json.loads(str(result.content[0].text))  # type: ignore[union-attr]
        return _structured({**said, "summary": "G2: aliasing from 31.2 Hz."})


def test_an_answer_may_use_the_numbers_of_an_earlier_turns_results() -> None:
    # The pick's summary is kept short in the history, whole in its step: the next answer's
    # 31.2 Hz is found there.
    server_ = AliasServer()
    server_.runs = TWO_RUNS
    model = ScriptedModel(
        _calls(("pick", {"run_id": RUN_A})),
        _says("Picked."),
        _says("The images alias from 31.2 Hz."),
        scopes=(_on("pick", run_id=RUN_A), _on()),
    )

    async def conversation() -> tuple[str, Agent]:
        agent = Agent(cast(Client, server_), model, [], None, on_event=lambda _: None)
        await agent.answer(f"Pick run {RUN_A}.")
        return await agent.answer("Where do they alias?"), agent

    answer, agent = anyio.run(conversation)

    assert "31.2" not in "".join(_tool_results(agent.messages))
    assert "The images alias from 31.2 Hz." in answer
    assert "Numbers not found" not in answer


def test_earlier_results_are_kept_short_and_the_trace_whole() -> None:
    model = ScriptedModel(
        _with_tokens(_calls(("pick", {"run_id": "r"})), 95, 10),
        _says("Run r holds 3 curves."),
    )

    _, agent, events = _played(model, OfferServer(), "Pick run r.", Limits(context=100))

    (kept,) = _tool_results(agent.messages)
    assert json.loads(kept) == {
        "run_id": "r",
        "options": ["complete the 1 windows without a curve", "pick every window again"],
    }
    (step,) = [step for step in agent.steps if isinstance(step, ToolStep)]
    assert (
        '"summary":"Run r holds 3 curves."' in step.result.replace(" ", "")
        or "summary" in step.result
    )
    assert "   (the conversation fills 95% of the model's context)" in events

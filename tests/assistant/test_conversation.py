"""The assistant's conversation (paco.server's asking tools on paco.assistant.asking): a profile
taken through its steps on PACo's server, in memory, as PAC's chat takes it, each step a question
that ends the turn, on PAC's folders made in a test's own folder (the stored active profile a field
profile)."""

import shutil
import threading
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path
from typing import Any

import anyio
import pytest
from assistant_profiles import SHORT_SAMPLING, WORKERS, Profiles, selection_at
from mcp import Client
from mcp.types import CallToolResult, RequestParamsMeta
from scripted_model import ScriptedModel, asks_for, says
from sigpipe.applications.profile.folder import XMID_MARGIN_M, window_folder
from sigpipe.applications.profile.inversion import load_result
from sigpipe.applications.profile.manifest import MANIFEST_FILE, RunManifest
from sigpipe.applications.profile.processing import ProcessingMode
from sigpipe.io.profile_folder import read_profile
from sigpipe.objects.coordinate import POSITION_MARGIN_M
from sigpipe.objects.records.cone import Cone
from sigpipe.running.tasks import Stopped

from paco import jobs, server
from paco.agent.conversion import result_for_model
from paco.agent.loop import Agent
from paco.assistant import asking, finishing
from paco.assistant.choices import MAX_PLACE_COUNT, MIN_PLACE_COUNT
from paco.assistant.cleaning import LeftOut
from paco.assistant.finishing import StoppedInversion, compute_profile
from paco.assistant.questions import Answering, Asked, Question, set_question
from paco.assistant.record import read_assistant_record
from paco.assistant.session import (
    AssistantSession,
    give,
    keep,
    load,
    next_step,
    save,
    sessions_folder,
    start,
)
from paco.assistant.sets import ImageSet, Lowered, Picture, SetRow
from paco.assistant.steps import SELECTION_THRESHOLD_SETTING, ProfileFacts, Row, StepName, rows
from paco.server import STALE_ANSWER
from paco.settings import get_settings

# The profile the tests take through its steps, a field one.
PROFILE = "profile"
# The places a test's sets show: few, for speed (the default is choices.yaml's place_count).
PLACE_COUNT = 3
# How long a test waits for what a thread does, s: far over what it takes.
TIMEOUT_S = 60.0


@pytest.fixture
def pac(profiles: Profiles, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """PAC's folders in `tmp_path`, as PACo's settings name them: the stored active profile a field
    profile (PROFILE); its session started, its sets PLACE_COUNT places wide and its inversions
    short (SHORT_SAMPLING, given): the processing folder."""
    for folder in ("records", "modeling", "processing", "silex_models"):
        monkeypatch.setenv(f"PACO_{folder.upper()}_DIR", str(tmp_path / folder))
    monkeypatch.setenv("PACO_WORKERS", str(WORKERS))
    get_settings.cache_clear()
    shutil.copytree(profiles["active"][2], tmp_path / "records" / PROFILE)
    (tmp_path / "modeling").mkdir()
    processing_folder = tmp_path / "processing"
    session = start(PROFILE, ProcessingMode.ACTIVE, processing_folder)
    given = {
        "sampling.iteration_count": SHORT_SAMPLING.iteration_count,
        "sampling.chain_count": SHORT_SAMPLING.chain_count,
    }
    save(session.replace(place_count=PLACE_COUNT, given=given), processing_folder)
    return processing_folder


@pytest.fixture(autouse=True)
def no_job_left() -> Iterator[None]:
    """Each test's job ended and its conversations' profiles forgotten before the next starts."""
    yield
    job = jobs.JOBS.last
    if job is not None:
        job.stop.set()
        assert job.done.wait(TIMEOUT_S)
    jobs.JOBS.last = None
    server.PROFILES.clear()
    get_settings.cache_clear()


def _converse(model: ScriptedModel, *messages: str) -> tuple[list[str], list[str]]:
    """`messages` to an agent on PACo's server, in memory, its asking tools ending the turns: the
    answers, and each question's file."""
    asked: list[str] = []

    async def conversation() -> list[str]:
        async with Client(server.server) as client:
            agent = await Agent.start(
                client,
                model,
                on_event=lambda _: None,
                asking_tools=server.ASKING_TOOLS,
                on_question=asked.append,
            )
            return [await agent.answer(message) for message in messages]

    return anyio.run(conversation), asked


def _call(
    tool: str, arguments: dict[str, Any], conversation: str, answering: Answering | None = None
) -> CallToolResult:
    """A call of `tool` on PACo's server, in memory, in `conversation` (its id, as the chat's
    calls carry it), in a turn answering the user's choice `answering` where given."""
    meta: RequestParamsMeta = {"conversation": conversation}
    if answering is not None:
        meta["answering"] = answering.model_dump(mode="json")

    async def call() -> CallToolResult:
        async with Client(server.server) as client:
            return await client.call_tool(tool, arguments, meta=meta)

    return anyio.run(call)


def _asked(result: CallToolResult) -> Asked:
    """What an asking tool answered: its question asked."""
    assert not result.is_error, result_for_model(result)
    return Asked.model_validate_json(result_for_model(result))


def _held_back[**P, R](work: Callable[P, R], released: threading.Event) -> Callable[P, R]:
    """`work`, which waits to be `released` before it starts."""

    def held(*args: P.args, **kwargs: P.kwargs) -> R:
        assert released.wait(TIMEOUT_S)
        return work(*args, **kwargs)

    return held


def _stopped_once[**P, R](work: Callable[P, R]) -> Callable[P, R]:
    """`work`, stopped at its first call (Stopped), done as asked after."""
    calls: list[None] = []

    def stopped_first(*args: P.args, **kwargs: P.kwargs) -> R:
        calls.append(None)
        if len(calls) == 1:
            raise Stopped()
        return work(*args, **kwargs)

    return stopped_first


def _question(processing_folder: Path, file: str) -> Question:
    return Question.load(processing_folder / file)


def _session(processing_folder: Path) -> AssistantSession:
    """The profile's session, as last saved."""
    return load(PROFILE, "1", processing_folder)


def test_a_whole_profile_through_its_questions(pac: Path) -> None:
    # Every window of the profile (its 24 receivers 2 m apart, 5 a window) but those at 4 and 6 m
    # left out of the inversion: two inverted.
    left_out_m = [float(xmid_m) for xmid_m in range(8, 43, 2)]
    model = ScriptedModel(
        asks_for(("start", {"profile": PROFILE, "mode": "active"})),
        *(asks_for(("keep", {"row": 1})) for _ in range(4)),
        asks_for(("invert", {"left_out_m": left_out_m})),
        says("Inverted."),
    )

    answers, asked = _converse(model, "Process profile in active mode.", *["Row 1"] * 4, "Invert.")

    questions = [_question(pac, file) for file in asked]
    assert [one.step for one in questions] == [
        "window_length",
        "shots_used",
        "mute",
        "image_stacking",
        None,
    ]
    assert [one.kind for one in questions] == ["set"] * 4 + ["picks"]
    # Each set at the kept length's places, each step its own line said.
    assert all(len(one.places_m) == PLACE_COUNT for one in questions[1:4])
    assert "Shots used" in answers[1] and answers[-1] == "Inverted."
    session = _session(pac)
    assert session.ended and session.run is not None
    run_folder = pac / PROFILE / session.run
    assert RunManifest.load(run_folder / MANIFEST_FILE).processing.windowing.receiver_count == 5
    assert load_result(run_folder / window_folder(4.0)) is not None
    assert load_result(run_folder / window_folder(8.0)) is None
    record = read_assistant_record(run_folder)
    assert record is not None and set(record.windows) == {window_folder(4.0), window_folder(6.0)}


def test_going_back_by_ask_again(pac: Path) -> None:
    for tool, arguments in (
        ("start", {"profile": PROFILE, "mode": "active"}),
        ("keep", {"row": 1}),
        ("keep", {"row": 2}),
    ):
        _asked(_call(tool, arguments, "a"))

    asked = _asked(_call("ask_again", {"step": "window_length"}, "a"))

    assert _question(pac, asked.question).step == "window_length"
    assert _session(pac).kept == ()


def test_own_values_by_ask_again(pac: Path) -> None:
    _asked(_call("start", {"profile": PROFILE, "mode": "active"}, "a"))

    asked = _asked(_call("ask_again", {"values": [5, 9]}, "a"))

    question = _question(pac, asked.question)
    assert [row.label for row in question.rows] == ["5 receivers", "9 receivers"]
    # Refused, saying what fits, nothing asked: a length longer than half the profile.
    refused = _call("ask_again", {"values": [17]}, "a")
    assert refused.is_error and "12" in result_for_model(refused)
    assert _session(pac).question_count == 2


def test_more_places_and_a_given_setting_by_their_tools(pac: Path) -> None:
    _asked(_call("start", {"profile": PROFILE, "mode": "active"}, "a"))

    more = _question(pac, _asked(_call("ask_again", {"place_count": 5}, "a")).question)
    given = _asked(_call("give", {"settings": {"DispersionPhaseShift.max_frequency_hz": 40}}, "a"))

    assert len(more.places_m) == 5
    question = _question(pac, given.question)
    assert question.given["DispersionPhaseShift.max_frequency_hz"] == 40
    pictures = [one for row in question.rows for one in row.pictures if one is not None]
    assert pictures and all(one.max_frequency_hz <= 40 + 1e-6 for one in pictures)
    assert _call("ask_again", {"place_count": 1}, "a").is_error


def test_records_the_cleaning_left_out_are_kept_by_give(pac: Path) -> None:
    started = _asked(_call("start", {"profile": PROFILE, "mode": "active"}, "a"))
    left_out = _session(pac).records_left_out
    assert len(left_out) > 1 and left_out[0] in started.said

    kept = _asked(_call("give", {"records_kept": [left_out[0]]}, "a"))

    assert _session(pac).records_kept == (left_out[0],)
    # The cleaning's change alone: the record kept back in, those still left out not said again.
    assert f"no longer leaves out {left_out[0]}" in kept.said and left_out[1] not in kept.said
    refused = _call("give", {"records_kept": ["1.mseed"]}, "a")
    assert refused.is_error and left_out[0] in result_for_model(refused)


@pytest.mark.usefixtures("pac")
def test_give_says_what_it_took() -> None:
    _asked(_call("start", {"profile": PROFILE, "mode": "active"}, "a"))

    given = _asked(_call("give", {"settings": {"sampling.iteration_count": 20_000}}, "a"))

    assert given.said.startswith("Given: sampling.iteration_count 20_000.")
    refused = _call("give", {}, "a")
    assert refused.is_error and "Nothing given" in result_for_model(refused)


def test_a_record_kept_at_the_picks_is_said_with_the_profile_computed_again(pac: Path) -> None:
    _asked(_call("start", {"profile": PROFILE, "mode": "active"}, "a"))
    for _ in range(4):
        _asked(_call("keep", {"row": 1}, "a"))
    first_run = _session(pac).run
    left_out = _session(pac).records_left_out

    kept = _asked(_call("give", {"records_kept": [left_out[0]]}, "a"))

    run = _session(pac).run
    assert run is not None and run != first_run
    assert f"no longer leaves out {left_out[0]}" in kept.said
    assert f"The profile is computed again: run {run}." in kept.said
    # The run it replaced kept, marked so.
    assert _session(pac).replaced_runs == (first_run,)


def test_two_conversations_share_a_profile_s_session(
    pac: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    first = _asked(_call("start", {"profile": PROFILE, "mode": "active"}, "a"))
    second = _asked(_call("start", {"profile": PROFILE, "mode": "active"}, "b"))
    # The same session, its question asked again for the second.
    assert first.question.split("/questions/")[0] == second.question.split("/questions/")[0]
    # One job at a time: a set held back while another conversation asks.
    held = threading.Event()
    monkeypatch.setattr(asking, "make_set", _held_back(asking.make_set, held))
    monkeypatch.setattr(jobs, "WAIT_S", 0.2)
    going = _call("keep", {"row": 1}, "a")
    assert not going.is_error and '"running":true' in result_for_model(going)

    refused = _call("ask_again", {}, "b")

    held.set()
    assert refused.is_error and "one job at a time" in result_for_model(refused)
    # A set has no run: no tool to follow or stop it named.
    assert "run_status" not in result_for_model(refused)
    job = jobs.JOBS.last
    assert job is not None and job.done.wait(TIMEOUT_S) and job.error is None
    assert [one.step for one in _session(pac).kept] == ["window_length"]


def test_a_fresh_start_refused_ends_nothing(pac: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _asked(_call("start", {"profile": PROFILE, "mode": "active"}, "a"))
    held = threading.Event()
    monkeypatch.setattr(asking, "make_set", _held_back(asking.make_set, held))
    monkeypatch.setattr(jobs, "WAIT_S", 0.2)
    assert not _call("keep", {"row": 1}, "a").is_error

    refused = _call("start", {"profile": PROFILE, "mode": "active", "afresh": True}, "b")

    assert refused.is_error and "one job at a time" in result_for_model(refused)
    assert not _session(pac).ended
    # Nor does it leave a session of its own, which a plain start would resume.
    assert _session_ids(pac) == ["1"]
    held.set()
    job = jobs.JOBS.last
    assert job is not None and job.done.wait(TIMEOUT_S) and job.error is None
    # Started afresh once nothing goes: the session it replaces ended.
    monkeypatch.setattr(jobs, "WAIT_S", TIMEOUT_S)
    _asked(_call("start", {"profile": PROFILE, "mode": "active", "afresh": True}, "b"))
    assert _session(pac).ended


def test_a_fresh_start_stopped_ends_nothing(pac: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _asked(_call("start", {"profile": PROFILE, "mode": "active"}, "a"))
    _asked(_call("keep", {"row": 1}, "a"))
    # Stopped while its first set is imaged.
    monkeypatch.setattr(asking, "make_set", _stopped_once(asking.make_set))

    refused = _call("start", {"profile": PROFILE, "mode": "active", "afresh": True}, "a")

    assert refused.is_error and "none kept" in result_for_model(refused)
    # The session it would replace goes on, the conversation on it, none of its own left that a
    # plain start would resume.
    assert not _session(pac).ended
    assert _session_ids(pac) == ["1"]
    _asked(_call("ask_again", {}, "a"))
    assert [one.step for one in _session(pac).kept] == ["window_length"]


def _session_ids(processing_folder: Path) -> list[str]:
    """The profile's sessions, by id."""
    return sorted(path.name for path in sessions_folder(PROFILE, processing_folder).iterdir())


def test_a_refused_start_leaves_the_conversation_on_its_profile(pac: Path) -> None:
    first = _asked(_call("start", {"profile": PROFILE, "mode": "active"}, "a"))

    # The profile in its other mode, with a setting no step has: refused.
    refused = _call(
        "start", {"profile": PROFILE, "mode": "passive-active", "settings": {"nope.x": 1}}, "a"
    )

    assert refused.is_error and "nope.x" in result_for_model(refused)
    assert _session_ids(pac) == ["1"]
    # The next choice is the first profile's.
    kept = _asked(_call("keep", {"row": 1}, "a"))
    assert kept.question.split("/questions/")[0] == first.question.split("/questions/")[0]


def test_a_choice_on_an_earlier_question_is_refused(pac: Path) -> None:
    first = _asked(_call("start", {"profile": PROFILE, "mode": "active"}, "a"))
    second = _asked(_call("ask_again", {}, "a"))
    before = _session(pac)
    assert before.question_count == 2

    refused = _call("keep", {"row": 4}, "a", Answering(question=first.question, row=4))

    # The question waiting shown again, nothing changed.
    shown = _asked(refused)
    assert shown.question == second.question and shown.said.startswith(STALE_ANSWER)
    assert _session(pac) == before
    _asked(_call("keep", {"row": 4}, "a", Answering(question=second.question, row=4)))
    assert [one.row.label for one in _session(pac).kept] == ["11 receivers"]


def test_two_chats_on_one_profile_never_keep_on_each_other_s_question(pac: Path) -> None:
    first = _asked(_call("start", {"profile": PROFILE, "mode": "active"}, "a"))
    second = _asked(_call("start", {"profile": PROFILE, "mode": "active"}, "b"))
    # B keeps on the question waiting: the next step asked.
    third = _asked(_call("keep", {"row": 1}, "b", Answering(question=second.question, row=1)))
    before = _session(pac)
    assert before.question_count == 3

    # A's choice on a question no longer waiting, its own or B's: refused, the question waiting
    # shown to A, nothing changed.
    for question in (first.question, second.question):
        shown = _asked(_call("keep", {"row": 2}, "a", Answering(question=question, row=2)))
        assert shown.question == third.question and shown.said.startswith(STALE_ANSWER)
    assert _session(pac) == before


def test_an_invert_on_an_earlier_question_shows_the_question_waiting(pac: Path) -> None:
    first = _asked(_call("start", {"profile": PROFILE, "mode": "active"}, "a"))
    second = _asked(_call("ask_again", {}, "a"))
    save(_session(pac).replace(run="r1"), pac)
    (pac / PROFILE / "r1").mkdir()
    before = _session(pac)

    answering = Answering(question=first.question, left_out_m=())
    shown = _asked(_call("invert", {}, "a", answering))

    assert shown.question == second.question and shown.said.startswith(STALE_ANSWER)
    assert _session(pac) == before
    assert "invert" in server.ASKING_TOOLS  # the chat shows the question it answers


def test_a_row_other_than_the_user_s_is_refused(pac: Path) -> None:
    _asked(_call("start", {"profile": PROFILE, "mode": "active"}, "a"))
    second = _asked(_call("ask_again", {}, "a"))
    answering = Answering(question=second.question, row=4)

    refused = _call("keep", {"row": 5}, "a", answering)

    assert refused.is_error
    assert "Row 5 is not the user's choice: row 4." in result_for_model(refused)
    assert _session(pac).kept == ()
    _asked(_call("keep", {"row": 4}, "a", answering))
    assert [one.row.label for one in _session(pac).kept] == ["11 receivers"]


def test_a_row_that_images_no_place_is_refused(pac: Path) -> None:
    # Row 2's window failed at every place: nothing to judge it by.
    first = _asked(_call("start", {"profile": PROFILE, "mode": "active"}, "a"))
    question = _question(pac, first.question)
    rows = list(question.rows)
    failed = "Every record, or all but 2 of its receivers, excluded."
    rows[1] = rows[1].replace(
        pictures=(None,) * len(question.places_m), errors=(failed,) * len(question.places_m)
    )
    question.replace(rows=tuple(rows)).save(pac / first.question)

    refused = _call("keep", {"row": 2}, "a")

    assert refused.is_error
    assert (
        "Row 2 images no place (Every record, or all but 2 of its receivers, excluded): keep "
        "another row, or ask the step again at other values (ask_again)."
    ) in result_for_model(refused)
    assert _session(pac).kept == ()


@pytest.mark.usefixtures("pac")
def test_a_step_another_method_has_is_refused_plainly() -> None:
    _asked(_call("start", {"profile": PROFILE, "mode": "active"}, "a"))

    refused = _call("ask_again", {"step": "slicing"}, "a")

    assert refused.is_error
    assert (
        "slicing is no step of the active profile: one of window_length, shots_used, mute, "
        "image_stacking." in result_for_model(refused)
    )


@pytest.mark.usefixtures("pac")
def test_an_answer_pac_sends_wrong_is_said_without_pydantic_s_links() -> None:
    _asked(_call("start", {"profile": PROFILE, "mode": "active"}, "a"))
    meta: RequestParamsMeta = {"conversation": "a", "answering": {"question": 3, "row": "one"}}

    async def call() -> CallToolResult:
        async with Client(server.server) as client:
            return await client.call_tool("keep", {"row": 1}, meta=meta)

    refused = anyio.run(call)

    said = result_for_model(refused)
    assert refused.is_error and "errors.pydantic.dev" not in said
    assert "question: Input should be a valid string" in said
    assert "row: Input should be a valid integer" in said


def test_an_invert_other_than_the_user_s_is_refused(pac: Path) -> None:
    _at_the_last_step(pac)
    picks = _asked(_call("keep", {"row": 1}, "a"))
    # Every window but those at 4 and 6 m left out by the user.
    left_out_m = [float(xmid_m) for xmid_m in range(8, 43, 2)]
    answering = Answering(question=picks.question, left_out_m=tuple(left_out_m))

    refused = _call("invert", {"left_out_m": left_out_m[1:]}, "a", answering)

    assert refused.is_error and "not the user's choice" in result_for_model(refused)
    assert not _session(pac).ended
    # The user's windows, each within the margin.
    within_m = [xmid_m + XMID_MARGIN_M / 2 for xmid_m in left_out_m]
    inverted = _call("invert", {"left_out_m": within_m}, "a", answering)
    assert not inverted.is_error, result_for_model(inverted)
    assert _session(pac).ended


def test_start_says_what_the_cleaning_did(pac: Path) -> None:
    started = _asked(_call("start", {"profile": PROFILE, "mode": "active"}, "a"))
    # The stored profile's cleaning leaves out its interior shots, each with why.
    for name in _session(pac).records_left_out:
        assert f"{name} (" in started.said

    kept = _asked(_call("keep", {"row": 1}, "a"))

    # Said once while it stands.
    assert "cleaning" not in kept.said


def test_settings_given_with_the_profile_are_the_user_s(pac: Path) -> None:
    started = _asked(
        _call(
            "start",
            {"profile": PROFILE, "mode": "active", "settings": {"windowing.receiver_count": 7}},
            "a",
        )
    )

    # The window length given with the profile: theirs, kept without asking, the next step asked.
    assert _session(pac).given["windowing.receiver_count"] == 7
    assert [one.step for one in _session(pac).kept] == ["window_length"]
    assert "Window length: yours" in started.said
    assert _question(pac, started.question).step == "shots_used"


@pytest.mark.usefixtures("pac")
def test_start_says_it_resumes_the_profile_s_unfinished_session() -> None:
    first = _asked(_call("start", {"profile": PROFILE, "mode": "active"}, "a"))

    again = _asked(_call("start", {"profile": PROFILE, "mode": "active"}, "b"))

    assert "resumes" not in first.said
    assert again.said.startswith("Your unfinished session of this profile resumes")


def _at_the_last_step(processing_folder: Path) -> None:
    """The profile started, row 1 kept at each step but the last: its last set asked."""
    _asked(_call("start", {"profile": PROFILE, "mode": "active"}, "a"))
    for _ in range(3):
        _asked(_call("keep", {"row": 1}, "a"))
    assert next_step(_session(processing_folder)) == "image_stacking"


def test_a_profile_whose_run_was_deleted_is_computed_again(pac: Path) -> None:
    _at_the_last_step(pac)
    _asked(_call("keep", {"row": 1}, "a"))
    deleted = _session(pac).run
    assert deleted is not None
    shutil.rmtree(pac / PROFILE / deleted)  # as PAC's pages delete a run

    refused = _call("invert", {}, "a")
    again = _asked(_call("ask_again", {}, "a"))

    assert refused.is_error and f"run {deleted} was deleted" in result_for_model(refused)
    assert "The profile's run was deleted: computed again." in again.said
    run = _session(pac).run
    assert run is not None and run != deleted and (pac / PROFILE / run).is_dir()


def _stopped_after[**P](
    compute: Callable[P, AssistantSession], processing_folder: Path
) -> Callable[P, AssistantSession]:
    """`compute`, its profile's run then stopped as a run is: Stopped, its manifest kept."""

    def stopped(*args: P.args, **kwargs: P.kwargs) -> AssistantSession:
        session = compute(*args, **kwargs)
        assert session.run is not None
        raise Stopped(RunManifest.load(processing_folder / PROFILE / session.run / MANIFEST_FILE))

    return stopped


def test_a_profile_run_stopped_says_what_it_kept(
    pac: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _at_the_last_step(pac)
    before = _session(pac)
    monkeypatch.setattr(asking, "compute_profile", _stopped_after(compute_profile, pac))

    refused = _call("keep", {"row": 1}, "a")

    said = result_for_model(refused)
    assert refused.is_error and "windows that had finished" in said and "none kept" not in said
    # The row kept taken back, and said: the last set asked again.
    assert "the profile is as it was before" in said
    assert _session(pac) == before


def test_a_stopped_inversion_says_what_it_kept(pac: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _asked(_call("start", {"profile": PROFILE, "mode": "active"}, "a"))
    save(_session(pac).replace(run="r1"), pac)
    (pac / PROFILE / "r1").mkdir()

    def stopped(*_: object, **__: object) -> AssistantSession:
        raise Stopped(StoppedInversion(windows=("xmid_1.00", "xmid_2.00")))

    monkeypatch.setattr(finishing, "invert", stopped)

    refused = _call("invert", {}, "a")

    said = result_for_model(refused)
    assert refused.is_error and "stopped: run r1 keeps the 2 windows inverted" in said
    assert not _session(pac).ended


def test_the_cleaning_is_said_with_why() -> None:
    left_out = LeftOut(
        records={"2.mseed": "low_snr", "3.mseed": "record_too_short"},
        traces={"4.mseed": {"dead_traces": 2}},
        receivers_m=(12.0, 13.5),
    )

    said = asking.cleaning_said(left_out, ())

    assert "2.mseed (too little signal)" in said and "3.mseed (too short" in said
    assert "4.mseed (2 dead)" in said and "12 m and 13.5 m" in said
    # A record the user keeps is not said.
    assert "2.mseed" not in asking.cleaning_said(left_out, ("2.mseed",))
    assert asking.cleaning_said(LeftOut(), ()) == ""
    assert "0.05 s" in asking.trigger_said(0.05)


# What the cleaning left out at a first set, and once the rows kept changed it (as at a profile's
# image stacking: one record left out more, one record and a receiver taken back).
FIRST_LEFT_OUT = LeftOut(records={"101.dat": "low_snr", "130.dat": "low_snr"}, receivers_m=(45.0,))
CHANGED_LEFT_OUT = LeftOut(records={"101.dat": "low_snr", "133.dat": "low_coherence"})


def test_a_cleaning_changed_is_said_as_its_change() -> None:
    said = asking.cleaning_change_said(FIRST_LEFT_OUT, CHANGED_LEFT_OUT)

    assert said == (
        "The cleaning now leaves out 133.dat (noisy or scattered traces) too, and no longer "
        "130.dat or the receivers at 45 m."
    )
    # Nothing said before, or nothing left out then: said whole. Nothing left out now: what came
    # back. Unchanged: nothing.
    whole = asking.cleaning_said(CHANGED_LEFT_OUT, ())
    assert asking.cleaning_change_said(None, CHANGED_LEFT_OUT) == whole
    assert asking.cleaning_change_said(LeftOut(), CHANGED_LEFT_OUT) == whole
    assert asking.cleaning_change_said(FIRST_LEFT_OUT, LeftOut()) == (
        "The cleaning no longer leaves out 101.dat, 130.dat or the receivers at 45 m."
    )
    assert asking.cleaning_change_said(CHANGED_LEFT_OUT, CHANGED_LEFT_OUT) == ""


def test_a_set_whose_rows_clean_apart_says_what_each_row_changes(
    profiles: Profiles, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, profile, folder = profiles["active"]

    def made(
        _folder: Path,
        step: StepName,
        rows: Sequence[Row],
        _processing_of: object,
        places_m: Sequence[float],
        *_: object,
        **__: object,
    ) -> ImageSet:
        # The rows' cleanings apart (as a mute's): the set says the records' unmuted one, the
        # second row's leaves out more.
        own = (FIRST_LEFT_OUT, CHANGED_LEFT_OUT, *(FIRST_LEFT_OUT,) * (len(rows) - 2))
        pictures = (None,) * len(places_m)
        return ImageSet(
            step=step,
            places_m=tuple(places_m),
            rows=tuple(
                SetRow(
                    label=row.label,
                    detail=row.detail,
                    settings=row.settings,
                    pictures=pictures,
                    left_out=left_out,
                )
                for row, left_out in zip(rows, own, strict=True)
            ),
            left_out=FIRST_LEFT_OUT,
        )

    monkeypatch.setattr(asking, "make_set", made)
    session = start(PROFILE, ProcessingMode.ACTIVE, tmp_path)

    _, asked = asking.next_question(
        session, profile, folder, tmp_path, cleaning=True, workers=WORKERS
    )

    # Said on its row before it is kept, as the answer after it would.
    question = Question.model_validate_json((tmp_path / asked.question).read_text())
    first, second, *_ = question.rows
    assert first.cleaning == ""
    assert second.cleaning == asking.cleaning_change_said(FIRST_LEFT_OUT, CHANGED_LEFT_OUT)
    # Its words alone written, not the cleaning they come from.
    assert '"left_out":' not in (tmp_path / asked.question).read_text()


def _said_over(
    cleanings: Sequence[LeftOut],
    profiles: Profiles,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[list[str], AssistantSession]:
    """What the assistant says at each set of an active profile's session, each set's cleaning the
    next of `cleanings` (its rows the step's, nothing imaged, the first row kept each time), and
    the session after."""
    _, profile, folder = profiles["active"]
    left_outs = iter(cleanings)
    shown: list[Sequence[Row]] = []

    def made(
        _folder: Path,
        step: StepName,
        rows: Sequence[Row],
        _processing_of: object,
        places_m: Sequence[float],
        *_: object,
        **__: object,
    ) -> ImageSet:
        shown.append(rows)
        pictures = (None,) * len(places_m)
        return ImageSet(
            step=step,
            places_m=tuple(places_m),
            rows=tuple(
                SetRow(label=row.label, detail=row.detail, settings=row.settings, pictures=pictures)
                for row in rows
            ),
            left_out=next(left_outs),
        )

    monkeypatch.setattr(asking, "make_set", made)
    session = start(PROFILE, ProcessingMode.ACTIVE, tmp_path)
    said: list[str] = []
    for index in range(len(cleanings)):
        if index:
            session = keep(session, shown[-1][0], "user")
        session, asked = asking.next_question(
            session, profile, folder, tmp_path, cleaning=index == 0, workers=WORKERS
        )
        said.append(asked.said)
    assert len(shown) == len(cleanings)  # a set each call, none of the steps kept without asking
    return said, session


def test_a_sessions_cleaning_is_said_whole_once_then_only_as_it_changes(
    profiles: Profiles, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    said, _ = _said_over(
        (FIRST_LEFT_OUT, FIRST_LEFT_OUT, CHANGED_LEFT_OUT, CHANGED_LEFT_OUT),
        profiles,
        tmp_path,
        monkeypatch,
    )

    whole = asking.cleaning_said(FIRST_LEFT_OUT, ())
    assert said[0].startswith(whole)
    assert "cleaning" not in said[1] and "cleaning" not in said[3]
    assert said[2].startswith(asking.cleaning_change_said(FIRST_LEFT_OUT, CHANGED_LEFT_OUT))
    # Said whole once: never again as if new.
    assert sum(whole in one for one in said) == 1
    assert not any(asking.cleaning_said(CHANGED_LEFT_OUT, ()) in one for one in said)


def test_receivers_found_again_within_the_margin_are_no_change(
    profiles: Profiles, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The same receiver, its position read within POSITION_MARGIN_M: nothing said, no history.
    moved = FIRST_LEFT_OUT.replace(receivers_m=(45.0 + POSITION_MARGIN_M / 2,))
    said, session = _said_over((FIRST_LEFT_OUT, moved), profiles, tmp_path, monkeypatch)

    assert "cleaning" not in said[1]
    assert [event.kind for event in session.history].count("cleaning") == 1


def test_a_refused_request_leaves_the_profile_as_it_was(pac: Path) -> None:
    _asked(_call("start", {"profile": PROFILE, "mode": "active"}, "a"))
    _asked(_call("keep", {"row": 1}, "a"))
    before = _session(pac)

    # A window longer than the profile: refused once the next set is made.
    refused = _call("give", {"settings": {"windowing.receiver_count": 200}}, "a")

    assert refused.is_error and "200" in result_for_model(refused)
    assert _session(pac) == before


def _facts(receiver_count: int) -> ProfileFacts:
    """A profile of `receiver_count` receivers 1.5 m apart, shot along its length, its farthest shot
    160 m from a receiver."""
    return ProfileFacts(
        mode=ProcessingMode.ACTIVE,
        receiver_count=receiver_count,
        receiver_spacing_m=1.5,
        receiver_positions_m=tuple(1.5 * index for index in range(receiver_count)),
        survey_reach_m=160.0,
        cone=Cone(
            min_velocity_m_per_s=100.0,
            median_velocity_m_per_s=200.0,
            max_velocity_m_per_s=400.0,
            trace_count=50,
        ),
        sampling_frequency_hz=1_000.0,
        shortest_record_s=2.0,
    )


def test_selection_fallbacks_only_over_the_preset_s_threshold(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    passive = _facts(9).replace(mode=ProcessingMode.PASSIVE, survey_reach_m=None, cone=None)
    session = start(PROFILE, ProcessingMode.PASSIVE, tmp_path)

    fallbacks = asking.selection_fallbacks(session, "window_length", passive)

    assert [row.label for row in fallbacks] == ["Threshold 0.1", "Threshold 0.05", "Off"]
    assert asking.selection_fallbacks(session, "segment_selection", passive) == ()
    for given in ({SELECTION_THRESHOLD_SETTING: 0.3}, {"SelectionFK.min_velocity_m_per_s": 50.0}):
        assert asking.selection_fallbacks(give(session, given), "window_length", passive) == ()
    kept = session
    for step in ("window_length", "slicing", "segment_selection"):
        kept = keep(kept, rows(step, passive, {})[0], "user")
    assert asking.selection_fallbacks(kept, "window_length", passive) == ()
    active = start(PROFILE, ProcessingMode.ACTIVE, tmp_path / "active")
    assert asking.selection_fallbacks(active, "window_length", _facts(9)) == ()
    choices_file = tmp_path / "choices.yaml"
    choices_file.write_text("selection_thresholds: [0.3, 0.4]\n", encoding="utf-8")
    monkeypatch.setenv("PACO_ASSISTANT_CHOICES_FILE", str(choices_file))
    get_settings.cache_clear()
    assert asking.selection_fallbacks(session, "window_length", passive) == ()


def test_a_set_s_lowered_selection_is_said_before_it(
    test_records_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = test_records_dir / "test_passive_profile"
    # One window length (kept without asking), 2 places: the slicing set's 2 rows, 4 windows.
    choices_file = tmp_path / "choices.yaml"
    choices_file.write_text(
        "window_receiver_counts: [5]\nplace_count: 2\nsegment_crossing_counts: [3, 5]\n"
        "selection_thresholds: [null, 0.2]\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("PACO_ASSISTANT_CHOICES_FILE", str(choices_file))
    get_settings.cache_clear()
    selection_at(monkeypatch, 1.0)  # no segment passes it
    processing_folder = tmp_path / "processing"
    session = start(folder.name, ProcessingMode.PASSIVE, processing_folder)

    _, asked = asking.next_question(
        session, read_profile(folder), folder, processing_folder, workers=WORKERS
    )

    question = Question.load(processing_folder / asked.question)
    assert question.step == "slicing"
    assert question.lowered is not None and question.lowered.row.label == "Threshold 0.2"
    lowered, said = asking.lowered_said(question.lowered), asking.question_said(question)
    assert asked.said.endswith(f"{lowered} {said}")


def test_a_lowered_set_is_said() -> None:
    rows_by_label = {
        "Threshold 0.1": Row(
            label="Threshold 0.1",
            detail="by f-k energy",
            settings={SELECTION_THRESHOLD_SETTING: 0.1},
        ),
        "Off": Row(label="Off", detail="every segment kept", settings={"segment_selection": None}),
    }

    said = {
        label: asking.lowered_said(
            Lowered(row=row, threshold=0.2, failed_count=7, window_count=120)
        )
        for label, row in rows_by_label.items()
    }

    assert said == {
        "Threshold 0.1": "Segment selection threshold 0.1 for this set: threshold 0.2 kept no "
        "segment in 7 of 120 windows.",
        "Off": "Segment selection off for this set: threshold 0.2 kept no segment in 7 of 120 "
        "windows.",
    }
    # Where, once its places are known.
    placed = Lowered(
        row=rows_by_label["Off"], threshold=0.2, failed_count=2, window_count=24, failed_m=(4, 12)
    )
    assert asking.lowered_said(placed).endswith(
        "kept no segment in 2 of 24 windows (at 4 m and 12 m)."
    )


def test_a_step_with_one_row_is_kept_without_asking(tmp_path: Path) -> None:
    session = start(PROFILE, ProcessingMode.ACTIVE, tmp_path)

    kept, found, said = asking.rows_to_ask(session, _facts(9))

    assert [(one.step, one.row.label) for one in kept.kept] == [("window_length", "5 receivers")]
    assert next_step(kept) == "shots_used" and len(found) > 1
    assert said == ("Window length kept: 5 receivers.",)
    assert kept.history[-1].by == "paco"  # its one row PACo's
    # A step with rows to choose from is asked.
    assert asking.rows_to_ask(kept, _facts(9)) == (kept, found, ())


def test_one_value_of_the_user_s_is_kept_without_asking(tmp_path: Path) -> None:
    session = start(PROFILE, ProcessingMode.ACTIVE, tmp_path)

    kept, _, said = asking.rows_to_ask(session, _facts(96), [17])

    assert [one.row.label for one in kept.kept] == ["17 receivers"]
    assert said == ("Window length kept: 17 receivers.",)
    assert kept.history[-1].by == "user"  # its one row the user's value


def test_rows_the_given_settings_make_the_same_are_shown_once(tmp_path: Path) -> None:
    session = start(PROFILE, ProcessingMode.ACTIVE, tmp_path)
    session, every, _ = asking.rows_to_ask(session, _facts(96))
    session = keep(session, every[0], "user")
    _, shots, _ = asking.rows_to_ask(session, _facts(96))
    nearest = {"windowing.min_distance_m": 6.0}

    given = asking.distinct_rows(session.replace(given=nearest), shots)

    # The farthest shot's rows alone: the nearest given over them.
    assert len(given) == len({row.settings.get("windowing.max_distance_m") for row in shots})


def test_rows_the_given_settings_do_not_fit_are_left_out(tmp_path: Path) -> None:
    session = start(PROFILE, ProcessingMode.ACTIVE, tmp_path)
    session, every, _ = asking.rows_to_ask(session, _facts(96))
    session = keep(session, every[0], "user")
    _, shots, _ = asking.rows_to_ask(session, _facts(96))
    # A nearest shot at 30 m: the farthest at 20 m, 1/8 of the reach, cannot be.
    nearest = {"windowing.min_distance_m": 30.0}

    given = asking.distinct_rows(session.replace(given=nearest), shots)

    assert given and all(row.settings.get("windowing.max_distance_m") != 20.0 for row in given)


def test_a_step_whose_setting_is_given_is_the_user_s(tmp_path: Path) -> None:
    session = start(PROFILE, ProcessingMode.ACTIVE, tmp_path)
    given = {
        "windowing.receiver_count": 21,
        "windowing.min_distance_m": 6.0,
        "Mute.min_velocity_m_per_s": 100.0,
        "Mute.max_velocity_m_per_s": 800.0,
        "image_stacking": "StackImagesRoot",
    }

    kept, found, said = asking.rows_to_ask(session.replace(given=given), _facts(96))

    # Not asked: each kept as the user gave it, saying what runs.
    assert next_step(kept) is None and found == ()
    assert said == (
        "Window length: yours, 21 receivers (30 m).",
        "Shots used: yours, 6 m to the profile's reach.",
        "Signal muting: yours, 100 to 800 m/s.",
        "Dispersion image stacking: yours, Root.",
    )
    assert kept.kept[0].row.label == "yours, 21 receivers"
    assert {event.by for event in kept.history if event.kind == "step"} == {"user"}


def test_a_setting_given_of_a_step_kept_asks_from_it_again(tmp_path: Path) -> None:
    session = start(PROFILE, ProcessingMode.ACTIVE, tmp_path)
    session, lengths, _ = asking.rows_to_ask(session, _facts(96))
    session = keep(session, lengths[0], "user")
    session, shots, _ = asking.rows_to_ask(session, _facts(96))
    session = keep(session, shots[0], "user")

    given = asking.give_profile(session, {"windowing.length_m": 30}, (), 1.5)

    # Back at the window length, now the user's; the shots asked again with it.
    assert given.kept == () and given.given["windowing.receiver_count"] == 21
    kept, found, said = asking.rows_to_ask(given, _facts(96))
    assert said == ("Window length: yours, 21 receivers (30 m).",)
    assert next_step(kept) == "shots_used" and len(found) > 1
    # A setting no step asks keeps the rows kept.
    banded = asking.give_profile(session, {"DispersionPhaseShift.max_frequency_hz": 40}, (), 1.5)
    assert banded.kept == session.kept


def test_asking_a_step_again_takes_back_what_was_given_of_it(tmp_path: Path) -> None:
    given = {"windowing.receiver_count": 21, "DispersionPhaseShift.max_frequency_hz": 40}
    session = start(PROFILE, ProcessingMode.ACTIVE, tmp_path).replace(given=given)
    session, _, _ = asking.rows_to_ask(session, _facts(96))

    again = asking.ask_step(session, "window_length", None)

    assert again.given == {"DispersionPhaseShift.max_frequency_hz": 40}
    _, found, said = asking.rows_to_ask(again, _facts(96))
    assert len(found) > 1 and said == ()


@pytest.mark.parametrize(
    ("place_count", "taken"),
    [(MIN_PLACE_COUNT - 1, False), (MAX_PLACE_COUNT, True), (MAX_PLACE_COUNT + 1, False)],
)
def test_a_set_s_places_are_bounded_as_the_choices_file_bounds_them(
    tmp_path: Path, place_count: int, taken: bool
) -> None:
    session = start(PROFILE, ProcessingMode.ACTIVE, tmp_path)

    if taken:
        assert asking.ask_step(session, None, place_count).place_count == place_count
    else:
        with pytest.raises(ValueError, match=f"between {MIN_PLACE_COUNT} and {MAX_PLACE_COUNT}"):
            asking.ask_step(session, None, place_count)


def test_no_values_are_refused(tmp_path: Path) -> None:
    session = start(PROFILE, ProcessingMode.ACTIVE, tmp_path)

    with pytest.raises(ValueError, match="Window length"):
        asking.rows_to_ask(session, _facts(96), [])


def test_a_mode_the_profile_does_not_run_is_refused(pac: Path) -> None:
    refused = _call("start", {"profile": PROFILE, "mode": "passive"}, "a")

    assert refused.is_error and "active, passive-active" in result_for_model(refused)
    # No session started for it.
    assert sorted(path.name for path in (pac / PROFILE / "assistant").iterdir()) == ["1"]


def test_a_set_says_how_many_windows_failed_and_why(tmp_path: Path) -> None:
    session = start(PROFILE, ProcessingMode.ACTIVE, tmp_path)
    why = "The FK selection kept none of the 30 segments (|FK ratio| > 0.2). Lower its threshold."

    def picture(xmid_m: float) -> Picture:
        return Picture(
            file=f"pictures/{xmid_m:g}.png",
            xmid_m=xmid_m,
            min_frequency_hz=5.0,
            max_frequency_hz=60.0,
            min_velocity_m_per_s=50.0,
            max_velocity_m_per_s=600.0,
        )

    rows = (
        SetRow(label="5 receivers", detail="", settings={}, pictures=(picture(4), picture(8))),
        SetRow(
            label="7 receivers",
            detail="",
            settings={},
            pictures=(None, picture(8)),
            errors=(why, None),
        ),
    )
    image_set = ImageSet(step="window_length", places_m=(4.0, 8.0), rows=rows)

    said = asking.question_said(set_question(session, image_set))

    assert said.endswith(
        f"2 rows at 2 places, xmid 4 and 8 m: 1. 5 receivers; 2. 7 receivers. "
        f"1 of 4 windows failed: {why}"
    )
    # Windows failing for other reasons: each reason said, with how many it stopped.
    other = "Every record, or all but 2 of its receivers, excluded."
    third = SetRow(
        label="9 receivers", detail="", settings={}, pictures=(None, None), errors=(other, why)
    )
    image_set = image_set.replace(rows=(*rows, third))

    said = asking.question_said(set_question(session, image_set))

    assert said.endswith(f"3 of 6 windows failed. 2: {why} 1: {other}")


def test_a_set_says_its_rows_and_its_places(tmp_path: Path) -> None:
    # What the choosing page shows the user, the model reads: each row's words, the windows'
    # middles; a remark naming a row or a place is then the model's to act on.
    session = start(PROFILE, ProcessingMode.ACTIVE, tmp_path)
    rows = tuple(
        SetRow(label=label, detail=detail, settings={}, pictures=(None,) * 3)
        for label, detail in (("Usual cone", "100 to 800 m/s"), ("Wider cone", "39 to 314 m/s"))
    )
    image_set = ImageSet(step="window_length", places_m=(4.0, 10.0, 16.0), rows=rows)

    said = asking.question_said(set_question(session, image_set))

    assert said.endswith(
        "2 rows at 3 places, xmid 4 to 16 m every 6 m: 1. Usual cone, 100 to 800 m/s; "
        "2. Wider cone, 39 to 314 m/s."
    )
    # More places asked than the profile holds windows: said, not capped silently.
    said = asking.question_said(set_question(session, image_set), place_count=12)
    assert "2 rows at 3 places (every window the profile holds), xmid 4 to 16 m every 6 m" in said


def test_the_set_that_computes_the_profile_says_so(tmp_path: Path) -> None:
    session = start(PROFILE, ProcessingMode.ACTIVE, tmp_path)

    def computes(step: StepName, given: dict[str, object]) -> bool:
        image_set = ImageSet(step=step, places_m=(), rows=())
        return set_question(session.replace(given=given), image_set).computes_profile

    # The last step's row computes the profile; the first's asks the next step.
    assert computes("image_stacking", {}) and not computes("window_length", {})
    # Every later step's setting given, the first step's row computes the profile; one left, not.
    later: dict[str, object] = {
        "windowing.min_distance_m": 6.0,
        "Mute.min_velocity_m_per_s": 100.0,
        "image_stacking": "StackImagesRoot",
    }
    assert computes("window_length", later)
    del later["image_stacking"]
    assert not computes("window_length", later)

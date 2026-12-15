"""The assistant's conversation (paco.server's asking tools on paco.assistant.asking): a line
taken through its steps on PACo's server, in memory, as PAC's chat takes it, each step a question
that ends the turn, on PAC's folders made in a test's own folder (the stored active line a field
profile)."""

import shutil
import threading
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import anyio
import pytest
from assistant_lines import SHORT_SAMPLING, WORKERS, Lines
from mcp import Client
from mcp.types import CallToolResult
from scripted_model import ScriptedModel, asks_for, says
from sigpipe.applications.line.folder import window_folder
from sigpipe.applications.line.inversion import load_result
from sigpipe.applications.line.manifest import MANIFEST_FILE, RunManifest
from sigpipe.applications.line.processing import ProcessingMode
from sigpipe.objects.records.cone import Cone

from paco import jobs, server
from paco.agent.conversion import result_for_model
from paco.agent.loop import Agent
from paco.assistant import asking
from paco.assistant.questions import Asked, Question
from paco.assistant.record import read_assistant_record
from paco.assistant.session import AssistantSession, keep, load, next_step, save, start
from paco.assistant.steps import LineFacts
from paco.settings import get_settings

# The profile the tests take through its steps, a field one.
PROFILE = "line"
# The places a test's sets show: few, for speed (the default is PLACE_COUNT).
PLACE_COUNT = 3
# How long a test waits for what a thread does, s: far over what it takes.
TIMEOUT_S = 60.0


@pytest.fixture
def pac(lines: Lines, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """PAC's folders in `tmp_path`, as PACo's settings name them: the stored active line a field
    profile (PROFILE); its session started, its sets PLACE_COUNT places wide and its inversions
    short (SHORT_SAMPLING, given): the processing folder."""
    for folder in ("records", "modeling", "processing", "silex_models"):
        monkeypatch.setenv(f"PACO_{folder.upper()}_DIR", str(tmp_path / folder))
    monkeypatch.setenv("PACO_WORKERS", str(WORKERS))
    get_settings.cache_clear()
    shutil.copytree(lines["active"][2], tmp_path / "records" / PROFILE)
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
    """Each test's job ended and its conversations' lines forgotten before the next starts."""
    yield
    job = jobs.JOBS.last
    if job is not None:
        job.stop.set()
        assert job.done.wait(TIMEOUT_S)
    jobs.JOBS.last = None
    server.LINES.clear()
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


def _call(tool: str, arguments: dict[str, Any], conversation: str) -> CallToolResult:
    """A call of `tool` on PACo's server, in memory, in `conversation` (its id, as the chat's
    calls carry it)."""

    async def call() -> CallToolResult:
        async with Client(server.server) as client:
            return await client.call_tool(tool, arguments, meta={"conversation": conversation})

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


def _question(processing_folder: Path, file: str) -> Question:
    return Question.load(processing_folder / file)


def _session(processing_folder: Path) -> AssistantSession:
    """The line's session, as last saved."""
    return load(PROFILE, "1", processing_folder)


def test_a_whole_line_through_its_questions(pac: Path) -> None:
    # Every window of the line but those at 4 and 6 m left out of the inversion: two inverted.
    left_out_m = [float(xmid_m) for xmid_m in range(8, 47)]
    model = ScriptedModel(
        asks_for(("start", {"profile": PROFILE, "mode": "active"})),
        *(asks_for(("keep", {"row": 1})) for _ in range(4)),
        asks_for(("invert", {"left_out_m": left_out_m})),
        says("Inverted."),
    )

    answers, asked = _converse(model, "Process line in active mode.", *["Row 1"] * 4, "Invert.")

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
    # Refused, saying what fits, nothing asked: a length longer than half the line.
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
    assert left_out and left_out[0] in started.said

    _asked(_call("give", {"records_kept": [left_out[0]]}, "a"))

    assert _session(pac).records_kept == (left_out[0],)
    refused = _call("give", {"records_kept": ["1.mseed"]}, "a")
    assert refused.is_error and left_out[0] in result_for_model(refused)


def test_two_conversations_share_a_line_s_session(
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
    job = jobs.JOBS.last
    assert job is not None and job.done.wait(TIMEOUT_S) and job.error is None
    assert [one.step for one in _session(pac).kept] == ["window_length"]


def test_start_says_what_the_cleaning_did(pac: Path) -> None:
    started = _asked(_call("start", {"profile": PROFILE, "mode": "active"}, "a"))
    # The stored line's cleaning leaves out its interior shots; their trigger is not measured.
    for name in _session(pac).records_left_out:
        assert name in started.said

    both = asking.cleaning_said(("2.mseed", "3.mseed"), 0.05)

    assert "2.mseed" in both and "3.mseed" in both and "0.05 s" in both
    records = asking.cleaning_said(("2.mseed",), None)
    trigger = asking.cleaning_said((), 0.05)
    assert "2.mseed" in records and "0.05" not in records
    assert "0.05 s" in trigger and "mseed" not in trigger
    assert asking.cleaning_said((), None) == ""


def _line(receiver_count: int) -> LineFacts:
    """A line of `receiver_count` receivers 1.5 m apart, shot along its length, its farthest shot
    160 m from a receiver."""
    return LineFacts(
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


def test_a_step_with_one_row_is_kept_without_asking(tmp_path: Path) -> None:
    session = start(PROFILE, ProcessingMode.ACTIVE, tmp_path)

    kept, found, said = asking.rows_to_ask(session, _line(9))

    assert [(one.step, one.row.label) for one in kept.kept] == [("window_length", "5 receivers")]
    assert next_step(kept) == "shots_used" and len(found) > 1
    assert said == ("Window length kept: 5 receivers.",)
    # A step with rows to choose from is asked.
    assert asking.rows_to_ask(kept, _line(9)) == (kept, found, ())


def test_one_value_of_the_user_s_is_kept_without_asking(tmp_path: Path) -> None:
    session = start(PROFILE, ProcessingMode.ACTIVE, tmp_path)

    kept, _, said = asking.rows_to_ask(session, _line(96), [17])

    assert [one.row.label for one in kept.kept] == ["17 receivers"]
    assert said == ("Window length kept: 17 receivers.",)


def test_rows_the_given_settings_make_the_same_are_shown_once(tmp_path: Path) -> None:
    session = start(PROFILE, ProcessingMode.ACTIVE, tmp_path)
    session, every, _ = asking.rows_to_ask(session, _line(96))
    session = keep(session, every[0])
    _, shots, _ = asking.rows_to_ask(session, _line(96))
    nearest = {"windowing.min_distance_m": 6.0}

    _, given, _ = asking.rows_to_ask(session.replace(given=nearest), _line(96))

    # The farthest shot's rows alone: the nearest given over them.
    assert len(given) == len({row.settings.get("windowing.max_distance_m") for row in shots})


def test_rows_the_given_settings_do_not_fit_are_left_out(tmp_path: Path) -> None:
    session = start(PROFILE, ProcessingMode.ACTIVE, tmp_path)
    session, every, _ = asking.rows_to_ask(session, _line(96))
    session = keep(session, every[0])
    # A nearest shot at 30 m: the farthest at 20 m, 1/8 of the reach, cannot be.
    nearest = {"windowing.min_distance_m": 30.0}

    _, given, _ = asking.rows_to_ask(session.replace(given=nearest), _line(96))

    assert given and all(row.settings.get("windowing.max_distance_m") != 20.0 for row in given)


def test_no_values_are_refused(tmp_path: Path) -> None:
    session = start(PROFILE, ProcessingMode.ACTIVE, tmp_path)

    with pytest.raises(ValueError, match="Window length"):
        asking.rows_to_ask(session, _line(96), [])


def test_a_mode_the_profile_does_not_run_is_refused(pac: Path) -> None:
    refused = _call("start", {"profile": PROFILE, "mode": "passive"}, "a")

    assert refused.is_error and "active, passive-active" in result_for_model(refused)
    # No session started for it.
    assert sorted(path.name for path in (pac / PROFILE / "assistant").iterdir()) == ["1"]

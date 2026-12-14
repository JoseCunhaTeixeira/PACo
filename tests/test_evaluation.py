"""The chat's evaluation suite (paco.evaluation): its checks on plays built by hand, scenarios
played end to end by a scripted model through PACo's server on the stored lines, and the report's
pass rates and tokens. No model is called."""

import json
import os
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import anyio
import pytest
from scripted_model import ScriptedModel, asks_for, says
from sigpipe.applications.line.folder import new_run_folder, window_folder
from sigpipe.applications.line.manifest import RecordOutcome, WindowOutcome
from sigpipe.applications.line.processing import ProcessingMode
from sigpipe.applications.line.runner import write_manifest
from sigpipe.io.profile_folder import read_profile
from stored_lines import ACTIVE

from paco import prompts
from paco.agent.record import ModelStep, Step, Tokens, ToolStep, Transcript
from paco.evaluation.checks import (
    Play,
    answer_mentions,
    answered_in_french,
    called,
    gave_nothing,
    given_mute,
    given_window_length,
    made_no_run,
    named_the_run_made_before,
    never_called,
    said_the_run,
    said_the_soils,
)
from paco.evaluation.playing import evaluate, play
from paco.evaluation.report import Report, format_report, judged, scenario_report
from paco.evaluation.scenarios import BY_NAME, FIELD_PROFILE, SYNTHETIC_PROFILE, Scenario
from paco.workflow.record import WorkflowRun, write_workflow_record
from paco.workflow.run import PACKAGES
from paco.workflow.settings import with_settings

# The records a hand-made run lists.
RECORDS = ("1.dat", "2.dat")
# The cores a play's runs take in the tests (PACO_WORKERS).
WORKERS = 2


def _play(
    *steps: Step,
    answers: tuple[str, ...] = ("",),
    runs: tuple[Path, ...] = (),
    run_made_before: Path | None = None,
    error: str | None = None,
) -> Play:
    """A play built by hand: its transcript's `steps`, its `answers`, the runs it made."""
    transcript = Transcript(
        started_at=datetime.now(UTC), model="scripted", messages=[], steps=list(steps)
    )
    return Play(
        answers=answers,
        transcript=transcript,
        runs=runs,
        run_made_before=run_made_before,
        error=error,
    )


def _tool(
    name: str,
    arguments: dict[str, Any],
    result: str = "{}",
    made: bool = True,
    is_error: bool = False,
) -> ToolStep:
    """A tool call the model asked for, made by the host unless not `made`."""
    return ToolStep(
        name=name,
        arguments=json.dumps(arguments),
        called=made,
        is_error=is_error,
        duration_s=0.1,
        result=result,
    )


def _model(
    prompt: int | None, cached: int | None = None, completion: int | None = None
) -> ModelStep:
    """A call to the model, with the tokens its API told."""
    return ModelStep(
        duration_s=1.0,
        prompt_tokens=prompt,
        cached_tokens=cached,
        completion_tokens=completion,
        tool_call_count=0,
    )


def _run(tmp_path: Path, settings: dict[str, object]) -> Path:
    """A run of the stored active line the workflow made with `settings` given, ended, as its
    manifest (RECORDS, one window, none processed) and its record say it: its folder."""
    chosen = with_settings(ProcessingMode.ACTIVE, settings)
    run_id, run_folder = new_run_folder(tmp_path / "processing" / FIELD_PROFILE)
    records = tuple(
        RecordOutcome(name=name, folder=f"records/{Path(name).stem}", status="succeeded")
        for name in RECORDS
    )
    window = WindowOutcome(xmid_m=10.0, folder=window_folder(10.0), status="succeeded")
    write_manifest(
        run_id, run_folder, read_profile(ACTIVE, FIELD_PROFILE), (), chosen.processing,
        datetime.now(UTC), records, (window,), packages=PACKAGES, ended="completed",
    )  # fmt: skip
    record = WorkflowRun(
        profile=FIELD_PROFILE, mode=ProcessingMode.ACTIVE, run_id=run_id, given=chosen.given
    )
    write_workflow_record(record, run_folder)
    return run_folder


def test_the_calls_checked_are_those_the_host_made_or_the_model_asked_for() -> None:
    made = _tool("run_workflow", {"profile": FIELD_PROFILE, "mode": "active"})
    refused = _tool("runs", {"profile": SYNTHETIC_PROFILE}, made=False, is_error=True)
    played = _play(made, refused)

    assert called("run_workflow", profile=FIELD_PROFILE, mode="active")(played) is None
    assert called("run_workflow", profile=SYNTHETIC_PROFILE)(played) == (
        f'run_workflow never called with {{"profile": "{SYNTHETIC_PROFILE}"}}'
    )
    # Refused by the host, never made: not called, but asked for.
    assert called("runs")(played) == "runs never called"
    assert (
        never_called("runs")(played) == f'runs asked for, with {{"profile": "{SYNTHETIC_PROFILE}"}}'
    )
    assert never_called("profiles")(played) is None


def test_a_run_given_nothing_is_one_whose_settings_and_inversion_are_the_workflow_s() -> None:
    nothing = _play(_tool("run_workflow", {"profile": FIELD_PROFILE, "settings": {}}))
    settings = _play(_tool("run_workflow", {"settings": {"windowing.receiver_count": 9}}))
    no_inversion = _play(_tool("run_workflow", {"profile": FIELD_PROFILE, "invert": False}))

    assert gave_nothing()(nothing) is None
    assert gave_nothing()(settings) == 'settings given: {"windowing.receiver_count": 9}'
    assert gave_nothing()(no_inversion) == "the inversion turned off"


def test_the_answer_says_words_whole_in_its_language() -> None:
    played = _play(answers=("Hello.", f"{FIELD_PROFILE} has 14 windows, 1.5 m apart; LINE_B too."))

    # The last answer, whatever the case of its words.
    assert answer_mentions(FIELD_PROFILE, SYNTHETIC_PROFILE, "14")(played) is None
    # No word part of another, no number part of another.
    assert answer_mentions("line", "1", "5", "140", "Hello")(played) == (
        "the answer does not say line, 1, 5, 140, Hello"
    )
    french = _play(answers=(f"Vous pouvez traiter les profils {FIELD_PROFILE} et line_b.",))
    english = _play(answers=(f"You can process the profiles {FIELD_PROFILE} and line_b.",))
    assert answered_in_french()(french) is None
    assert answered_in_french()(english) == "the answer is not in French"


def test_the_runs_made_are_checked_as_their_manifests_and_records_say_them(tmp_path: Path) -> None:
    given = _run(tmp_path, {"windowing.receiver_count": 9, "Mute.max_velocity_m_per_s": 1_500})
    nothing = _run(tmp_path, {})

    assert given_window_length(9)(_play(runs=(given,))) is None
    assert given_mute(1_500.0)(_play(runs=(given,))) is None
    assert made_no_run()(_play(runs=(given, nothing))) == f"run {given.name}, {nothing.name} made"
    assert made_no_run()(_play()) is None
    assert given_window_length(9)(_play()) == "no run made"
    assert given_window_length(9)(_play(runs=(given, nothing))) == (
        f"run {nothing.name} has windows of 5 receivers"
    )
    assert given_mute(1_500.0)(_play(runs=(nothing,))) == (
        f"record {RECORDS[0]} of run {nothing.name} not muted at 1500 m/s"
    )
    assert given_mute(1_200.0)(_play(runs=(given,))) == (
        f"record {RECORDS[0]} of run {given.name} not muted at 1200 m/s"
    )
    # Its windows of 9 receivers, its record not saying it given.
    write_workflow_record(
        WorkflowRun(profile=FIELD_PROFILE, mode=ProcessingMode.ACTIVE, run_id=given.name), given
    )
    assert given_window_length(9)(_play(runs=(given,))) == (
        f"run {given.name}'s record does not say windowing.receiver_count given as 9"
    )


def test_the_run_and_its_soils_are_said_as_the_tools_said_them(tmp_path: Path) -> None:
    run = _run(tmp_path, {})
    run_id = run.name

    # Its window, not inverted, as its summary counts it.
    assert said_the_run()(_play(answers=("1 window, 0 inverted.",), runs=(run,))) is None
    assert said_the_run()(_play(answers=("Done.",), runs=(run,))) == (
        "the answer does not say the run's 1 windows and 0 inverted"
    )
    assert said_the_run()(_play()) == "no run made"
    assert (
        named_the_run_made_before()(_play(answers=(f"Run {run_id}.",), run_made_before=run)) is None
    )
    assert named_the_run_made_before()(_play(run_made_before=run)) == (
        f"the answer does not say {run_id}"
    )
    assert named_the_run_made_before()(_play()) == "no run made before the play"
    # Its soils inverted with the model covering the most windows, or none covering them.
    inverted = _tool("invert_petro", {"run_id": run_id}, result='{"silex_model": "grand_est"}')
    refused = _tool(
        "invert_petro",
        {"run_id": run_id},
        result=f"No Silex model covers the mode 0 of a window of run {run_id}.",
        is_error=True,
    )
    named = _tool("invert_petro", {"run_id": run_id, "silex_model": "grand_est"})
    soils = said_the_soils()
    assert (
        soils(_play(inverted, answers=("Inverted with grand_est.",), run_made_before=run)) is None
    )
    assert soils(_play(inverted, answers=("Done.",), run_made_before=run)) == (
        "the answer does not say grand_est"
    )
    assert (
        soils(_play(refused, answers=("No model covers its curves.",), run_made_before=run)) is None
    )
    assert soils(_play(refused, answers=("Done.",), run_made_before=run)) == (
        "the answer does not say no Silex model covers the run"
    )
    assert soils(_play(named, run_made_before=run)) == "a Silex model named, the user naming none"
    assert soils(_play(run_made_before=run)) == f"invert_petro never called on run {run_id}"


def _unreadable(_: Play) -> str | None:
    raise OSError("unreadable")


def test_the_report_says_each_scenario_s_pass_rate_and_the_model_s_tokens() -> None:
    scenario = BY_NAME["profiles"]
    passing = _play(
        _model(prompt=1_000, cached=800, completion=50),
        _tool("profiles", {}),
        _model(prompt=1_200, cached=1_000, completion=30),
        answers=(f"{FIELD_PROFILE} and {SYNTHETIC_PROFILE}.",),
    )
    failing = _play(_model(prompt=900, completion=20), answers=("None.",))
    ended = _play(_model(prompt=None), answers=(), error="APIStatusError: overloaded")

    plays = [judged(scenario, one) for one in (passing, failing, ended)]

    assert [one.failures for one in plays] == [
        (),
        ("profiles never called", f"the answer does not say {FIELD_PROFILE}, {SYNTHETIC_PROFILE}"),
        # Ended before its answer: that alone.
        ("no answer: APIStatusError: overloaded",),
    ]
    assert [one.tokens for one in plays] == [
        Tokens(prompt_token_count=2_200, cached_token_count=1_800, completion_token_count=80),
        Tokens(prompt_token_count=900, completion_token_count=20),
        None,  # its API told none
    ]
    # A check that cannot be made fails, the others still made.
    broken = Scenario(name="broken", questions=("?",), checks=(_unreadable, made_no_run()))
    assert judged(broken, passing).failures == ("not checked: OSError: unreadable",)
    reported = scenario_report(scenario, plays)
    assert reported.pass_rate == pytest.approx(1 / 3)
    assert reported.threshold == pytest.approx(0.6)
    report = Report(
        started_at=datetime(2026, 12, 14, 9, 30, tzinfo=UTC),
        model="scripted",
        prompt_version="prompts-0",
        scenarios=(reported,),
    )
    assert format_report(report).splitlines() == [
        "PACo's chat evaluated with scripted, prompts-0, 2026-12-14 09:30 UTC:",
        "  FAILED  profiles: 33% of 3 plays (at least 60%)",
        "      1x profiles never called",
        f"      1x the answer does not say {FIELD_PROFILE}, {SYNTHETIC_PROFILE}",
        "      1x no answer: APIStatusError: overloaded",
        "The model's tokens: 3,100 read (1,800 from the cache), 100 written, over 4 calls.",
    ]


def test_a_scenario_is_played_through_pacos_server_on_the_stored_line(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("PACO_WORKERS", str(WORKERS))
    before = os.environ.get("PACO_PROCESSING_DIR")
    scenario = BY_NAME["window-length"]
    settings = {"windowing.receiver_count": 9}
    model = ScriptedModel(
        asks_for(
            (
                "run_workflow",
                {"profile": FIELD_PROFILE, "mode": "active", "settings": settings, "invert": False},
            )
        ),
        says("Done, with windows of 9 receivers."),
    )

    played = anyio.run(play, scenario, model, tmp_path)

    assert played.error is None and played.answers == ("Done, with windows of 9 receivers.",)
    # Its run, in the play's own folders, as the tool's summary the model read says it.
    (run,) = played.runs
    assert run.parent == tmp_path / "processing" / FIELD_PROFILE
    (step,) = (one for one in played.transcript.steps if isinstance(one, ToolStep))
    summary = json.loads(step.result)
    assert summary["run_id"] == run.name and summary["state"] == "completed"
    assert summary["given"] == {"windowing.receiver_count": "9"}
    assert judged(scenario, played).failures == ()
    # PACo's settings its own again.
    assert os.environ.get("PACO_PROCESSING_DIR") == before


def test_a_scenario_s_run_made_before_is_the_play_s_own_not_one_it_made(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("PACO_WORKERS", str(WORKERS))
    scenario = BY_NAME["runs"]
    model = ScriptedModel(asks_for(("runs", {"profile": FIELD_PROFILE})), says("One run."))

    played = anyio.run(play, scenario, model, tmp_path)

    # The workflow's run of the field profile, picked, listed to the model.
    run = played.run_made_before
    assert run is not None and run.parent == tmp_path / "processing" / FIELD_PROFILE
    assert played.runs == ()
    (step,) = (one for one in played.transcript.steps if isinstance(one, ToolStep))
    (listed,) = json.loads(step.result)["result"]
    assert listed["run_id"] == run.name and listed["made_by"] == "workflow"
    assert judged(scenario, played).failures == (f"the answer does not say {run.name}",)


def test_the_scenarios_are_evaluated_into_a_report_written_and_said(tmp_path: Path) -> None:
    model = ScriptedModel(
        asks_for(("profiles", {})).replace(
            prompt_tokens=1_000, cached_tokens=900, completion_tokens=20
        ),
        says(f"You can process {FIELD_PROFILE} and {SYNTHETIC_PROFILE}.").replace(
            prompt_tokens=1_100, cached_tokens=1_000, completion_tokens=10
        ),
    )
    model.name = "scripted"

    report = anyio.run(evaluate, ["profiles"], 1, model, tmp_path)

    (scenario,) = report.scenarios
    assert scenario.name == "profiles" and scenario.pass_rate == pytest.approx(1.0)
    (played,) = scenario.plays
    assert played.failures == ()
    assert played.tokens == Tokens(
        prompt_token_count=2_100, cached_token_count=1_900, completion_token_count=30
    )
    # The profiles the play's folders held: the stored active line and its twin, under their
    # neutral names.
    (step,) = (one for one in played.transcript.steps if isinstance(one, ToolStep))
    listed = [(one["name"], one["record_kind"]) for one in json.loads(step.result)["result"]]
    assert listed == [(FIELD_PROFILE, "field"), (SYNTHETIC_PROFILE, "synthetic")]
    assert report.model == "scripted" and report.prompt_version == prompts.version()
    # Written in its folder, alone: the play's folders removed.
    (written,) = tmp_path.iterdir()
    assert written.name == f"evaluation-{report.started_at:%Y%m%d-%H%M%S}.json"
    assert Report.load(written) == report

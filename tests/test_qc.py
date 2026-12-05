import json
import os
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from pydantic import TypeAdapter, ValidationError
from sigpipe.algorithms.picking.dispersion.tracking import PickingParameters
from sigpipe.algorithms.presets import PresetError, apply_overrides, make_preset
from sigpipe.dataio.dispersion.picks import CURVES_FILE
from sigpipe.dataio.run import RunError, RunManifest, find_run, load_image, load_manifest
from sigpipe.dataio.run.history import LOG_VERSION
from sigpipe.runs import run_processing

from paco import logs
from paco.qc import (
    ATTEMPTS_FOLDER,
    CONFIG_FILE,
    LINE,
    LOG_FILE,
    REPORT_FILE,
    STAGE_FILES,
    Action,
    Attempt,
    Budgets,
    ExcludeRecord,
    ExcludeTraces,
    Flag,
    GateResult,
    Keep,
    Kept,
    MadeBy,
    Metric,
    Override,
    QCConfig,
    Reject,
    Stage,
    afresh,
    append_attempt,
    archived_attempts,
    attempts_of,
    build_report,
    can_retry,
    changed_settings,
    check_budget,
    describe,
    downstream,
    invalidate,
    judge_run,
    latest,
    load_qc_config,
    read_attempts,
    read_qc_config,
    read_report,
    record_result,
    redo,
    refused,
    rerun_phase_shift,
    rerun_picking,
    retries_at_gate,
    retries_by_unit,
    retries_in_run,
    run_budget,
    snapshot_qc_config,
    stage_index,
    stretches,
    summarize_report,
    write_report,
    xmid_of,
)
from paco.qc.budgets import was_refused
from paco.qc.curves import _retries as retries  # pyright: ignore[reportPrivateUsage]
from paco.qc.g3_curve import CurveThresholds
from paco.qc.log import ASKED, LINE_CHANGE
from paco.qc.loops import RetryBudget, deep_merge, next_try, unchanged
from paco.qc.report import merged
from paco.qc.used import picking_used, processing_used
from paco.settings import Settings

SMALL_WINDOWS = {"masw": {"length": 24, "step": 24}}

WHEN = datetime(2026, 9, 24, 12, 0, tzinfo=UTC)

RIDGE_AT_VMAX = Flag(
    name="ridge_at_vmax",
    message="The energy maximum sits at vmax: the velocity range is too narrow.",
    stage="phase_shift",
    action=Override(stage="phase_shift", overrides={"dispersion": {"vmax": 1_500}}),
)
DEAD_TRACE = Flag(
    name="dead_trace",
    message="Trace 7 is dead.",
    stage="preprocessing",
    action=ExcludeRecord(record="2.dat"),
    fixable=False,
)


def _manifest(xmids: list[float]) -> RunManifest:
    return RunManifest.model_validate(
        {
            "run_id": "20260924-120000-abcd",
            "profile": {
                "name": "line",
                "kind": "active",
                "n_records": 1,
                "n_receivers": 96,
                "receiver_x_range_m": [0.0, 95.0],
                "receiver_spacing_m": 1.0,
                "sampling_rate_hz": 1_000.0,
                "nyquist_hz": 500.0,
                "record_duration_range_s": [1.0, 1.0],
                "source_x_range_m": [0.0, 0.0],
            },
            "preset": {"mode": "active"},
            "versions": {},
            "started_at": "2026-09-24T12:00:00Z",
            "finished_at": "2026-09-24T12:00:10Z",
            "n_positions": len(xmids),
            "windows": [
                {"xmid": xmid, "folder": f"xmid_{xmid:.2f}", "status": "succeeded"}
                for xmid in xmids
            ],
        }
    )


def _attempt(
    unit: str,
    stage: str,
    attempt: int,
    triggered_by: str = "initial",
    result: GateResult | None = None,
) -> Attempt:
    return Attempt(
        unit=unit,
        stage=stage,  # pyright: ignore[reportArgumentType]
        attempt=attempt,
        parameters={},
        triggered_by=triggered_by,
        started_at=WHEN,
        finished_at=WHEN,
        status="succeeded",
        results={} if result is None else {result.gate: result},
    )


# ---------------------------------------------------------------- one language for every gate


def test_stages_are_in_pipeline_order() -> None:
    assert stage_index("preprocessing") < stage_index("phase_shift") < stage_index("picking")
    assert stage_index("inversion") == 3


def test_actions_round_trip_through_json_by_kind() -> None:
    actions = TypeAdapter(list[Action])
    given: list[Action] = [
        Override(stage="picking", overrides={"corridor": 0.2}),
        ExcludeRecord(record="2.dat"),
        Reject(reason="budget spent"),
        Keep(note="geology"),
    ]

    assert actions.validate_json(actions.dump_json(given)) == given


def test_a_gate_result_records_each_metric_with_its_threshold() -> None:
    result = GateResult(
        gate="G2",
        unit="xmid_12.50",
        verdict="retry",
        metrics=(
            Metric(name="coherent_columns", value=0.4, threshold=0.6, bound="min", passed=False),
        ),
        flags=(RIDGE_AT_VMAX,),
        kept=Kept(band_hz=(5.0, 60.0), n_traces=24),
    )

    assert GateResult.model_validate_json(result.model_dump_json()) == result
    with pytest.raises(ValidationError):
        GateResult(gate="G2", unit="xmid_12.50", verdict="maybe")  # pyright: ignore[reportArgumentType]


# ---------------------------------------------------------------- the QC log


def test_the_log_is_appended_and_read_back_in_order(tmp_path: Path) -> None:
    first = _attempt("xmid_12.50", "phase_shift", 1)
    second = _attempt("xmid_12.50", "phase_shift", 2, "G2:ridge_at_vmax")

    assert read_attempts(tmp_path) == ()
    append_attempt(tmp_path, first)
    append_attempt(tmp_path, second)

    read = read_attempts(tmp_path)
    assert [(one.attempt, one.triggered_by) for one in read] == [
        (1, "initial"),
        (2, "G2:ridge_at_vmax"),
    ]
    assert len((tmp_path / LOG_FILE).read_text(encoding="utf-8").splitlines()) == 2
    assert latest(read, "xmid_12.50", "phase_shift") == read[1]
    assert latest(read, "xmid_12.50", "picking") is None
    # Each line in the log's version, with its kind, who logged it and what made it (S2, S4).
    assert (read[0].version, read[0].event, read[0].actor) == (LOG_VERSION, "stage", "agent")
    assert read[1].actor == "gate"
    made = read[0].made_by
    assert made is not None and set(made.code) == {"sigpipe", "paco"} and made.model is None


def test_a_line_says_the_call_that_made_it_and_a_verdict_is_the_gates(tmp_path: Path) -> None:
    conversation, turn = logs.CONVERSATION.set("c1"), logs.TURN.set(3)
    model, version = logs.MODEL.set("Qwen/Qwen3-14B-FP8"), logs.PROMPTS.set("prompts-ab12")
    try:
        append_attempt(tmp_path, _attempt("xmid_12.50", "phase_shift", 1, "asked"))
    finally:
        logs.CONVERSATION.reset(conversation)
        logs.TURN.reset(turn)
        logs.MODEL.reset(model)
        logs.PROMPTS.reset(version)
    passed = GateResult(gate="G2", unit="xmid_12.50", verdict="pass")

    record_result(tmp_path, "xmid_12.50", "phase_shift", 1, passed)

    (judged,) = read_attempts(tmp_path)
    assert (judged.event, judged.actor) == ("verdict", "gate")
    assert judged.made_by == MadeBy(
        actor="agent",
        code=judged.made_by.code if judged.made_by else {},
        model="Qwen/Qwen3-14B-FP8",
        prompts="prompts-ab12",
        conversation="c1",
        turn=3,
    )
    # A line written before the log had versions reads as one.
    (tmp_path / LOG_FILE).write_text(
        _attempt("xmid_13.00", "phase_shift", 1).model_dump_json(
            exclude={"version", "event", "actor", "made_by"}
        )
        + "\n",
        encoding="utf-8",
    )
    (old,) = read_attempts(tmp_path)
    assert (old.version, old.event, old.actor, old.made_by) == (1, "stage", None, None)


def test_retries_are_counted_from_what_triggered_each_attempt() -> None:
    attempts = [
        _attempt("xmid_12.50", "phase_shift", 1),
        _attempt("xmid_12.50", "phase_shift", 2, "G2:ridge_at_vmax"),
        _attempt("xmid_12.50", "picking", 1),
        _attempt("xmid_12.50", "picking", 2, "G3:air_wave"),
        _attempt("xmid_13.00", "phase_shift", 1),
        _attempt("xmid_13.00", "phase_shift", 2, "G3:mode_jump"),  # G3 sent it back to S2
    ]

    assert retries_at_gate(attempts, "xmid_12.50", "G2") == 1
    assert retries_at_gate(attempts, "xmid_12.50", "G3") == 1
    assert retries_at_gate(attempts, "xmid_13.00", "G3") == 1
    assert retries_in_run(attempts) == 3
    assert retries_by_unit(attempts) == {"xmid_12.50": 2, "xmid_13.00": 1}


def test_a_stage_started_afresh_forgets_its_attempts_not_their_cost(tmp_path: Path) -> None:
    for one in (
        _attempt("xmid_12.50", "phase_shift", 1),
        _attempt("xmid_12.50", "phase_shift", 2, "G2:ridge_at_vmax"),
        _attempt("xmid_12.50", "picking", 1),
        _attempt("xmid_13.00", "phase_shift", 1),
    ):
        append_attempt(tmp_path, one)
    write_report(build_report("run", tmp_path, Budgets(), 2), tmp_path)
    old = (tmp_path / REPORT_FILE).stat().st_mtime - 10
    os.utime(tmp_path / REPORT_FILE, (old, old))

    # The agent asked to do xmid_12.50's phase shift again, a wider range: its attempts at it
    # and at the stages after it forgotten, what they cost and the last one's parameters carried
    # by the new one.
    wider = _attempt("xmid_12.50", "phase_shift", 3, "backtrack").model_copy(
        update={"parameters": {"dispersion": {"vmax": 900}}}
    )
    again = afresh(tmp_path, wider)
    append_attempt(tmp_path, again)

    assert (again.attempt, again.forgotten, again.replaced) == (1, 1, {})
    attempts = read_attempts(tmp_path)
    assert [(a.unit, a.stage, a.attempt) for a in attempts] == [
        ("xmid_13.00", "phase_shift", 1),
        ("xmid_12.50", "phase_shift", 1),
    ]
    # The log only grows: the forgotten lines are there, behind the agent's reset.
    lines = [
        json.loads(line) for line in (tmp_path / LOG_FILE).read_text(encoding="utf-8").splitlines()
    ]
    assert [line.get("event") for line in lines] == ["stage"] * 4 + ["reset", "stage"]
    assert (lines[4]["actor"], lines[4]["stages"]) == (
        "agent",
        ["phase_shift", "picking", "inversion", "petro_inversion"],
    )
    # The G2 retry's cost kept, the backtrack's added: the run's budget never refunded.
    assert retries_in_run(attempts) == 2
    # The report, older than the log now: built again from it, the change read against the
    # attempt replaced.
    report = read_report(tmp_path)
    assert report.retries == 2
    assert [unit.unit for unit in report.units] == ["xmid_13.00", "xmid_12.50"]
    assert report.changed["backtrack"] == ("phase_shift", {"dispersion": {"vmax": 900}}, True)


def test_a_first_attempt_started_afresh_is_read_against_it(tmp_path: Path) -> None:
    # A window picked once, free, then picked again in a wider corridor: the new attempt
    # carries no cost, but the parameters it replaced, which its change is read against.
    first = _attempt("xmid_12.50", "picking", 1).model_copy(
        update={"parameters": {"threshold": 0.35, "corridor": 0.2}}
    )
    append_attempt(tmp_path, first)
    wider = _attempt("xmid_12.50", "picking", 2, "backtrack").model_copy(
        update={"parameters": {"threshold": 0.35, "corridor": 0.3}}
    )
    again = afresh(tmp_path, wider)
    append_attempt(tmp_path, again)

    assert (again.attempt, again.forgotten) == (1, 0)
    report = build_report("run", tmp_path, Budgets(), 1)
    assert report.changed["backtrack"] == ("picking", {"corridor": 0.3}, True)


# ---------------------------------------------------------------- budgets


def test_budgets_have_their_default_values() -> None:
    assert Budgets() == Budgets(per_gate_and_unit=2, per_xmid_of_the_run=2)
    assert run_budget(Budgets(), n_xmids=73) == 146


def test_a_unit_may_retry_until_either_budget_is_spent() -> None:
    budgets = Budgets(per_gate_and_unit=1, per_xmid_of_the_run=1)
    none_yet = [_attempt("xmid_12.50", "phase_shift", 1)]
    gate_spent = [*none_yet, _attempt("xmid_12.50", "phase_shift", 2, "G2:ridge_at_vmax")]
    # Two xmids allow two retries in the run; the other xmid took them both.
    run_spent = [
        *none_yet,
        _attempt("xmid_13.00", "picking", 2, "G3:air_wave"),
        _attempt("xmid_13.00", "picking", 3, "G3:air_wave"),
    ]

    assert can_retry(none_yet, budgets, 2, "xmid_12.50", "G2")
    assert not can_retry(gate_spent, budgets, 2, "xmid_12.50", "G2")
    assert can_retry(gate_spent, budgets, 2, "xmid_12.50", "G3")  # another gate
    assert not can_retry(run_spent, budgets, 2, "xmid_12.50", "G2")


def test_a_spent_budget_leaves_the_unit_flagged_saying_why() -> None:
    asked = GateResult(gate="G2", unit="xmid_12.50", verdict="retry", flags=(RIDGE_AT_VMAX,))

    flagged = refused(asked)

    # Still flagged: it goes on as every flagged unit, a note first saying why, refused once.
    assert flagged.verdict == "retry"
    assert [flag.name for flag in flagged.flags] == ["budget_spent", "ridge_at_vmax"]
    assert flagged.flags[0].action == Keep(note="budget spent")
    assert not flagged.flags[0].fixable
    assert "ridge_at_vmax" in flagged.flags[0].message
    assert was_refused(flagged) and not was_refused(asked)


def test_a_retry_that_changes_nothing_is_refused_and_said() -> None:
    # Asked with the parameters of the attempt before, it would give its result again: none
    # granted, the unit rejected with why.
    asked = GateResult(gate="G2", unit="xmid_12.50", verdict="retry", flags=(RIDGE_AT_VMAX,))
    changes = RIDGE_AT_VMAX.action.model_dump()["overrides"]
    budget = RetryBudget((), Budgets(), 2)

    assert next_try(asked, "phase_shift", budget, changes) is None
    assert unchanged(asked, "phase_shift", changes) and not unchanged(asked, "phase_shift", {})
    assert next_try(asked, "phase_shift", budget, {}) is not None
    said = {why: refused(asked, why).flags[0] for why in ("budget", "unchanged")}
    assert [flag.name for flag in said.values()] == ["budget_spent", "nothing_to_try"]
    assert all(not flag.fixable and "ridge_at_vmax" in flag.message for flag in said.values())


def test_a_curve_still_with_too_few_points_once_its_retries_are_spent_is_rejected(
    tmp_path: Path,
) -> None:
    few = GateResult(
        gate="G3",
        unit="xmid_1.00",
        verdict="retry",
        flags=(
            Flag(
                name="too_few_points",
                message="2 points in the curve: too few. Keep more of the ridge's points.",
                stage="picking",
                action=Override(stage="picking", overrides={"min_relative_coherence": 0.3}),
            ),
        ),
        kept=Kept(n_points=2),
    )
    for attempt, trigger in ((1, "initial"), (2, "G3:too_few_points"), (3, "G3:too_few_points")):
        append_attempt(tmp_path, _attempt("xmid_1.00", "picking", attempt, trigger, few))

    again = retries([few], tmp_path, QCConfig(), _manifest([1.0]))

    # No retry left: the inversion cannot take it, rejected, a note first saying why.
    assert again == {}
    ended = latest(read_attempts(tmp_path), "xmid_1.00", "picking")
    assert ended is not None
    g3 = ended.results["G3"]
    assert g3.verdict == "reject"
    assert [flag.name for flag in g3.flags] == ["budget_spent", "too_few_points"]
    assert g3.flags[1].action == Reject(reason="too few points to invert")


def test_g1s_retries_draw_on_the_records_budgets_alone() -> None:
    # The run's budget spent by the windows: a record may still have its trigger corrected.
    started = datetime(2026, 9, 25, 12, 0, tzinfo=UTC)
    spent = tuple(
        Attempt(
            unit="xmid_2.88",
            stage="phase_shift",
            attempt=attempt,
            parameters={},
            triggered_by="G2:ridge_at_vmax",
            started_at=started,
            status="succeeded",
        )
        for attempt in (2, 3, 4, 5)
    )
    budget = RetryBudget(spent, Budgets(), 2)

    assert budget.left == 0
    assert budget.grant("1.dat", "G1") and not budget.grant("xmid_8.88", "G2")


# ---------------------------------------------------------------- the configuration


def test_a_snapshot_with_retired_or_renamed_thresholds_still_reads(tmp_path: Path) -> None:
    # An older run's snapshot: its retired thresholds dropped, those renamed read under their new
    # name (one name, one meaning).
    given = tmp_path / "qc.json"
    given.write_text(
        '{"signal": {"min_correlation_snr_db": 3.0, "max_trigger_shift_s": 0.02},'
        ' "image": {"min_virtual_shot_snr_db": 3.0},'
        ' "curve": {"air_wave_mute_vmax": 320.0},'
        ' "model": {"max_vs_drop": 0.4},'
        ' "models": {"max_useful_depth_spread": 0.6}}',
        encoding="utf-8",
    )

    config = load_qc_config(given)

    assert config.signal.max_trigger_error_s == 0.02
    assert config.model.min_vs_ratio == 0.4
    assert config.models.max_depth_informed_spread == 0.6


def test_g1s_retries_are_the_records_not_the_windows() -> None:
    started = datetime(2026, 9, 25, 12, 0, tzinfo=UTC)

    def attempt(unit: str, stage: Stage, trigger: str) -> Attempt:
        return Attempt(
            unit=unit,
            stage=stage,
            attempt=2,
            parameters={},
            triggered_by=trigger,
            started_at=started,
            status="succeeded",
        )

    # Each record's trigger corrected: bounded by the record's own budget, not the run's.
    attempts = (
        attempt("1.dat", "preprocessing", "G1:shifted_trigger"),
        attempt("2.dat", "preprocessing", "G1:shifted_trigger"),
        attempt("xmid_2.88", "phase_shift", "G2:ridge_at_vmax"),
        attempt("2.dat", "preprocessing", "backtrack"),  # the agent's: on the run's budget
    )
    assert retries_in_run(attempts) == 2
    # Two windows: 4 retries. G1's counted, they would all be spent before any window's.
    assert can_retry(attempts, Budgets(), 2, "xmid_8.88", "G2")
    more = (*attempts, attempt("xmid_8.88", "phase_shift", "G2:ridge_at_vmax"))
    assert not can_retry((*more, more[-1]), Budgets(), 2, "xmid_14.88", "G2")


def test_going_back_is_refused_once_the_runs_budget_is_spent(tmp_path: Path) -> None:
    started = datetime(2026, 9, 25, 12, 0, tzinfo=UTC)
    for attempt in range(2, 6):  # four retries: the budget of a run of two windows
        append_attempt(
            tmp_path,
            Attempt(
                unit="xmid_1.00",
                stage="picking",
                attempt=attempt,
                parameters={},
                triggered_by="backtrack",
                started_at=started,
                status="succeeded",
            ),
        )

    with pytest.raises(redo.BudgetSpent, match=r"The retry budget of run 'r' is spent \(4 of 4\)"):
        check_budget("r", tmp_path, QCConfig(), 2)
    check_budget("r", tmp_path, QCConfig(), 3)  # 4 of 6: not spent


@pytest.mark.slow
def test_the_line_imaged_again_is_picked_again_but_the_windows_g2_rejects(
    demo_input_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The images are the line's: done again for every window with the line's settings changed,
    # each window's attempt saying the line's change; a window whose new image G2 rejects is
    # not picked, the others are, and the line keeps their curves for G4.
    monkeypatch.chdir(tmp_path)
    settings = Settings(input_dir=demo_input_dir, output_dir=tmp_path / "outputs", workers=2)
    run_id = run_processing("active_test_profile", "active", SMALL_WINDOWS, settings).run_id
    judge_run(run_id, settings, QCConfig())
    run_folder = find_run(run_id, settings)
    windows = [window.folder for window in load_manifest(run_id, settings).windows]
    judged = redo.judge_images

    def rejecting(*args: Any, **kwargs: Any) -> None:  # noqa: ANN401
        judged(*args, **kwargs)
        attempt = latest(read_attempts(run_folder), "xmid_17.25", "phase_shift")
        assert attempt is not None
        g2 = attempt.results["G2"].model_copy(update={"verdict": "reject"})
        record_result(run_folder, "xmid_17.25", "phase_shift", attempt.attempt, g2)

    monkeypatch.setattr(redo, "judge_images", rejecting)
    with pytest.raises(RunError, match="the line's, the same for every window"):
        redo.redo_stage(
            run_id, "phase_shift", ["xmid_17.25"], {"dispersion": {"vmax": 900}}, settings
        )
    redo.redo_stage(run_id, "phase_shift", windows, {"dispersion": {"vmax": 900}}, settings)

    attempts = read_attempts(run_folder)
    for unit in windows:
        attempt = latest(attempts, unit, "phase_shift")
        assert attempt is not None and attempt.triggered_by == LINE_CHANGE
        assert attempt.parameters == {"dispersion": {"vmax": 900}}
    assert load_manifest(run_id, settings).preset.model_dump()["dispersion"]["vmax"] == 900
    picked = {a.unit for a in attempts if a.stage == "picking" and a.triggered_by != "initial"}
    assert picked == set(windows) - {"xmid_17.25"}
    line = latest(attempts, LINE, "picking")
    assert line is not None and line.results["G4"].verdict == "pass"


def test_the_configuration_defaults_hold_the_thresholds_and_the_budgets() -> None:
    config = QCConfig()

    assert config.budgets == Budgets()
    assert config.curve == CurveThresholds()
    # The run's picking starts there: as far as the ridge holds.
    assert config.picking == PickingParameters()
    assert load_qc_config(None) == config


def test_the_configuration_is_loaded_from_a_file_and_recorded_with_the_run(tmp_path: Path) -> None:
    given = tmp_path / "qc.json"
    given.write_text(
        '{"budgets": {"per_gate_and_unit": 3}, "curve": {"metrics": {"min_sharpness": 0.9}}}',
        encoding="utf-8",
    )
    run_folder = tmp_path / "run"
    run_folder.mkdir()

    config = load_qc_config(given)
    snapshot_qc_config(config, run_folder)

    assert config.budgets.per_gate_and_unit == 3
    assert config.budgets.per_xmid_of_the_run == 2
    assert config.curve.metrics.min_sharpness == 0.9
    assert read_qc_config(run_folder) == config
    # A typo in a threshold's name is refused, like the tools' arguments.
    given.write_text('{"curve": {"metrics": {"min_sharpnes": 1}}}', encoding="utf-8")
    with pytest.raises(ValidationError, match="min_sharpnes"):
        load_qc_config(given)
    # A run's record still reads once PACo has dropped one of its settings.
    recorded = json.loads((run_folder / CONFIG_FILE).read_text(encoding="utf-8"))
    recorded["curve"]["dropped_setting"] = 0.5
    (run_folder / CONFIG_FILE).write_text(json.dumps(recorded), encoding="utf-8")
    assert read_qc_config(run_folder) == config


# ---------------------------------------------------------------- attempts kept inside one run


def test_going_back_to_a_stage_archives_it_and_everything_after(tmp_path: Path) -> None:
    window = tmp_path / "xmid_12.50"
    window.mkdir()
    files = {
        "window.json": "phase_shift keeps it",
        "Stream_0000.png": "S2",
        "DispersionImage_0000.hdf5": "S2",
        "DispersionImage_0000.png": "S2, redrawn by S3",
        "DispersionCurves_0000.csv": "S3",
        "quality.json": "S3",
        "SeismicInversion_Model_0000_median.csv": "S4",
        "PetroInversion_Model_0000.csv": "the petrophysical inversion, from the picks too",
    }
    for name, content in files.items():
        (window / name).write_text(content, encoding="utf-8")

    archive = invalidate(window, "picking", attempt=1)

    assert archive == window / ATTEMPTS_FOLDER / "1_picking"
    assert {path.name for path in archive.iterdir()} == {
        "DispersionCurves_0000.csv",
        "quality.json",
        "SeismicInversion_Model_0000_median.csv",
        "PetroInversion_Model_0000.csv",
    }
    # The image stays for the picking to run again; window.json is the window itself.
    assert {path.name for path in window.iterdir() if path.is_file()} == {
        "window.json",
        "Stream_0000.png",
        "DispersionImage_0000.hdf5",
        "DispersionImage_0000.png",
    }
    assert (archive / "quality.json").read_text(encoding="utf-8") == "S3"
    assert archived_attempts(window) == (archive,)
    assert downstream("phase_shift") == ("phase_shift", "picking", "inversion", "petro_inversion")
    assert STAGE_FILES["preprocessing"] == ()


# ---------------------------------------------------------------- the report


def _result(
    gate: str, unit: str, verdict: str, *flags: Flag, kept: Kept | None = None
) -> GateResult:
    return GateResult(
        gate=gate,
        unit=unit,
        verdict=verdict,  # pyright: ignore[reportArgumentType]
        flags=flags,
        kept=kept or Kept(),
    )


def test_the_report_gives_each_unit_its_verdicts_attempts_parameters_and_curve(
    tmp_path: Path,
) -> None:
    curve = Kept(band_hz=(8.0, 45.0), wavelength_m=(2.0, 20.0), n_points=12)
    for attempt in [
        _attempt("1.dat", "preprocessing", 1, result=_result("G1", "1.dat", "pass")),
        _attempt(
            "xmid_12.50",
            "phase_shift",
            1,
            result=_result("G2", "xmid_12.50", "retry", RIDGE_AT_VMAX),
        ),
        Attempt(
            unit="xmid_12.50",
            stage="phase_shift",
            attempt=2,
            parameters={"dispersion": {"vmax": 1_500}},
            triggered_by="G2:ridge_at_vmax",
            started_at=WHEN,
            finished_at=WHEN,
            status="succeeded",
            results={"G2": _result("G2", "xmid_12.50", "pass")},
        ),
        _attempt(
            "xmid_12.50", "picking", 1, result=_result("G3", "xmid_12.50", "pass", kept=curve)
        ),
        _attempt(
            "xmid_13.00", "phase_shift", 1, result=_result("G2", "xmid_13.00", "reject", DEAD_TRACE)
        ),
    ]:
        append_attempt(tmp_path, attempt)

    report = build_report("20260924-120000-abcd", tmp_path, Budgets(), n_xmids=2)
    write_report(report, tmp_path)

    assert read_report(tmp_path) == report
    assert report.retries == 1
    assert report.counts == {"G1": {"pass": 1}, "G2": {"pass": 1, "reject": 1}, "G3": {"pass": 1}}
    record, first, second = report.units
    assert (record.unit, record.xmid, record.verdicts) == ("1.dat", None, {"G1": "pass"})
    assert first.xmid == 12.5
    assert first.verdicts == {"G2": "pass", "G3": "pass"}
    assert first.attempts == 3
    assert first.parameters == {"phase_shift": {"dispersion": {"vmax": 1_500}}, "picking": {}}
    assert first.curve == curve
    assert first.rejected_for == ()
    assert second.rejected_for == ("Trace 7 is dead.",)
    assert report.rejected == (second,)


def test_the_summary_groups_the_flags_by_stretches_of_xmids(tmp_path: Path) -> None:
    for xmid in (12.0, 12.5, 13.0, 14.0):
        unit = f"xmid_{xmid:.2f}"
        append_attempt(
            tmp_path,
            _attempt(unit, "phase_shift", 1, result=_result("G2", unit, "retry", RIDGE_AT_VMAX)),
        )
    append_attempt(
        tmp_path,
        _attempt("2.dat", "preprocessing", 1, result=_result("G1", "2.dat", "reject", DEAD_TRACE)),
    )

    text = summarize_report(build_report("20260924-120000-abcd", tmp_path, Budgets(), n_xmids=4))

    assert text.splitlines() == [
        "G2: 4 retry",
        "G1: 1 reject",
        "Retries: 0 of 8.",
        "G2 ridge_at_vmax, xmid 12.00-13.00 (3), 14.00 (1): The energy maximum sits at vmax: the "
        'velocity range is too narrow. -> phase_shift {"dispersion":{"vmax":1500}}',
        "G1 dead_trace, 2.dat: Trace 7 is dead. -> exclude record 2.dat",
    ]


def test_the_summary_gives_the_checks_notes_and_the_failures(tmp_path: Path) -> None:
    started = datetime(2026, 9, 24, 12, 0, tzinfo=UTC)
    for unit, xmid_error in (
        ("xmid_1.00", None),
        ("xmid_1.25", "ValueError: shapes"),
        ("xmid_1.50", "ValueError: shapes"),
    ):
        append_attempt(
            tmp_path,
            Attempt(
                unit=unit,
                stage="inversion",
                attempt=1,
                parameters={},
                triggered_by="initial",
                started_at=started,
                status="failed" if xmid_error else "succeeded",
                error=xmid_error,
                notes=(
                    "vs_min above the curve's slowest velocity (150 m/s) in layer 1: set to 120 m/s.",
                ),
            ),
        )
    append_attempt(
        tmp_path,
        Attempt(
            unit="line",
            stage="phase_shift",
            attempt=1,
            parameters={"masw": {"length": 24}},
            triggered_by="initial",
            started_at=started,
            status="succeeded",
            notes=("masw length 24 for the whole line.",),
        ),
    )

    report = build_report("20260924-120000-abcd", tmp_path, Budgets(), 3)
    lines = summarize_report(report).splitlines()

    assert "Changes at inversion, xmid 1.00-1.50 (3): vs_min above the curve's slowest " in (
        "\n".join(lines)
    )
    assert "Changes at phase_shift, line: masw length 24 for the whole line." in lines
    assert "Failed inversion, xmid 1.25-1.50 (2): ValueError: shapes" in lines
    assert {unit.unit: unit.failed for unit in report.units}["xmid_1.25"] == {
        "inversion": "ValueError: shapes"
    }


def test_a_summary_without_retries_leaves_out_the_budget_and_the_agents_steps_back(
    tmp_path: Path,
) -> None:
    started = datetime(2026, 9, 24, 12, 0, tzinfo=UTC)
    for unit, attempt, trigger in (
        ("xmid_1.00", 1, "initial"),
        ("xmid_1.00", 2, "G3:too_few_points"),
        ("xmid_1.25", 1, "initial"),
        ("xmid_1.25", 2, "backtrack"),
    ):
        append_attempt(
            tmp_path,
            Attempt(
                unit=unit,
                stage="picking",
                attempt=attempt,
                parameters={"fmax": 40.0 + attempt},
                triggered_by=trigger,
                started_at=started,
                status="succeeded",
            ),
        )
    report = build_report("20260924-120000-abcd", tmp_path, Budgets(), 2)

    full = summarize_report(report)
    gates = summarize_report(report, retries=False)

    assert "Retries: " in full and "Retried backtrack" in full
    assert "Retries: " not in gates and "Retried backtrack" not in gates
    # What the gates retried, the autonomous agent reads too.
    assert "Retried G3:too_few_points, xmid 1.00 (1)" in gates


def test_notes_alike_but_for_their_numbers_give_the_range_of_each() -> None:
    def note(fastest: int, asked: int) -> str:
        return (
            f"free.vs_max 180 m/s below 1.09 times the curve's fastest velocity ({fastest} m/s): "
            f"kept as given (the check sets {asked} m/s)."
        )

    # Each window's own value within the range said: none hidden behind one example.
    assert merged([note(286, 429), note(244, 365), note(286, 429)]) == (
        "free.vs_max 180 m/s below 1.09 times the curve's fastest velocity (244 to 286 m/s): "
        "kept as given (the check sets 365 to 429 m/s), by window."
    )
    assert merged([note(286, 429)] * 2) == note(286, 429)


def test_the_checks_notes_outlive_a_retry_that_notes_nothing(tmp_path: Path) -> None:
    # The checks changed the user's value at the first inversion; G5's retry derives from values
    # already checked and notes nothing: the note stays the unit's.
    note = "vs_max 180 m/s below 1.09 times the curve's fastest velocity: set to 450 m/s."
    for attempt, notes, trigger in ((1, (note,), "initial"), (2, (), "G5:not_converged")):
        append_attempt(
            tmp_path,
            Attempt(
                unit="xmid_1.00",
                stage="inversion",
                attempt=attempt,
                parameters={"n_iterations": 1_000 * attempt},
                triggered_by=trigger,
                started_at=WHEN,
                status="succeeded",
                notes=notes,
            ),
        )

    report = build_report("20260926-050000-abcd", tmp_path, Budgets(), 1)

    (unit,) = report.units
    assert unit.notes == {"inversion": (note,)}
    assert any("180" in said for said in changed_settings(report, ("inversion",)))


def test_a_windows_first_attempt_at_a_stage_changes_nothing_whatever_asked_it(
    tmp_path: Path,
) -> None:
    # A window never picked, picked on the user's request (at a position, or every window of a
    # fresh run): its first attempt starts from the run's values and changes none of them. A
    # second one, with a new value, says that value alone.
    first = PickingParameters().model_dump()
    for attempt, parameters in ((1, first), (2, {**first, "threshold": 0.5})):
        append_attempt(
            tmp_path,
            Attempt(
                unit="xmid_1.00",
                stage="picking",
                attempt=attempt,
                parameters=parameters,
                triggered_by=ASKED,
                started_at=WHEN,
                status="succeeded",
            ),
        )

    report = build_report("20260930-120000-abcd", tmp_path, Budgets(), 1)

    assert changed_settings(report) == (
        f"threshold {first['threshold']:g} -> 0.5 at xmid 1.00 (1), by asked",
    )


def test_the_picking_values_the_user_gave_are_said_with_those_used() -> None:
    said = picking_used(PickingParameters(), {"threshold": 0.5, "corridor": 0.3}, labelled=False)

    assert said[0].startswith("picking: M0 tracked along its ridge")
    assert said[1] == (
        "picking threshold 0.5, corridor 0.3: given (in your request, or chosen by the agent)"
    )
    assert picking_used(PickingParameters(), labelled=False) == said[:1]
    # The line's modes labelled together, as pick picks them now.
    assert picking_used(PickingParameters())[0].startswith(
        "picking: the line's modes labelled together"
    )
    # The band, by its limits: both, the lowest alone, the highest alone.
    for band, words in (
        ({"fmin": 12.0, "fmax": 40.0}, ", 12 to 40 Hz)"),
        ({"fmin": 12.0}, ", from 12 Hz)"),
        ({"fmax": 40.0}, ", up to 40 Hz)"),
    ):
        for labelled in (True, False):
            assert words in picking_used(PickingParameters.model_validate(band), None, labelled)[0]


def test_the_settings_the_gates_changed_are_said_from_and_to(tmp_path: Path) -> None:
    started = datetime(2026, 9, 24, 12, 0, tzinfo=UTC)

    def log(
        unit: str,
        attempt: int,
        trigger: str,
        parameters: dict[str, object],
        notes: tuple[str, ...] = (),
    ) -> None:
        append_attempt(
            tmp_path,
            Attempt(
                unit=unit,
                stage="phase_shift",
                attempt=attempt,
                parameters=parameters,
                triggered_by=trigger,
                started_at=started,
                status="succeeded",
                notes=notes,
            ),
        )

    for unit in ("xmid_1.00", "xmid_2.00"):
        log(unit, 1, "initial", {"dispersion": {"vmax": 250.0}})
        log(unit, 2, "G2:ridge_at_vmax", {"dispersion": {"vmax": 375.0}})
    log("xmid_3.00", 1, "initial", {"dispersion": {"vmax": 250.0}})
    log("line", 1, "initial", {"masw": {"length": 32}}, ("masw length 32 for the whole line.",))

    changed = changed_settings(build_report("20260924-120000-abcd", tmp_path, Budgets(), 3))

    assert changed == (
        "dispersion vmax 250 -> 375 at xmid 1.00-2.00 (2), by G2:ridge_at_vmax",
        "line: masw length 32 for the whole line.",
    )


@pytest.mark.parametrize(
    ("xmids", "text"),
    [
        ([], "no xmid"),
        ([12.5], "xmid 12.50 (1)"),
        ([12.0, 12.5, 13.0, 14.0], "xmid 12.00-13.00 (3), 14.00 (1)"),
        ([2.88, 8.88, 14.88, 20.88], "xmid 2.88-20.88 (4)"),
    ],
)
def test_stretches(xmids: list[float], text: str) -> None:
    assert stretches(xmids) == text


def test_stretches_follow_the_lines_spacing() -> None:
    # xmids 0.25 m apart, named to 2 decimals: 0.24 and 0.26 m apart in turn.
    assert stretches([1.88, 2.12, 2.38, 2.62, 3.88], 0.24) == "xmid 1.88-2.62 (4), 3.88 (1)"
    # Two windows far apart on a dense line are not a stretch.
    assert stretches([1.88, 11.88], 0.24) == "xmid 1.88 (1), 11.88 (1)"


def test_describe_each_action() -> None:
    assert (
        describe(Override(stage="picking", overrides={"corridor": 0.2}))
        == 'picking {"corridor":0.2}'
    )
    assert (
        describe(ExcludeTraces(record="1.dat", traces=(3, 7))) == "exclude traces [3, 7] of 1.dat"
    )
    assert describe(ExcludeRecord(record="2.dat")) == "exclude record 2.dat"
    assert describe(Reject(reason="budget spent")) == "reject: budget spent"
    assert describe(Keep(note="an inverse trend is geology")) == "keep: an inverse trend is geology"
    assert (xmid_of("xmid_12.50"), xmid_of("1.dat"), xmid_of("xmid_x")) == (12.5, None, None)


# ---------------------------------------------------------------- a stage done again, on a real run


@pytest.fixture(scope="module")
def processed(
    demo_input_dir: Path, tmp_path_factory: pytest.TempPathFactory
) -> tuple[Settings, str]:
    """active_test_profile processed once, in four 24-receiver windows."""
    root = tmp_path_factory.mktemp("rerun")
    settings = Settings(input_dir=demo_input_dir, output_dir=root / "outputs", workers=2)
    with pytest.MonkeyPatch.context() as patch:
        patch.chdir(root)
        summary = run_processing("active_test_profile", "active", SMALL_WINDOWS, settings)
    return settings, summary.run_id


@pytest.mark.slow
def test_the_phase_shift_done_again_keeps_the_old_results_and_logs_the_attempt(
    processed: tuple[Settings, str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    settings, run_id = processed
    run_folder = find_run(run_id, settings)
    before = (run_folder / "xmid_17.25" / "DispersionImage_0000.hdf5").read_bytes()

    outcomes = rerun_phase_shift(
        run_id,
        ["xmid_17.25", "xmid_53.25"],
        {"dispersion": {"vmax": 500}},
        settings,
        "G2:ridge_at_vmax",
    )

    assert [(outcome.folder, outcome.status) for outcome in outcomes] == [
        ("xmid_17.25", "succeeded"),
        ("xmid_53.25", "succeeded"),
    ]
    # The first attempt's image is kept; the new one has the new velocity range.
    archive = run_folder / "xmid_17.25" / ATTEMPTS_FOLDER / "1_phase_shift"
    assert (archive / "DispersionImage_0000.hdf5").read_bytes() == before
    assert load_image(run_folder / "xmid_17.25").vs.max() == pytest.approx(500.0)
    assert load_image(run_folder / "xmid_89.25").vs.max() == pytest.approx(1_000.0)  # untouched
    # The log holds the run's first attempts, then the two new ones.
    attempts = read_attempts(run_folder)
    assert [(a.unit, a.stage, a.attempt, a.triggered_by) for a in attempts] == [
        ("101.dat", "preprocessing", 1, "initial"),
        ("117.dat", "preprocessing", 1, "initial"),
        ("133.dat", "preprocessing", 1, "initial"),
        ("149.dat", "preprocessing", 1, "initial"),
        ("165.dat", "preprocessing", 1, "initial"),
        ("181.dat", "preprocessing", 1, "initial"),
        ("197.dat", "preprocessing", 1, "initial"),
        ("xmid_17.25", "phase_shift", 1, "initial"),
        ("xmid_53.25", "phase_shift", 1, "initial"),
        ("xmid_89.25", "phase_shift", 1, "initial"),
        ("xmid_125.25", "phase_shift", 1, "initial"),
        ("xmid_17.25", "phase_shift", 2, "G2:ridge_at_vmax"),
        ("xmid_53.25", "phase_shift", 2, "G2:ridge_at_vmax"),
    ]
    assert attempts[-1].parameters == {"dispersion": {"vmax": 500}}
    assert attempts[-1].status == "succeeded"
    # Asked of the agent (a backtrack): the window's image afresh, nothing older of it left, but
    # what its retry cost the run's budget.
    spent = retries_in_run(read_attempts(run_folder))
    rerun_phase_shift(run_id, ["xmid_17.25"], {"dispersion": {"vmax": 600}}, settings)
    attempts = read_attempts(run_folder)
    own = [(a.attempt, a.triggered_by, a.forgotten) for a in attempts if a.unit == "xmid_17.25"]
    assert own == [(1, "backtrack", 1)]
    assert archived_attempts(run_folder / "xmid_17.25") == ()
    assert load_image(run_folder / "xmid_17.25").vs.max() == pytest.approx(600.0)
    assert retries_in_run(attempts) == spent + 1


@pytest.mark.slow
def test_windows_cannot_move_and_must_exist(processed: tuple[Settings, str]) -> None:
    settings, run_id = processed

    with pytest.raises(RunError, match="masw cannot change"):
        rerun_phase_shift(run_id, ["xmid_17.25"], {"masw": {"length": 12}}, settings)
    with pytest.raises(
        RunError, match=r"no window xmid_18\.00\. Its windows: xmid_17\.25, xmid_53\.25"
    ):
        rerun_phase_shift(run_id, ["xmid_18.00"], {}, settings)


def test_apply_overrides_merges_a_stage_and_replaces_a_method() -> None:
    preset = make_preset("active", {"filtering": {"method": "iir", "fmin": 5, "fmax": 50}})

    merged = apply_overrides(preset, {"filtering": {"fmax": 60}, "dispersion": {"vmax": 500}})
    replaced = apply_overrides(preset, {"filtering": {"method": "none"}})

    assert merged.model_dump()["filtering"] == {
        "method": "iir",
        "fmin": 5.0,
        "fmax": 60.0,
        "order": 4,
    }
    assert merged.model_dump()["dispersion"]["vmax"] == 500.0
    assert replaced.model_dump()["filtering"] == {"method": "none"}
    with pytest.raises(PresetError, match=r"dispersion\.vmaxx: unknown parameter"):
        apply_overrides(preset, {"dispersion": {"vmaxx": 500}})


def test_deep_merge_merges_a_stage_and_replaces_a_method() -> None:
    # A line's FK selection switched off, its threshold and band then left behind: the preset
    # refuses parameters a method does not take.
    line = {"masw": {"length": 5}, "selection": {"method": "fk", "threshold": 0.3, "vmin": None}}

    assert deep_merge(line, {"selection": {"threshold": 0.5}})["selection"] == {
        "method": "fk",
        "threshold": 0.5,
        "vmin": None,
    }
    assert deep_merge(line, {"selection": {"method": "fk", "vmax": 1_500}})["selection"] == {
        "method": "fk",
        "threshold": 0.3,
        "vmin": None,
        "vmax": 1_500,
    }
    assert deep_merge(line, {"selection": {"method": "none"}}) == {
        "masw": {"length": 5},
        "selection": {"method": "none"},
    }


# ---------------------------------------------------------------- the gates on a whole run


@pytest.mark.slow
def test_judge_run_puts_the_four_gates_in_the_log_and_the_report(
    demo_input_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A run of its own: the shared one has windows done again with other velocity ranges.
    monkeypatch.chdir(tmp_path)
    settings = Settings(input_dir=demo_input_dir, output_dir=tmp_path / "outputs", workers=2)
    run_id = run_processing("active_test_profile", "active", SMALL_WINDOWS, settings).run_id
    run_folder = find_run(run_id, settings)

    report = judge_run(run_id, settings, QCConfig())

    assert (run_folder / CONFIG_FILE).exists()
    assert read_report(run_folder) == report
    # G1 on the seven records: their files say the shot comes 20 ms in; the first breaks put it
    # 16 and 27 ms earlier on 133.dat and 165.dat, past G1's 10 ms, but no record is muted:
    # nothing to correct (the trigger is part of the muting).
    for name in ("101.dat", "117.dat", "133.dat", "149.dat", "165.dat", "181.dat", "197.dat"):
        unit = next(unit for unit in report.units if unit.unit == name)
        assert "shifted_trigger" not in {flag.name for flag in unit.flags.get("G1", ())}
    # G2 and G3 on the four windows: G3 passes one of the four 24-receiver windows, 17.25. The
    # others follow their ridge under a brighter one (on_data, a band of the pick to pick again
    # named) or into its faint end (prominence: a mute of the line's records), 53.25 keeping 3
    # points from 5 to 7 m; 125.25's kept flag said (an inverse trend).
    windows = [unit for unit in report.units if unit.xmid is not None]
    assert {unit.unit: unit.verdicts["G3"] for unit in windows} == {
        "xmid_17.25": "pass",
        "xmid_53.25": "retry",
        "xmid_89.25": "retry",
        "xmid_125.25": "retry",
    }
    assert {unit.unit: [flag.name for flag in unit.flags["G3"]] for unit in windows} == {
        "xmid_17.25": [],
        "xmid_53.25": ["on_data", "too_few_points"],
        "xmid_89.25": ["on_data"],
        "xmid_125.25": ["prominence", "on_data", "inverse_dispersion"],
    }
    # The band reaches the image's 100 Hz: kept, not widened. The records each window stacks are
    # usable together from 16.3 to 85.7 Hz (197.dat's band): its coherent band covers them. With
    # receivers 1.5 m apart, each ridge's alias lies under one spacing, where no ridge competes;
    # xmid 53.25 holds a second ridge of its own, kept.
    assert all(unit.verdicts["G2"] == "pass" for unit in windows)
    assert {unit.unit: sorted(flag.name for flag in unit.flags["G2"]) for unit in windows} == {
        "xmid_17.25": ["band_at_fmax"],
        "xmid_53.25": ["band_at_fmax", "competing_ridges"],
        "xmid_89.25": ["band_at_fmax"],
        "xmid_125.25": ["band_at_fmax"],
    }
    assert all(unit.curve is not None and unit.curve.n_points for unit in windows)
    # S3 saved each curve in PAC's layout.
    assert all((run_folder / unit.unit / CURVES_FILE).exists() for unit in windows)
    # G4 over the line, on the four curves G3 did not reject: xmid 17.25's is off its neighbours
    # on its only side, which agree with each other, to be picked again along their median curve.
    assert {unit.unit: unit.verdicts.get("G4") for unit in windows} == {
        "xmid_17.25": "retry",
        "xmid_53.25": "pass",
        "xmid_89.25": "pass",
        "xmid_125.25": "pass",
    }
    line = next(unit for unit in report.units if unit.unit == "line")
    assert line.verdicts == {"G4": "pass"}
    assert [flag.name for flag in line.flags["G4"]] == []
    # The picking is an attempt of its own, judged by G3.
    attempts = read_attempts(run_folder)
    assert latest(attempts, "xmid_17.25", "picking") is not None
    picked = latest(attempts, "xmid_17.25", "picking")
    assert picked is not None and "G3" in picked.results
    # The configuration's picking: as far as the ridge holds, no wavelength limit.
    assert (picked.parameters["max_gap_hz"], picked.parameters["max_wavelength"]) == (2.0, None)
    text = summarize_report(report)
    assert "G2 band_at_fmax, xmid 17.25-125.25 (4)" in text
    assert "shifted_trigger" not in text
    assert "G4 gaps" not in text

    # The picking again for a window, with an override (asked of the agent): the window's
    # picking afresh, its only attempt now, the first curve not kept; G3 on the new one.
    looser = {"min_relative_coherence": 0.3}
    (result,) = rerun_picking(run_id, ["xmid_125.25"], looser, settings)
    assert result.gate == "G3" and result.unit == "xmid_125.25"
    picks = attempts_of(read_attempts(run_folder), "xmid_125.25", "picking")
    assert [(one.attempt, one.triggered_by) for one in picks] == [(1, "backtrack")]
    (second,) = picks
    assert second.parameters["min_relative_coherence"] == 0.3
    assert second.parameters["max_gap_hz"] == 2.0
    assert second.results["G3"] == result
    assert archived_attempts(run_folder / "xmid_125.25") == ()
    with pytest.raises(RunError, match=r"no processed window xmid_1\.00"):
        rerun_picking(run_id, ["xmid_1.00"], {}, settings)
    with pytest.raises(RunError, match="Unknown picking parameter"):
        rerun_picking(run_id, ["xmid_17.25"], {"coridor": 0.1}, settings)


def test_the_window_length_is_said_with_how_its_images_read() -> None:
    manifest = _manifest([2.5, 3.5])
    chosen = (
        "masw length 5 for the whole line, the images read clean at the most positions: images "
        "read clean, each beside the other lengths' there, at the 2 positions every length holds, "
        "2/2 at 5, 0/2 at 9."
    )
    given = "masw length 5 for the whole line, as given: its images read clean at 2/2 at 5."

    def windows(overrides: dict[str, object] | None, note: str) -> str:
        return next(
            one for one in processing_used(manifest, overrides, [note]) if one.startswith("MASW")
        )

    assert windows(None, chosen).endswith(
        ": the ladder's choice, the images read clean at the most positions; images read clean: "
        "2/2 at 5 receivers, 0/2 at 9 receivers"
    )
    assert windows({"masw": {"length": 5}}, given).endswith(
        ": given (in your request, or chosen by the agent); its images read clean: 2/2 at 5 "
        "receivers"
    )

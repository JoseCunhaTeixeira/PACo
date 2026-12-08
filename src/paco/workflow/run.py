"""A line's run end to end, as the workflow makes it (the skeleton: step 1's windows, PAC's
defaults elsewhere): its records preprocessed, the line's window length, each window's shot range,
the images and each window's mode 0, in a run folder PAC's pages open (sigpipe's run.json, records/,
xmid_<x>/ and their picks, the line saved with its figures), the workflow's choices and failures
in workflow.json."""

import shutil
import threading
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path

from sigpipe.algorithms.presets import apply_overrides, make_preset, resolve_preset
from sigpipe.algorithms.tasks import check
from sigpipe.base.workspace import Workspace
from sigpipe.dataio.profile import load_profile
from sigpipe.dataio.run import RecordOutcome, WindowOutcome
from sigpipe.dataio.run.writing import run_lock
from sigpipe.objects.limits import SignalLimits
from sigpipe.objects.profile import ProcessingMode, Profile
from sigpipe.objects.window import Exclusions
from sigpipe.runs.line import save_line, save_line_figures
from sigpipe.runs.measuring import record_reports
from sigpipe.runs.processing import (
    new_run_folder,
    preprocess_records,
    process_windows,
    write_manifest,
)

from paco.workflow.picking import pick_mode_0
from paco.workflow.record import Choice, Failure, WorkflowRun, write_record
from paco.workflow.windows import (
    WAVE_TYPE,
    Preset,
    at_length,
    line_length,
    own_ranges,
    slicing_choices,
)

# Whose versions run.json records beside sigpipe's.
PACKAGES = ("paco",)
# Who writes the run, as its lock names the workflow to the writers it refuses.
OWNER = "PACo's workflow"
# The settings the workflow chooses, by stage: a user's value for one is refused until the chat's
# constraints meet the workflow's choices (the switch).
CHOSEN = {
    "windowing": ("length", "min_distance", "max_distance"),
    "slicing": ("segment_duration", "segment_step"),
}


def run_line(
    profile: str,
    mode: ProcessingMode,
    overrides: Mapping[str, object] | None,
    workspace: Workspace,
    stop: threading.Event | None = None,
) -> WorkflowRun:
    """`profile` run end to end in `mode`, PAC's preset for it with the user's `overrides` (none
    of the settings the workflow chooses, CHOSEN: ValueError), in a new run folder of the
    workspace's; its record, written there as workflow.json.

    A record or a window that fails does not stop the run: a failed record is left out of the
    windows (the run's exclusions), every failure in the record. A line no window length fits,
    or whose windows hold no shot, raises RunError; a run stopped (`stop` set) raises Stopped.
    A run that does not finish leaves nothing. The run is held for the workflow until it is made
    (OWNER: another writer is refused meanwhile)."""
    _refuse_chosen(overrides)
    loaded = load_profile(profile, workspace)
    preset = resolve_preset(make_preset(str(mode), overrides), loaded)
    check(stop)
    run_id, run_folder = new_run_folder(workspace.output_dir / profile)
    try:
        with run_lock(run_folder, OWNER):
            run = _run(
                loaded,
                workspace.input_dir,
                mode,
                preset,
                run_id,
                run_folder,
                workspace.workers,
                stop,
            )
            write_record(run, run_folder)
    except BaseException:
        shutil.rmtree(run_folder, ignore_errors=True)
        raise
    return run


def _run(
    profile: Profile,
    input_dir: Path,
    mode: ProcessingMode,
    preset: Preset,
    run_id: str,
    run_folder: Path,
    workers: int,
    stop: threading.Event | None,
) -> WorkflowRun:
    """The run's steps, in PAC's order, into `run_folder`, on `profile`'s files in its folder
    under `input_dir`: its record."""
    started_at = datetime.now(UTC)
    records = preprocess_records(preset, profile, input_dir, run_folder, workers, stop=stop)
    failed = tuple(sorted(record.name for record in records if record.status == "failed"))
    exclusions = Exclusions(records=failed) if failed else None
    # The records as sigpipe measured them: each trace's SNR, and the line's reach.
    reports = record_reports(run_folder, records)
    snrs = {
        name: (report.trace_distances, report.trace_snrs_db)
        for name, report in reports.items()
        if report.trace_distances is not None and report.trace_snrs_db is not None
    }
    line: list[Choice] = []
    reach = next(iter(reports.values())).reach if reports else None
    if reach is not None:
        preset = resolve_preset(
            apply_overrides(preset, {"windowing": {"max_distance": reach}}), profile
        )
        why = (
            "the line's reach: past it from the shots, the traces' median SNR falls under "
            f"{SignalLimits().reach_snr_db:g} dB"
        )
        line.append(Choice(setting="windowing.max_distance", value=f"{reach:g}", why=why))
    chosen, readings = line_length(
        profile, input_dir, preset, records, run_folder, workers, exclusions=exclusions, stop=stop
    )
    preset = at_length(preset, profile, chosen.length)
    line += [chosen.choice, *slicing_choices(preset)]
    windows, ranges = own_ranges(
        chosen.windows, profile, mode, readings, snrs, preset.windowing.max_distance, exclusions
    )
    outcomes = process_windows(
        preset,
        profile,
        input_dir,
        windows,
        records,
        run_folder,
        workers,
        wave_type=WAVE_TYPE,
        exclusions=exclusions,
        stop=stop,
    )
    write_manifest(
        run_id, run_folder, profile, input_dir, preset, started_at, records, outcomes,
        exclusions=exclusions, packages=PACKAGES,
    )  # fmt: skip
    picks = pick_mode_0(run_folder, windows)
    save_line_figures(run_folder, save_line(run_folder))
    return WorkflowRun(
        profile=profile.name,
        mode=mode,
        run_id=run_id,
        line=tuple(line),
        windows={folder: (*ranges.get(folder, ()), *made) for folder, made in picks.items()},
        failures=_failures(records, outcomes),
    )


def _refuse_chosen(overrides: Mapping[str, object] | None) -> None:
    """ValueError where `overrides` give a setting the workflow chooses (CHOSEN)."""
    for stage, names in CHOSEN.items():
        given = (overrides or {}).get(stage)
        if isinstance(given, Mapping):
            for name in names:
                if name in given:
                    raise ValueError(
                        f"{stage}.{name} is the workflow's choice: leave it out of the overrides."
                    )


def _failures(
    records: Sequence[RecordOutcome], windows: Sequence[WindowOutcome]
) -> tuple[Failure, ...]:
    """The run's failed records (by file name) and windows (by folder), with their errors."""
    return (
        *(Failure(where=r.name, error=r.error or "") for r in records if r.status == "failed"),
        *(Failure(where=w.folder, error=w.error or "") for w in windows if w.status == "failed"),
    )

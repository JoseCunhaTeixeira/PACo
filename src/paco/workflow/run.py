"""A line's run end to end, as the workflow makes it (step 1's windows, step 2's shots, step 4's
passive segments and selection, step 5's grid and bands, step 6's mode 0, step 7's inversion,
PAC's defaults elsewhere): each shot's trigger and mute, its records preprocessed, the line's
velocity grid and window length, each window's shot range, selection and band, the images, each
window's mode 0 and its inversion, in a run folder PAC's pages open (sigpipe's run.json,
records/, xmid_<x>/ with their picks and inversions, the line saved with its figures), the
workflow's choices and failures in workflow.json."""

import math
import shutil
import threading
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

from sigpipe.applications.line.folder import (
    computing,
    load_selection,
    new_run_folder,
    window_folder,
    write_error_log,
)
from sigpipe.applications.line.manifest import (
    InputFile,
    RecordOutcome,
    RunEnd,
    RunManifest,
    WindowOutcome,
)
from sigpipe.applications.line.measuring import measured_reach_m, record_reports
from sigpipe.applications.line.picking import load_curves
from sigpipe.applications.line.processing import (
    LineProcessing,
    ProcessingMode,
    check_line,
    muted,
)
from sigpipe.applications.line.products import save_line, save_line_figures
from sigpipe.applications.line.runner import (
    RunFailed,
    input_files,
    preprocess_records,
    process_windows,
    write_manifest,
)
from sigpipe.io.profile_folder import read_profile
from sigpipe.objects.acquisition.profile import Profile, ProfileKind
from sigpipe.objects.acquisition.window import Exclusions, Window
from sigpipe.objects.measures.limits import SignalLimits
from sigpipe.pipelines.pipeline import Pipeline
from sigpipe.pipelines.steps.dispersion import DispersionPhaseShift
from sigpipe.pipelines.steps.records import SelectionFK, SliceSegments
from sigpipe.running.tasks import Stopped, check

from paco.presets import preset
from paco.workflow.bands import banded, line_grid, window_band
from paco.workflow.inversion import invert_windows
from paco.workflow.passive import window_selection
from paco.workflow.picking import pick_mode_0
from paco.workflow.record import Choice, Failure, WorkflowRun, write_workflow_record
from paco.workflow.shots import with_shots
from paco.workflow.windows import (
    TRIALS_FOLDER,
    at_length,
    own_ranges,
    slicing_choices,
    with_step,
)

# Whose versions run.json records beside sigpipe's.
PACKAGES = ("PACo",)
# The settings the workflow chooses, by where a processing holds them (its windowing, its
# SliceSegments step), and the waves its images are of, those it picks (WAVE_TYPE): a user's value
# for one is refused until the chat's constraints meet the workflow's choices (the switch).
CHOSEN = {
    "windowing": ("receiver_count", "min_distance_m", "max_distance_m"),
    "SliceSegments": ("segment_duration_s", "segment_step_s"),
    "SelectionFK": ("threshold",),
    "DispersionPhaseShift": (
        "wave_type",
        "min_frequency_hz",
        "max_frequency_hz",
        "max_velocity_m_per_s",
        "velocity_count",
    ),
}
# Two values of a float setting of CHOSEN (a distance, a duration) this close, a fraction of the
# larger, are one: far over the floats' rounding (1e-16), far under any change a user means.
CHOSEN_MARGIN_FRACTION = 1e-9


def run_line(
    processing: LineProcessing,
    profile_folder: Path,
    runs_folder: Path,
    *,
    workers: int,
    stop: threading.Event | None = None,
) -> WorkflowRun:
    """The profile in `profile_folder` run end to end by `processing`, on `workers` processes, in a
    new run folder of `runs_folder` (its profile's runs); its record, written there as
    workflow.json. `processing` is PACo's preset for its mode (paco.presets) with the user's
    settings: none of those the workflow chooses (CHOSEN) may differ from the preset's, nor may
    it shift or mute a record (each shot's, the workflow's) or give a window its own steps (each
    window's), else ValueError. It is checked against the profile before anything runs
    (check_line: ValueError, every problem a line).

    A record or a window that fails does not stop the run: a failed record is left out of the
    windows (the run's exclusions), every failure in the record. A line no window length fits,
    or whose windows hold no shot, raises RunError. The run is being computed while it runs
    (sigpipe's computing: read-only to PAC's pages), its run.json growing with it, its end None
    until its picks, its inversions, its line and its record are saved. It ends as sigpipe's line
    runner ends one: a run that fails keeps the windows that had finished, its run.json saying it
    failed and why (the traceback in its ERROR_LOG_FILE), and its error is raised; a run stopped
    (`stop` set) keeps them too, its run.json saying it was stopped, and raises Stopped, unless
    none had succeeded: it is then removed."""
    _refuse_chosen(processing)
    profile = read_profile(profile_folder)
    check_line(processing, profile)
    inputs = input_files(profile, profile_folder)  # as they are when the run starts
    check(stop)
    run_id, run_folder = new_run_folder(runs_folder)
    try:
        with computing(run_folder):
            return _run(
                profile, profile_folder, inputs, processing, run_id, run_folder, workers, stop
            )
    except Stopped as stopped:
        if stopped.kept is None:  # no window succeeded: nothing to keep
            shutil.rmtree(run_folder, ignore_errors=True)
        raise


def _run(
    profile: Profile,
    profile_folder: Path,
    inputs: tuple[InputFile, ...],
    processing: LineProcessing,
    run_id: str,
    run_folder: Path,
    workers: int,
    stop: threading.Event | None,
) -> WorkflowRun:
    """The run's steps, in PAC's order, into `run_folder`, on `profile`'s files in
    `profile_folder` (`inputs`, as the run started): its record, written there. Its manifest grows
    as sigpipe's line runner's does: written as the run starts, once its records are done and as
    each window finishes, its end None until the run's record is written (completed); a run
    stopped or failed says so, with the windows that had finished."""
    started_at = datetime.now(UTC)
    records: tuple[RecordOutcome, ...] = ()
    exclusions: Exclusions | None = None
    outcomes: tuple[WindowOutcome, ...] = ()  # the run's windows that finished

    def manifest(ended: RunEnd | None = None, error: str | None = None) -> RunManifest:
        """The run's manifest as the run stands, written: how it `ended` (None: not yet), a
        failure's `error`."""
        return write_manifest(
            run_id, run_folder, profile, inputs, processing, started_at, records, outcomes,
            exclusions=exclusions, packages=PACKAGES, ended=ended, error=error,
        )  # fmt: skip

    def window_finished(outcome: WindowOutcome) -> None:
        """`outcome` among the run's windows that finished, its manifest written again."""
        nonlocal outcomes
        outcomes = (*outcomes, outcome)
        manifest()

    try:
        manifest()
        shots: dict[str, tuple[Choice, ...]] = {}
        if profile.kind == ProfileKind.ACTIVE:
            processing, shots = with_shots(
                processing, profile, profile_folder, run_folder, workers, stop
            )
        records = preprocess_records(
            processing, profile, profile_folder, run_folder, workers, stop=stop
        )
        failed = tuple(sorted(record.name for record in records if record.status == "failed"))
        exclusions = Exclusions(records=failed) if failed else None
        manifest()
        # The records as sigpipe measured them: each trace's SNR, and the line's reach.
        reports = record_reports(run_folder, records)
        snrs = {
            name: (report.trace_distances_m, report.trace_snrs_db)
            for name, report in reports.items()
            if report.trace_distances_m is not None and report.trace_snrs_db is not None
        }
        line: list[Choice] = []
        reach_m = measured_reach_m(reports)
        if reach_m is not None:
            processing = processing.replace(
                windowing=processing.windowing.replace(max_distance_m=reach_m)
            )
            why = (
                "the line's reach: past it from the shots, the traces' median SNR falls under "
                f"{SignalLimits().reach_snr_db:g} dB"
            )
            line.append(Choice(setting="windowing.max_distance_m", value=f"{reach_m:g}", why=why))
        processing, grid, chosen, readings = line_grid(
            processing, profile, records, run_folder, workers, exclusions, stop
        )
        line += [] if grid is None else [grid]
        processing = at_length(processing, profile, chosen.window_receiver_count)
        line += [chosen.choice, *slicing_choices(processing)]
        windows, ranges = own_ranges(
            chosen.windows,
            profile,
            processing.mode,
            readings,
            snrs,
            processing.windowing,
            exclusions,
        )
        trial = run_folder / TRIALS_FOLDER / f"{chosen.window_receiver_count}"
        window_steps, own = own_steps(processing, windows, run_folder, trial)
        processing = processing.replace(window_steps=window_steps)
        try:
            outcomes = process_windows(
                processing,
                profile,
                windows,
                records,
                run_folder,
                workers,
                on_window_finished=window_finished,
                exclusions=exclusions,
                stop=stop,
            )
        except RunFailed as loop_failed:
            raise loop_failed.error from None
        picks = pick_mode_0(run_folder, windows)
        picked = [
            unit for unit in picks if any(c.mode == 0 for c in load_curves(run_folder / unit))
        ]
        inversions, inversion_failures = invert_windows(run_folder, picked, workers, stop)
        save_line_figures(run_folder, save_line(run_folder))
        run = WorkflowRun(
            profile=profile.name,
            mode=processing.mode,
            run_id=run_id,
            line=tuple(line),
            windows={
                folder: (
                    *ranges.get(folder, ()),
                    *own.get(folder, ()),
                    *made,
                    *inversions.get(folder, ()),
                )
                for folder, made in picks.items()
            },
            records=shots,
            failures=(*_failures(records, outcomes), *inversion_failures),
        )
        write_workflow_record(run, run_folder)
        manifest("completed")
    except Stopped:
        if not any(window.status == "succeeded" for window in outcomes):
            raise Stopped() from None  # no window of the run succeeded: nothing to keep
        raise Stopped(manifest("stopped")) from None
    except Exception as error:
        manifest("failed", write_error_log(error, run_folder))
        raise
    return run


def own_steps(
    processing: LineProcessing, windows: Sequence[Window], run_folder: Path, imaged: Path
) -> tuple[dict[str, Pipeline], dict[str, tuple[Choice, ...]]]:
    """Each window's own steps where they are not the line's (`processing`'s windows): a passive
    window's f-k selection (window_selection) and each window's band (window_band), a passive or
    passive-active window's from its image at the line's length, in `imaged`; and each window's
    choices, by folder (xmid_<x>)."""
    imaging = processing.windows.first(DispersionPhaseShift)
    selection = processing.windows.first(SelectionFK)
    steps: dict[str, Pipeline] = {}
    choices: dict[str, tuple[Choice, ...]] = {}
    for window in windows:
        folder = window_folder(window.xmid_m)
        own, made = processing.windows, ()
        if processing.mode == ProcessingMode.PASSIVE and selection is not None:
            own_selection, chosen = window_selection(selection, load_selection(imaged / folder))
            own, made = with_step(own, own_selection), (*made, *chosen)
        if imaging is not None:
            band_hz = window_band(window, processing.mode, run_folder, imaged)
            own_imaging, chosen = banded(imaging, band_hz, processing.mode)
            own, made = with_step(own, own_imaging), (*made, *chosen)
        choices[folder] = made
        if own != processing.windows:
            steps[folder] = own
    return steps, choices


def _refuse_chosen(processing: LineProcessing) -> None:
    """ValueError naming a setting the workflow chooses (CHOSEN) that `processing` sets other than
    its mode's preset does, or for a record's shift or mute (each shot's, the workflow's), or for a
    window's own steps (each window's, the workflow's)."""
    if processing.record_steps or muted(processing.records):
        raise ValueError(
            "Each shot's trigger and mute (shift, muting) are the workflow's choice: leave them out, "
            f"as the {processing.mode} preset does."
        )
    if processing.window_steps:
        raise ValueError(
            "Each window's own steps (window_steps) are the workflow's choice: leave them out, as "
            f"the {processing.mode} preset does."
        )
    ours = _chosen(preset(processing.mode))
    for setting, value in _chosen(processing).items():
        preset_value = ours[setting]
        same = (
            math.isclose(value, preset_value, rel_tol=CHOSEN_MARGIN_FRACTION)
            if isinstance(value, float) and isinstance(preset_value, float)
            else value == preset_value
        )
        if not same:
            raise ValueError(
                f"{setting} is the workflow's choice: leave it as the {processing.mode} preset has "
                f"it ({preset_value})."
            )


def _chosen(processing: LineProcessing) -> dict[str, object]:
    """The settings of CHOSEN as `processing` has them, by name (<holder>.<setting>); a step it
    has none of gives none."""
    holders = {
        "windowing": processing.windowing,
        "SliceSegments": processing.windows.first(SliceSegments),
        "SelectionFK": processing.windows.first(SelectionFK),
        "DispersionPhaseShift": processing.windows.first(DispersionPhaseShift),
    }
    return {
        f"{holder}.{name}": None if found is None else getattr(found, name)
        for holder, found in holders.items()
        for name in CHOSEN[holder]
    }


def _failures(
    records: Sequence[RecordOutcome], windows: Sequence[WindowOutcome]
) -> tuple[Failure, ...]:
    """The run's failed records (by file name) and windows (by folder), with their errors."""
    return (
        *(Failure(where=r.name, error=r.error or "") for r in records if r.status == "failed"),
        *(Failure(where=w.folder, error=w.error or "") for w in windows if w.status == "failed"),
    )

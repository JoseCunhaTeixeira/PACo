"""A line's run end to end, as the workflow makes it (step 1's windows, step 2's shots, step 4's
passive segments and selection, step 5's grid and bands, step 6's mode 0, step 7's inversion,
PAC's defaults elsewhere): each shot's trigger and mute, its records preprocessed, the line's
velocity grid and window length, each window's shot range, selection and band, the images, each
window's mode 0 and its inversion, in a run folder PAC's pages open (sigpipe's run.json,
records/, xmid_<x>/ with their picks and inversions, the line saved with its figures), the
workflow's choices, the window lengths it tried and its failures in workflow.json (written as the
run starts, the settings the user gave in it, and again at its end). A setting the user gives is
kept for the whole line, at every shot and window; the workflow chooses the others."""

import math
import shutil
import threading
from collections.abc import Callable, Collection, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from types import MappingProxyType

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
from sigpipe.applications.line.processing import LineProcessing, ProcessingMode, check_line
from sigpipe.applications.line.products import save_line, save_line_figures
from sigpipe.applications.line.runner import (
    RunFailed,
    input_files,
    preprocess_records,
    process_windows,
    write_manifest,
)
from sigpipe.objects.acquisition.profile import Profile, ProfileKind
from sigpipe.objects.acquisition.window import Exclusions, Window
from sigpipe.objects.inversion.inversion import FreeLayers, Sampling
from sigpipe.objects.measures.limits import SignalLimits
from sigpipe.pipelines.pipeline import Pipeline
from sigpipe.pipelines.steps.dispersion import DispersionPhaseShift
from sigpipe.pipelines.steps.records import Mute, SelectionFK, Shift, SliceSegments
from sigpipe.running.tasks import ProgressCallback, Stopped, check

from paco.presets import preset
from paco.workflow.bands import banded, line_grid, window_band
from paco.workflow.inversion import PRIOR, SAMPLING, invert_windows
from paco.workflow.passive import window_selection
from paco.workflow.picking import pick_mode_0
from paco.workflow.record import (
    TRIALS_FOLDER,
    Choice,
    Failure,
    WorkflowRun,
    gives,
    write_workflow_record,
)
from paco.workflow.shots import with_shots
from paco.workflow.windows import (
    WAVE_TYPE,
    at_length,
    own_ranges,
    slicing_choices,
    with_step,
)

# Whose versions run.json records beside sigpipe's.
PACKAGES = ("PACo",)
# The settings the workflow chooses unless the user gives them, by where a processing holds them
# (its windowing, a step of its windows): one set other than the preset has it must be given. Each
# shot's trigger and mute (a Shift, a Mute in the records' steps, which the presets leave out) and
# the inversion's bounds and iterations are the workflow's too, unless given.
CHOSEN = {
    "windowing": ("receiver_count", "min_distance_m", "max_distance_m"),
    "SliceSegments": ("segment_duration_s", "segment_step_s"),
    "SelectionFK": ("threshold",),
    "DispersionPhaseShift": (
        "min_frequency_hz",
        "max_frequency_hz",
        "max_velocity_m_per_s",
        "velocity_count",
    ),
}
# Two values of a float setting of CHOSEN (a distance, a duration) this close, a fraction of the
# larger, are one: far over the floats' rounding (1e-16), far under any change a user means.
CHOSEN_MARGIN_FRACTION = 1e-9
# The user's settings when they give none: the workflow chooses all it chooses.
NOTHING_GIVEN: Mapping[str, str] = MappingProxyType({})

# Where a run stands, told each time it changes (run_line's on_progress): its stage in a few
# words, with its units done of those to do where it counts them.
type OnProgress = Callable[[str], None]


def run_line(
    processing: LineProcessing,
    profile: Profile,
    profile_folder: Path,
    runs_folder: Path,
    *,
    workers: int,
    stop: threading.Event | None = None,
    given: Mapping[str, str] = NOTHING_GIVEN,
    prior: FreeLayers = PRIOR,
    sampling: Sampling = SAMPLING,
    on_started: Callable[[str], None] | None = None,
    on_progress: OnProgress | None = None,
    invert: bool = True,
) -> WorkflowRun:
    """`profile` (its records' files in `profile_folder`) run end to end by `processing`, on
    `workers` processes, in a new run folder of `runs_folder` (its profile's runs); its record,
    written there as workflow.json. `processing` is PACo's preset for its mode (paco.presets), and `prior` and
    `sampling` the inversion's (PRIOR, SAMPLING), with the user's settings applied, `given` their
    names (<holder>.<field>: windowing, a step's kind, prior, sampling) and values as text: each is
    kept for the whole line, at every shot and window, the workflow choosing the others.
    ValueError, in a sentence naming it, for a setting the workflow chooses (CHOSEN) set other
    than the preset has it and not given, a Shift or a Mute in the records' steps none of whose
    settings is given, a record's or a window's own steps (the workflow's), or other waves than
    the workflow picks (WAVE_TYPE). It is checked against the profile before anything runs
    (check_line: ValueError, every problem a line). `on_started` is told the run's id once its
    run.json and its record (the settings given) are written, before its work, and `on_progress`
    where it stands as that changes; `invert` False ends the run after its picks, no window
    inverted.

    A record or a window that fails does not stop the run: a failed record is left out of the
    windows (the run's exclusions), every failure in the record. A line no window length fits,
    or whose windows hold no shot, raises RunError. The run is being computed while it runs
    (sigpipe's computing: read-only to PAC's pages), its run.json growing with it, its end None
    until its picks, its inversions, its line and its record are saved. It ends as sigpipe's line
    runner ends one: a run that fails keeps the windows that had finished, its run.json saying it
    failed and why (the traceback in its ERROR_LOG_FILE), and its error is raised; a run stopped
    (`stop` set) keeps them too, its run.json saying it was stopped, and raises Stopped, unless
    none had succeeded: it is then removed."""
    _refuse_chosen(processing, given)
    check_line(processing, profile)
    inputs = input_files(profile, profile_folder)  # as they are when the run starts
    check(stop)
    run_id, run_folder = new_run_folder(runs_folder)
    try:
        with computing(run_folder):
            return _run(
                profile,
                profile_folder,
                inputs,
                processing,
                run_id,
                run_folder,
                workers,
                stop,
                given=given,
                prior=prior,
                sampling=sampling,
                on_started=on_started,
                on_progress=on_progress,
                invert=invert,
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
    *,
    given: Mapping[str, str],
    prior: FreeLayers,
    sampling: Sampling,
    on_started: Callable[[str], None] | None,
    on_progress: OnProgress | None,
    invert: bool,
) -> WorkflowRun:
    """The run's steps, in PAC's order, into `run_folder`, on `profile`'s files in
    `profile_folder` (`inputs`, as the run started), the user's settings `given` kept (run_line):
    its record, written there as the run starts (the settings given) and with every choice once
    it ends. Its manifest grows as sigpipe's line runner's does: written as the run starts
    (`on_started` then told), once its records are done and as each window finishes, its end None
    until the run's record is written (completed); a run stopped or failed says so, with the
    windows that had finished. `on_progress` is told each stage as it starts, and the units done
    of a stage that counts them as each finishes."""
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

    def told(stage: str) -> None:
        """`on_progress` told `stage`, where there is one."""
        if on_progress is not None:
            on_progress(stage)

    def counted(stage: str) -> ProgressCallback:
        """The stage's units done of those to do, told as `stage`: n of m."""
        return lambda done, total: told(f"{stage}: {done} of {total}")

    try:
        manifest()
        # The settings given, read by PAC's run card while the run goes, and after it if it stops.
        write_workflow_record(
            WorkflowRun(
                profile=profile.name, mode=processing.mode, run_id=run_id, given=dict(given)
            ),
            run_folder,
        )
        if on_started is not None:
            on_started(run_id)
        shots: dict[str, tuple[Choice, ...]] = {}
        if profile.kind == ProfileKind.ACTIVE:
            told("choosing each shot's trigger and mute")
            processing, shots = with_shots(
                processing, profile, profile_folder, run_folder, workers, stop
            )
        told("preprocessing the records")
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
        if reach_m is not None and "windowing.max_distance_m" not in given:
            processing = processing.replace(
                windowing=processing.windowing.replace(max_distance_m=reach_m)
            )
            why = (
                "the line's reach, where the traces' median SNR falls under "
                f"{SignalLimits().reach_snr_db:g} dB"
            )
            line.append(Choice(setting="windowing.max_distance_m", value=f"{reach_m:g}", why=why))
        processing, grid, chosen, readings = line_grid(
            processing,
            profile,
            records,
            run_folder,
            workers,
            exclusions,
            stop,
            given,
            on_tried=counted("trying window lengths"),
        )
        line += [] if grid is None else [grid]
        processing = at_length(processing, profile, chosen.window_receiver_count, given)
        line += [] if "windowing.receiver_count" in given else [chosen.choice]
        line += slicing_choices(processing, given)
        windows, ranges = own_ranges(
            chosen.windows,
            profile,
            processing.mode,
            readings,
            snrs,
            processing.windowing,
            exclusions,
            given,
        )
        trial = run_folder / TRIALS_FOLDER / f"{chosen.window_receiver_count}"
        window_steps, own = own_steps(processing, windows, run_folder, trial, given)
        processing = processing.replace(window_steps=window_steps)
        try:
            outcomes = process_windows(
                processing,
                profile,
                windows,
                records,
                run_folder,
                workers,
                on_progress=counted("making the dispersion images"),
                on_window_finished=window_finished,
                exclusions=exclusions,
                stop=stop,
            )
        except RunFailed as loop_failed:
            raise loop_failed.error from None
        told("auto-picking mode 0 on every window")
        picks = pick_mode_0(run_folder, windows)
        inversions: dict[str, tuple[Choice, ...]] = {}
        inversion_failures: tuple[Failure, ...] = ()
        if invert:
            picked = [
                unit for unit in picks if any(c.mode == 0 for c in load_curves(run_folder / unit))
            ]
            # The iterations the user gave are the chains' own: no window inverted again.
            inversions, inversion_failures = invert_windows(
                run_folder,
                picked,
                workers,
                stop,
                prior,
                sampling,
                retry="sampling.iteration_count" not in given,
                on_progress=counted("inverting the windows for Vs"),
            )
        told("saving the sections and figures")
        save_line_figures(run_folder, save_line(run_folder))
        run = WorkflowRun(
            profile=profile.name,
            mode=processing.mode,
            run_id=run_id,
            given=dict(given),
            line=tuple(line),
            tried_lengths=chosen.tried,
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
    processing: LineProcessing,
    windows: Sequence[Window],
    run_folder: Path,
    imaged: Path,
    given: Collection[str] = (),
) -> tuple[dict[str, Pipeline], dict[str, tuple[Choice, ...]]]:
    """Each window's own steps where they are not the line's (`processing`'s windows): a passive
    window's f-k selection (window_selection) and each window's band (window_band), a passive or
    passive-active window's from its image at the line's length, in `imaged`; and each window's
    choices, by folder (xmid_<x>). A threshold or a band's end the user gave (`given`, their
    settings' names) is every window's."""
    imaging = processing.windows.first(DispersionPhaseShift)
    selection = (
        processing.windows.first(SelectionFK)
        if processing.mode == ProcessingMode.PASSIVE and "SelectionFK.threshold" not in given
        else None
    )
    steps: dict[str, Pipeline] = {}
    choices: dict[str, tuple[Choice, ...]] = {}
    for window in windows:
        folder = window_folder(window.xmid_m)
        own, made = processing.windows, ()
        if selection is not None:
            own_selection, chosen = window_selection(selection, load_selection(imaged / folder))
            own, made = with_step(own, own_selection), (*made, *chosen)
        if imaging is not None:
            band_hz = window_band(window, processing.mode, run_folder, imaged)
            own_imaging, chosen = banded(imaging, band_hz, processing.mode, given)
            own, made = with_step(own, own_imaging), (*made, *chosen)
        choices[folder] = made
        if own != processing.windows:
            steps[folder] = own
    return steps, choices


def _refuse_chosen(processing: LineProcessing, given: Collection[str]) -> None:
    """ValueError, in a sentence naming it, for what `processing` sets of the workflow's choices
    that the user did not give (`given`, their settings' names): a setting of CHOSEN other than its
    mode's preset has it, a Shift or a Mute in its records' steps (each shot's trigger and mute);
    and, given or not, for a record's or a window's own steps (each shot's, each window's: the
    workflow's) and for other waves than the workflow picks (WAVE_TYPE)."""
    mode = processing.mode
    for own, which in ((processing.record_steps, "record"), (processing.window_steps, "window")):
        if own:
            raise ValueError(
                f"Each {which}'s own steps ({which}_steps) are the workflow's choice: leave them "
                f"out, as the {mode} preset does."
            )
    for step, what in ((Shift, "trigger"), (Mute, "mute")):
        name = step.__name__
        if processing.records.first(step) is not None and not gives(given, name):
            raise ValueError(
                f"Each shot's {what} is the workflow's choice unless given: give {name}'s settings, "
                f"or leave {name} out of the records' steps as the {mode} preset does."
            )
    imaging = processing.windows.first(DispersionPhaseShift)
    if imaging is not None and imaging.wave_type != WAVE_TYPE:
        raise ValueError(
            f"The workflow picks {WAVE_TYPE} waves alone: DispersionPhaseShift.wave_type must be "
            f"{WAVE_TYPE}, as the {mode} preset has it."
        )
    ours = _chosen(preset(mode))
    for setting, value in _chosen(processing).items():
        preset_value = ours[setting]
        same = (
            math.isclose(value, preset_value, rel_tol=CHOSEN_MARGIN_FRACTION)
            if isinstance(value, float) and isinstance(preset_value, float)
            else value == preset_value
        )
        if not same and setting not in given:
            raise ValueError(
                f"{setting} is the workflow's choice unless given: give it, or leave it as the "
                f"{mode} preset has it ({preset_value})."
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

"""A line's run end to end, as the original workflow makes it, one set of settings for the whole
line, every record and every window alike, as a person sets them in PAC's pages: the surface
waves' cone from the gathers; the records preprocessed and judged by G1 (the traces and records it
leaves out, then the receivers off on most records); the windows' farthest shot at the line's
reach; one window length for the whole line (the ladder's trial windows); the line's trigger and
mute (the mute trial, the records preprocessed and judged again with a mute kept); a passive
line's segments; the images' band within the records' usable band; every window imaged and
judged by G2; the line loop (the changes of the line's settings the gates ask, kept when more
windows give a curve G3 passes); each window's mode 0 picked once by the tracker and judged by G3,
the curves by G4; then each window's inversion (step 7's). In a run folder PAC's pages open
(sigpipe's run.json, records/, xmid_<x>/ with their picks and inversions, the line saved with its
figures), the workflow's choices, its trials and the gates' verdicts in workflow.json (written as
the run starts, the settings the user gave in it, and again at its end). A setting the user gives
is kept for the whole line; the workflow chooses the others."""

import math
import shutil
import threading
from collections.abc import Callable, Collection, Mapping, Sequence
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from types import MappingProxyType

from pydantic import ValidationError
from sigpipe.algorithms.acquisition.windowing import build_windows
from sigpipe.applications.line.folder import (
    RECORDS_FOLDER,
    RunError,
    computing,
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
from sigpipe.applications.line.processing import LineProcessing, ProcessingMode, check_line
from sigpipe.applications.line.products import save_line, save_line_figures
from sigpipe.applications.line.runner import (
    RunFailed,
    input_files,
    preprocess_records,
    process_windows,
    write_manifest,
)
from sigpipe.objects.acquisition.profile import Profile
from sigpipe.objects.acquisition.window import Exclusions
from sigpipe.objects.dispersion.dispersion import WaveType
from sigpipe.objects.inversion.inversion import FreeLayers, Sampling
from sigpipe.pipelines.steps.dispersion import DispersionPhaseShift
from sigpipe.pipelines.steps.records import Mute, SelectionFK, Shift, SliceSegments
from sigpipe.running.tasks import ProgressCallback, Stopped, check

from paco.presets import preset
from paco.workflow.g1_signal import mute_settings
from paco.workflow.gates import LINE, GateResult
from paco.workflow.inversion import PRIOR, SAMPLING, invert_windows
from paco.workflow.judging import SIGNAL, Settled, judge_images, kept_results, settle_records
from paco.workflow.line_loop import Ask, LineState, settle_line, settled_asks
from paco.workflow.muting import choose_mute, estimate_cone, line_trigger, mutable, mute_candidates
from paco.workflow.picking import pick_line
from paco.workflow.record import (
    Choice,
    Failure,
    LineTrial,
    WorkflowRun,
    gives,
    write_workflow_record,
)
from paco.workflow.segments import (
    SEGMENT_DURATION_SETTING,
    choose_segments,
    sized_slicing,
    slicing_choice,
)
from paco.workflow.settings import applied
from paco.workflow.trials import (
    WINDOW_RECEIVER_COUNT_SETTING,
    cap_band,
    choose_length,
    far_limit,
    ladder,
)

# Whose versions run.json records beside sigpipe's.
PACKAGES = ("PACo",)
# The waves the workflow's lines are of, its picks': PAC's, Rayleigh waves, as PACo's presets
# (paco.presets) image them.
WAVE_TYPE: WaveType = "rayleigh"
# The settings the workflow chooses for the whole line unless the user gives them, by where a
# processing holds them (its windowing, a step of its windows): one set other than the preset has
# it must be given. The line's trigger and mute (a Shift, a Mute in the records' steps, which the
# presets leave out) and the inversion's bounds and iterations are the workflow's too, unless
# given.
CHOSEN = {
    "windowing": ("receiver_count", "max_distance_m"),
    "SliceSegments": ("segment_duration_s", "segment_step_s"),
    "SelectionFK": ("threshold", "min_velocity_m_per_s", "max_velocity_m_per_s"),
    "DispersionPhaseShift": (
        "min_frequency_hz",
        "max_frequency_hz",
        "min_velocity_m_per_s",
        "max_velocity_m_per_s",
    ),
}
# Two values of a float setting of CHOSEN (a distance, a duration) this close, a fraction of the
# larger, are one: far over the floats' rounding (1e-16), far under any change a user means.
CHOSEN_MARGIN_FRACTION = 1e-9
# The user's settings when they give none: the workflow chooses all it chooses.
NOTHING_GIVEN: Mapping[str, str] = MappingProxyType({})
# The stage a change the line loop kept is told as: the records preprocessed again where it is
# theirs, then every window imaged again.
REMAKING = "making the line again with the change kept"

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
    written there as workflow.json. `processing` is PACo's preset for its mode (paco.presets), and
    `prior` and `sampling` the inversion's (PRIOR, SAMPLING), with the user's settings applied,
    `given` their names (<holder>.<field>: windowing, a step's kind, prior, sampling) and values
    as text: each is kept for the whole line, the workflow choosing the others. ValueError, in a
    sentence naming it, for a setting the workflow chooses (CHOSEN) set other than the preset has
    it and not given, a Shift or a Mute in the records' steps none of whose settings is given, a
    record's or a window's own steps (every record and window is on the line's settings), or other
    waves than the workflow picks (WAVE_TYPE). It is checked against the profile before anything
    runs (check_line: ValueError, every problem a line), at the shortest window length the
    workflow tries unless the user gave one. `on_started` is told the run's id once its run.json
    and its record (the settings given) are written, before its work, and `on_progress` where it
    stands as that changes; `invert` False ends the run after its picks, no window inverted.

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
    check_line(_at_shortest(processing, profile, given), profile)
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
    """The run's steps, in the original workflow's order, into `run_folder`, on `profile`'s files
    in `profile_folder` (`inputs`, as the run started), the user's settings `given` kept
    (run_line): its record, written there as the run starts (the settings given) and with every
    choice once it ends. Its manifest grows as sigpipe's line runner's does: written as the run
    starts (`on_started` then told), as its records are done and as each window finishes, its end
    None until the run's record is written (completed); a run stopped or failed says so, with the
    windows that had finished. `on_progress` is told each stage as it starts, and the units done of
    a stage that counts them as each finishes."""
    started_at = datetime.now(UTC)
    records: tuple[RecordOutcome, ...] = ()
    exclusions = Exclusions()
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

    def preprocess(stage: str) -> None:
        """The line's records preprocessed with the line's settings, in place of any before; the
        failed ones left out of the windows."""
        nonlocal records, exclusions
        told(stage)
        shutil.rmtree(run_folder / RECORDS_FOLDER, ignore_errors=True)
        records = preprocess_records(
            processing, profile, profile_folder, run_folder, workers, stop=stop
        )
        exclusions = Exclusions(
            records=tuple(sorted(one.name for one in records if one.status == "failed"))
        )
        manifest()

    def settle(reach_m: float | None, cone: Mute | None = None) -> Settled:
        """G1 on the line's records (settle_records), what it leaves out the run's exclusions."""
        nonlocal exclusions
        settled = settle_records(
            run_folder, processing, profile, records, reach_m=reach_m, cone=cone,
            exclusions=exclusions,
        )  # fmt: skip
        exclusions = settled.exclusions
        manifest()
        return settled

    def image(stage: str) -> tuple[WindowOutcome, ...]:
        """Every window of the line imaged with the line's settings, in place of any before."""
        nonlocal outcomes
        outcomes = ()
        try:
            outcomes = process_windows(
                processing,
                profile,
                windows,
                records,
                run_folder,
                workers,
                on_progress=counted(stage),
                on_window_finished=window_finished,
                exclusions=exclusions,
                stop=stop,
            )
        except RunFailed as loop_failed:
            raise loop_failed.error from None
        return outcomes

    def remake(state: LineState, ask: Ask) -> LineState:
        """The line made again with the change `ask` the line loop kept: a change of the records
        preprocessing them again and G1 judging them again; every window imaged again, G2 judging
        each."""
        nonlocal processing
        processing = applied(state.processing, ask.settings)
        settled = state.settled
        if ask.stage == "preprocessing":
            preprocess(REMAKING)
            settled = settle(reach_m)
        made = image(REMAKING)
        return LineState(
            processing=processing,
            records=records,
            settled=settled,
            outcomes=made,
            images=judge_images(run_folder, processing, made),
        )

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
        preprocess("preprocessing the records")
        # The surface waves' cone from the gathers of the records that could be read, for the
        # mute trial and G1's fast arrivals; none over a mute the user gave, nor on a passive line.
        readable = profile.replace(
            records=tuple(one for one in profile.records if one.name not in exclusions.records)
        )
        cone = (
            estimate_cone(processing, readable, profile_folder)
            if mutable(processing) and not gives(given, Mute.__name__)
            else None
        )
        fast = (
            mute_candidates(cone, profile.sampling_frequency_hz)["cone"]
            if cone is not None
            else None
        )
        reach_m = measured_reach_m(record_reports(run_folder, records))
        settled = settle(reach_m, fast)
        # The band the records G1 kept share, as first preprocessed: a mute, narrowing a record's
        # spectrum, would cut the long wavelengths.
        usable_bands_hz = list(settled.usable_bands_hz.values())
        # The settings in the order of PAC's page: the windows (the farthest shot, the length),
        # the preprocessing (the mute), the interferometry (a passive line's segments), then the
        # dispersion image (its band). A window stacks its nearest shots too: no near field
        # unless the user gives windowing.min_distance_m.
        settings, notes = far_limit(given, reach_m, SIGNAL.reach_snr_db)
        processing = applied(processing, settings)
        line = _choices(settings, notes)
        # A passive line's lengths each tried with segments as long as its windows ask, the
        # user's left as they are: longer windows need longer segments.
        sized = (
            partial(sized_slicing, profile=profile)
            if processing.mode == ProcessingMode.PASSIVE
            and not gives(given, SliceSegments.__name__)
            else None
        )
        told("trying window lengths")
        length = choose_length(
            processing,
            profile,
            records,
            run_folder,
            workers,
            given_count=processing.windowing.receiver_count
            if WINDOW_RECEIVER_COUNT_SETTING in given
            else None,
            exclusions=exclusions,
            slicing=sized,
            stop=stop,
        )
        count = length.window_receiver_count
        slicing = sized(count) if sized is not None else {}
        processing = applied(processing, {WINDOW_RECEIVER_COUNT_SETTING: count, **slicing})
        line += [] if WINDOW_RECEIVER_COUNT_SETTING in given else [length.choice]
        if sized is not None:
            line.append(slicing_choice(slicing[SEGMENT_DURATION_SETTING]))
        # The mute trial at the line's length: a mute kept changes the images, never the windows;
        # the records then preprocessed again with it, and judged again by G1. First the shots'
        # trigger, where their first breaks put them (the trigger is the muting's), unless the
        # user gave one.
        if cone is not None:
            trigger, trigger_notes = (
                line_trigger(
                    kept_results(settled),
                    {record.name: record.trigger_time_s for record in profile.records},
                    SIGNAL.max_trigger_error_s,
                )
                if not gives(given, Shift.__name__)
                else ({}, ())
            )
            told("trying mutes")
            trial = choose_mute(
                processing,
                profile,
                profile_folder,
                run_folder,
                cone,
                workers,
                exclusions=exclusions,
                settle=partial(_settle_trial, profile=profile, reach_m=reach_m),
                trigger_time_s=trigger.get("Shift.trigger_time_s"),
                stop=stop,
            )
            if trial is not None:
                line.append(trial.choice)
            if trial is not None and trial.mute is not None:
                # The trigger with it, the muting's: the line's, or each record's own from its
                # file, as the trial ran it.
                shift = (
                    {}
                    if processing.records.first(Shift) is not None
                    else {"Shift.trigger_time_s": trial.trigger_time_s}
                )
                processing = applied(processing, {**shift, **mute_settings(trial.mute)})
                line += _choices(trigger, trigger_notes)
                preprocess("preprocessing the records again with the mute")
                settled = settle(reach_m)
        # A passive line's segments: those its length was chosen with; the user's given, their f-k
        # selection tried on the trial windows, unless the user set it too.
        if processing.mode == ProcessingMode.PASSIVE and sized is None:
            told("trying the segments' f-k selections")
            settings, chosen = choose_segments(processing, profile, run_folder, exclusions, given)
            processing = applied(processing, settings)
            line += [] if chosen is None else [chosen]
        imaging = processing.windows.first(DispersionPhaseShift)
        if imaging is not None:
            settings, notes = cap_band(
                imaging, usable_bands_hz, profile.nyquist_frequency_hz, given
            )
            processing = applied(processing, settings)
            line += _choices(settings, notes)
        windows = build_windows(profile, processing.windowing)
        if not windows:
            raise RunError(
                f"No window of {count} receivers of profile '{profile.name}' has a shot: widen "
                "windowing.min_distance_m and windowing.max_distance_m."
            )
        made = image("making the dispersion images")
        told("trying changes of the line's settings")
        state, line_trials = settle_line(
            LineState(
                processing=processing,
                records=records,
                settled=settled,
                outcomes=made,
                images=judge_images(run_folder, processing, made),
            ),
            profile,
            profile_folder,
            run_folder,
            {window_folder(window.xmid_m): window for window in windows},
            given,
            workers,
            remake=remake,
            stop=stop,
        )
        line = _kept(line, line_trials)
        told("auto-picking mode 0 on every window")
        picked = pick_line(
            run_folder,
            state.outcomes,
            state.images,
            workers,
            passive=processing.mode == ProcessingMode.PASSIVE,
            stop=stop,
        )
        judged = _judged(
            settled_asks(state.settled.results, given), settled_asks(state.images, given), picked
        )
        inversions: dict[str, tuple[Choice, ...]] = {}
        inversion_failures: tuple[Failure, ...] = ()
        if invert:
            # The curves G4 did not reject (each G3 kept); the iterations the user gave are the
            # chains' own: no window inverted again.
            kept = [
                unit
                for unit, results in picked.items()
                if unit != LINE
                and any(one.gate == "G4" and one.verdict != "reject" for one in results)
            ]
            inversions, inversion_failures = invert_windows(
                run_folder,
                kept,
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
            tried_lengths=length.tried,
            line_trials=line_trials,
            judged=judged,
            windows=inversions,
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


def _settle_trial(
    folder: Path,
    processing: LineProcessing,
    records: tuple[RecordOutcome, ...],
    *,
    profile: Profile,
    reach_m: float | None,
) -> Exclusions:
    """A mute trial candidate's records (in its `folder`, preprocessed with its `processing`)
    judged by G1 as the line's are once a mute is kept: the traces and records it leaves out."""
    return settle_records(folder, processing, profile, records, reach_m=reach_m).exclusions


def _at_shortest(
    processing: LineProcessing, profile: Profile, given: Collection[str]
) -> LineProcessing:
    """`processing` at the shortest window length the workflow tries on `profile`'s line (the
    ladder's: the whole line where it is shorter than every rung), what the line is checked at;
    as it is where the user gave the length, or where no window fits the line (sigpipe refuses
    it, check_line saying why)."""
    if WINDOW_RECEIVER_COUNT_SETTING in given:
        return processing
    try:
        return applied(
            processing, {WINDOW_RECEIVER_COUNT_SETTING: ladder(len(profile.receivers))[0]}
        )
    except ValidationError:
        return processing


def _choices(settings: Mapping[str, float | None], notes: Sequence[str]) -> list[Choice]:
    """Each of `settings` as the line's choice, with the note naming it as its reason (the last:
    a band capped then widened says so twice)."""
    return [
        Choice(
            setting=name,
            value="none" if value is None else f"{value:g}",
            why=next(note for note in reversed(notes) if note.startswith(name)),
        )
        for name, value in settings.items()
    ]


def _kept(line: Sequence[Choice], trials: Sequence[LineTrial]) -> list[Choice]:
    """The line's choices with the changes the line loop kept, each in place of the choices of the
    settings it changed (a mute's in place of the mute trial's)."""
    kept = list(line)
    for trial in trials:
        if not trial.kept:
            continue
        holders = {name.partition(".")[0] for name in trial.settings}
        kept = [
            one for one in kept if one.setting not in trial.settings and one.setting not in holders
        ]
        kept += [
            Choice(setting=name, value="none" if value is None else f"{value:g}", why=trial.why)
            for name, value in trial.settings.items()
        ]
    return kept


def _judged(
    records: Mapping[str, GateResult],
    images: Mapping[str, GateResult],
    picked: Mapping[str, tuple[GateResult, ...]],
) -> dict[str, tuple[GateResult, ...]]:
    """The gates' results by unit, as the run's record holds them: G1's on each record and on the
    line, G2's on each window's image, G3's and G4's on its pick, G4's on the line; their measures
    in sigpipe's reports, left out."""
    judged: dict[str, tuple[GateResult, ...]] = {}
    for unit, results in (
        *((unit, (result,)) for unit, result in records.items()),
        *((unit, (result,)) for unit, result in images.items()),
        *picked.items(),
    ):
        judged[unit] = (*judged.get(unit, ()), *(one.replace(measures=()) for one in results))
    return judged


def _refuse_chosen(processing: LineProcessing, given: Collection[str]) -> None:
    """ValueError, in a sentence naming it, for what `processing` sets of the workflow's choices
    that the user did not give (`given`, their settings' names): a setting of CHOSEN other than its
    mode's preset has it, a Shift or a Mute in its records' steps (the line's trigger and mute);
    and, given or not, for a record's or a window's own steps (every record and window is on the
    line's settings) and for other waves than the workflow picks (WAVE_TYPE)."""
    mode = processing.mode
    for own, which in ((processing.record_steps, "record"), (processing.window_steps, "window")):
        if own:
            raise ValueError(
                f"Each {which}'s own steps ({which}_steps) are not the workflow's: every {which} "
                f"is on the line's settings. Leave them out, as the {mode} preset does."
            )
    for step, what in ((Shift, "trigger"), (Mute, "mute")):
        name = step.__name__
        if processing.records.first(step) is not None and not gives(given, name):
            raise ValueError(
                f"The line's {what} is the workflow's choice unless given: give {name}'s "
                f"settings, or leave {name} out of the records' steps as the {mode} preset does."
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

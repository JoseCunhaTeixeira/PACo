"""A line's run with the settings chosen (run_chosen), one set for the whole line, every record and
every window alike: its records preprocessed and cleaned by G1's rule (paco.assistant.cleaning);
the usual rules applied where the user set nothing (usual_settings: the windows' farthest shot at
the line's reach, the images' band within the records' median usable band, the line's trigger
with a mute); the records preprocessed again with the mute where there is one, and cleaned again;
every window imaged, its velocity grid raised where its ridge peaks on the grid's edge; every
window's mode 0 picked by the tracker. No inversion. In a run folder PAC's pages open (sigpipe's
run.json, records/, xmid_<x>/ with their picks, the line saved with its figures)."""

import shutil
import threading
from collections.abc import Callable, Collection
from datetime import UTC, datetime
from functools import partial
from pathlib import Path

from sigpipe.algorithms.acquisition.windowing import build_windows
from sigpipe.applications.line.folder import (
    RECORDS_FOLDER,
    RunError,
    computing,
    new_run_folder,
    write_error_log,
)
from sigpipe.applications.line.manifest import (
    InputFile,
    RecordOutcome,
    RunEnd,
    RunManifest,
    WindowOutcome,
)
from sigpipe.applications.line.processing import LineProcessing, check_line
from sigpipe.applications.line.products import save_line, save_line_figures
from sigpipe.applications.line.runner import (
    RunFailed,
    input_files,
    process_windows,
    write_manifest,
)
from sigpipe.objects.acquisition.profile import Profile
from sigpipe.objects.acquisition.window import Exclusions
from sigpipe.objects.model import Model
from sigpipe.pipelines.steps.dispersion import DispersionPhaseShift
from sigpipe.pipelines.steps.records import Mute, Shift
from sigpipe.running.tasks import ProgressCallback, Stopped, check

from paco.assistant.cleaning import (
    SIGNAL,
    Cleaned,
    LeftOut,
    clean_records,
    kept_results,
    left_out_of,
)
from paco.assistant.line import cap_band, far_limit, raise_grids
from paco.assistant.muting import line_trigger
from paco.assistant.picking import each_window, pick_window
from paco.assistant.settings import applied

# Whose versions run.json records beside sigpipe's.
PACKAGES = ("PACo",)
TRIGGER_SETTING = "Shift.trigger_time_s"

# Where a run stands, told each time it changes: its stage in a few words, with its units done of
# those to do where it counts them.
type OnProgress = Callable[[str], None]
# A records' processing preprocessed and cleaned somewhere (within the line's reach, None: as
# measured then): the folder holding them (its records/), and their cleaning.
type Clean = Callable[[LineProcessing, float | None], tuple[Path, Cleaned]]


class Prepared(Model):
    """A line's records ready for its windows: the processing the usual rules completed
    (`processing`), its records as last preprocessed (`records`, in `folder`'s records/) and what
    the windows leave out of them (`exclusions`; `left_out`, what their cleaning left out and why,
    the records the user keeps among them), the cleaning of the records unmuted (`unmuted`: what
    G1 left out, the line's reach), and what the usual rules set, in words (`notes`)."""

    processing: LineProcessing
    records: tuple[RecordOutcome, ...]
    folder: Path
    exclusions: Exclusions
    left_out: LeftOut
    unmuted: Cleaned
    notes: tuple[str, ...]


def usual_settings(
    processing: LineProcessing, unmuted: Cleaned, profile: Profile, given: Collection[str]
) -> tuple[dict[str, object], tuple[str, ...]]:
    """The settings the usual rules give `processing` on `profile`'s line, from its records'
    cleaning unmuted (`unmuted`), none of those set (`given`, their names): the windows' farthest
    shot at the line's reach (far_limit), the images' band within the records' median usable band
    (cap_band), and with a mute and no trigger set, the line's trigger, where the first breaks
    put the shots (line_trigger; None: each record's own, on time). With their notes."""
    settings: dict[str, object] = {}
    far, notes = far_limit(given, unmuted.reach_m, SIGNAL.reach_snr_db)
    settings |= far
    imaging = processing.windows.first(DispersionPhaseShift)
    if imaging is not None:
        band, band_notes = cap_band(
            imaging,
            list(unmuted.settled.usable_bands_hz.values()),
            profile.nyquist_frequency_hz,
            given,
        )
        settings |= band
        notes += band_notes
    if processing.records.first(Mute) is not None and processing.records.first(Shift) is None:
        trigger, trigger_notes = _line_trigger(unmuted, profile)
        settings[TRIGGER_SETTING] = trigger.get(TRIGGER_SETTING)
        notes += trigger_notes
    return settings, notes


def line_trigger_s(unmuted: Cleaned, profile: Profile) -> float | None:
    """The trigger every mute of `profile`'s line runs with, from its records' cleaning unmuted
    (`unmuted`): where their first breaks put the shots, when G1 finds them off their files'
    trigger by more than its limit (line_trigger); None where the files' triggers stand."""
    trigger, _ = _line_trigger(unmuted, profile)
    return trigger.get(TRIGGER_SETTING)


def _line_trigger(
    unmuted: Cleaned, profile: Profile
) -> tuple[dict[str, float | None], tuple[str, ...]]:
    """line_trigger on the records G1 kept of `unmuted`, their files' triggers `profile`'s."""
    return line_trigger(
        kept_results(unmuted.settled),
        {record.name: record.trigger_time_s for record in profile.records},
        SIGNAL.max_trigger_error_s,
    )


def prepare_records(
    processing: LineProcessing,
    profile: Profile,
    clean: Clean,
    *,
    given: Collection[str] = (),
    kept_records: Collection[str] = (),
    told: OnProgress | None = None,
) -> Prepared:
    """The records of `processing`'s line made ready for its windows: preprocessed without its
    mute and cleaned (`clean`), the usual rules applied but to the settings set (`given`, their
    names: usual_settings), then, with a mute, preprocessed again with it and the line's trigger
    and cleaned again, within the reach first measured; the records the user keeps though the
    cleaning left them out (`kept_records`) in the windows. `told` each stage as it starts."""

    def tell(stage: str) -> None:
        if told is not None:
            told(stage)

    tell("preprocessing the records")
    folder, unmuted = clean(processing.replace(records=processing.records.without(Mute)), None)
    settings, notes = usual_settings(processing, unmuted, profile, given)
    processing = applied(processing, settings)
    cleaned = unmuted
    if processing.records.first(Mute) is not None:
        tell("preprocessing the records again with the mute")
        folder, cleaned = clean(processing, unmuted.reach_m)
    exclusions = cleaned.settled.exclusions
    return Prepared(
        processing=processing,
        records=cleaned.records,
        folder=folder,
        exclusions=exclusions.replace(
            records=tuple(name for name in exclusions.records if name not in kept_records)
        ),
        left_out=left_out_of(cleaned, profile),
        unmuted=unmuted,
        notes=notes,
    )


def run_chosen(
    processing: LineProcessing,
    profile: Profile,
    profile_folder: Path,
    runs_folder: Path,
    *,
    workers: int,
    given: Collection[str] = (),
    kept_records: Collection[str] = (),
    stop: threading.Event | None = None,
    on_started: Callable[[str], None] | None = None,
    on_progress: OnProgress | None = None,
) -> Path:
    """`profile` (its records' files in `profile_folder`) run with `processing` on `workers`
    processes, in a new run folder of `runs_folder` (its profile's runs), the usual rules applied
    but to the settings the user and the steps set (`given`, their names), the records the user
    keeps though the cleaning left them out (`kept_records`) in its windows: its folder. It is
    checked against the profile before anything runs (check_line: ValueError, every problem a
    line). `on_started` is told the run's id once its run.json is written, before its work, and
    `on_progress` where it stands as that changes.

    A record or a window that fails does not stop the run: a failed record is left out of the
    windows (the run's exclusions). A line whose windows hold no shot raises RunError. The run is
    being computed while it runs (sigpipe's computing: read-only to PAC's pages), its run.json
    growing with it, its end None until its picks and its line are saved. It ends as sigpipe's
    line runner ends one: a run that fails keeps the windows that had finished, its run.json
    saying it failed and why (the traceback in its ERROR_LOG_FILE), and its error is raised; a
    run stopped (`stop` set) keeps them too, its run.json saying it was stopped, and raises
    Stopped; failed or stopped before any window succeeded, it is removed."""
    check_line(processing, profile)
    inputs = input_files(profile, profile_folder)  # as they are when the run starts
    check(stop)
    run_id, run_folder = new_run_folder(runs_folder)
    try:
        with computing(run_folder):
            _run(
                profile, profile_folder, inputs, processing, run_id, run_folder, workers, stop,
                given=given, kept_records=kept_records, on_started=on_started,
                on_progress=on_progress,
            )  # fmt: skip
    except Stopped as stopped:
        if stopped.kept is None:  # no window succeeded: nothing to keep
            shutil.rmtree(run_folder, ignore_errors=True)
        raise
    except RunFailed as failed:  # before any window succeeded: nothing to keep
        shutil.rmtree(run_folder, ignore_errors=True)
        raise failed.error from None
    return run_folder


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
    given: Collection[str],
    kept_records: Collection[str],
    on_started: Callable[[str], None] | None,
    on_progress: OnProgress | None,
) -> None:
    """The run's steps into `run_folder`, on `profile`'s files in `profile_folder` (`inputs`, as
    the run started). Its manifest grows as sigpipe's line runner's does: written as the run
    starts (`on_started` then told), as its records are done and as each window finishes, its end
    None until its line is saved (completed); a run stopped or failed says so, with the windows
    that had finished. `on_progress` is told each stage as it starts, and the units done of a
    stage that counts them as each finishes."""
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

    def clean(records_processing: LineProcessing, reach_m: float | None) -> tuple[Path, Cleaned]:
        """The line's records preprocessed with `records_processing` into the run, in place of any
        before, and cleaned: what they leave out, the run's exclusions."""
        nonlocal records, exclusions
        cleaned = clean_records(
            records_processing, profile, profile_folder, run_folder, workers,
            reach_m=reach_m, stop=stop,
        )  # fmt: skip
        records, exclusions = cleaned.records, cleaned.settled.exclusions
        manifest()
        return run_folder, cleaned

    try:
        manifest()
        if on_started is not None:
            on_started(run_id)
        prepared = prepare_records(
            processing, profile, clean, given=given, kept_records=kept_records, told=told
        )
        processing, exclusions = prepared.processing, prepared.exclusions
        windows = build_windows(profile, processing.windowing)
        if not windows:
            raise RunError(
                f"No window of {processing.windowing.receiver_count} receivers of profile "
                f"'{profile.name}' has a shot: widen windowing.min_distance_m and "
                "windowing.max_distance_m."
            )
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
        processing, outcomes = raise_grids(
            processing, profile, windows, outcomes, records, run_folder / RECORDS_FOLDER,
            run_folder, workers, exclusions, stop, given,
        )  # fmt: skip
        manifest()
        told("auto-picking mode 0 on every window")
        each_window(
            run_folder,
            {
                outcome.folder: partial(pick_window, run_folder / outcome.folder)
                for outcome in outcomes
                if outcome.status == "succeeded"
            },
            workers,
            stop,
        )
        told("saving the sections and figures")
        save_line_figures(run_folder, save_line(run_folder))
        manifest("completed")
    except Stopped:
        if not any(window.status == "succeeded" for window in outcomes):
            raise Stopped() from None  # no window of the run succeeded: nothing to keep
        raise Stopped(manifest("stopped")) from None
    except Exception as error:
        if not any(window.status == "succeeded" for window in outcomes):
            raise RunFailed(error, outcomes) from None  # nothing kept: the run removed (run_chosen)
        manifest("failed", write_error_log(error, run_folder))
        raise

"""Each shot's trigger and mute, as the workflow sets them (step 2's design): from its record as
the preset leaves it, measured by sigpipe (the run's scratch pass), its trigger where its first
breaks put the shot (its file's, unless they put it farther from it than sigpipe's limit), its
mute the least keeping KEPT_FRACTION of its energy over noise as an image weighs it (sigpipe's
energy_cone), tapered over a period of its usable band's low edge. A trigger or a mute the user
gave (a Shift, a Mute in the records' steps, which the presets leave out) is every shot's."""

import shutil
import threading
from pathlib import Path

import numpy as np
from sigpipe.algorithms.records.cone import energy_cone
from sigpipe.algorithms.records.processing.shifting import shift
from sigpipe.applications.line.folder import STREAM_FILE
from sigpipe.applications.line.manifest import RecordOutcome
from sigpipe.applications.line.measuring import record_reports
from sigpipe.applications.line.processing import LineProcessing, trigger_shift
from sigpipe.applications.line.runner import preprocess_records
from sigpipe.objects.acquisition.profile import Profile
from sigpipe.objects.measures.limits import SignalLimits
from sigpipe.objects.measures.report import SignalReport
from sigpipe.objects.records.stream import Stream
from sigpipe.pipelines.pipeline import Pipeline
from sigpipe.pipelines.steps.files import Plot, Save
from sigpipe.pipelines.steps.records import Mute, Shift

from paco.workflow.record import Choice

# The fraction of a record's energy over noise its mute keeps (energy_cone): on the tuning lines,
# line 27's error 0.47 to 0.34, none worse by more than 0.004; keeping 0.99 or 0.995, some were
# 0.005 to 0.007 worse (step 2's probes).
KEPT_FRACTION = 0.999
# The band a mute is fitted in: the record's usable band, at most MUTE_BAND_OCTAVES below its
# high edge. Lower, a period lasts so long that the energy's smoothing and the taper, a period of
# the band's low edge each, spread over the record; most tuning records' usable bands start lower,
# some at 0 Hz (step 2's probes).
MUTE_BAND_OCTAVES = 5
# Inside the run's folder while its shots are chosen: their records as the preset leaves them.
SHOTS_FOLDER = "shots"


def with_shots(
    processing: LineProcessing,
    profile: Profile,
    profile_folder: Path,
    run_folder: Path,
    workers: int,
    stop: threading.Event | None = None,
) -> tuple[LineProcessing, dict[str, tuple[Choice, ...]]]:
    """`processing` with each shot's own steps (shot_steps) and the choices made, by record: from
    each record of `profile` (its file in `profile_folder`) as the records' steps leave it before
    any trigger or mute, preprocessed and measured into <run_folder>/SHOTS_FOLDER on `workers`
    processes (no figure), removed once chosen; none where the records' steps shift and mute
    every record already (the user's trigger and mute: nothing to choose). `stop`, once set,
    stops them (Stopped, preprocess_records')."""
    if processing.records.first(Shift) is not None and processing.records.first(Mute) is not None:
        return processing, {}
    folder = run_folder / SHOTS_FOLDER
    scratch = processing.replace(records=processing.records.without(Plot, Shift, Mute))
    records = preprocess_records(scratch, profile, profile_folder, folder, workers, stop=stop)
    record_steps, choices = shot_steps(processing.records, profile, records, folder)
    shutil.rmtree(folder)
    return processing.replace(record_steps=record_steps), choices


def shot_steps(
    records_steps: Pipeline,
    profile: Profile,
    records: tuple[RecordOutcome, ...],
    folder: Path,
) -> tuple[dict[str, Pipeline], dict[str, tuple[Choice, ...]]]:
    """Each shot's own steps, by its record's file name, where they are not the records' steps
    `records_steps`, and the workflow's choices for it: those steps with its Shift first (its
    trigger, `trigger`) and its Mute before their first Save (`mute`, on its record moved by its
    trigger), from its record as they left it before any trigger or mute in run folder `folder`
    (`records`, measured there); none for a record that failed or was not measured. A Shift or a
    Mute of `records_steps` (the user's) is every shot's: no shot's own trigger, or mute."""
    shifting, muting = records_steps.first(Shift), records_steps.first(Mute)
    limits = SignalLimits()
    reports = record_reports(folder, records)
    # The shots whose first breaks put them more precisely than the limit: a line through them,
    # their scatter about it within the limit (sigpipe's max_trigger_scatter_s is looser: no line
    # past it).
    errors_s = {
        name: wave.trigger_error_s
        for name, report in reports.items()
        if (wave := report.direct_wave) is not None and wave.scatter_s <= limits.max_trigger_error_s
    }
    line_error_s = float(np.median(list(errors_s.values()))) if errors_s else None
    before = next(
        (i for i, step in enumerate(records_steps.steps) if isinstance(step, Save)),
        len(records_steps.steps),
    )
    steps: dict[str, Pipeline] = {}
    choices: dict[str, tuple[Choice, ...]] = {}
    for record in profile.records:
        outcome = next((done for done in records if done.name == record.name), None)
        if outcome is None or record.name not in reports:
            continue
        if shifting is None:
            trigger_s, why = trigger(
                record.trigger_time_s, errors_s.get(record.name), line_error_s, limits
            )
            own_shift: tuple[Shift, ...] = (Shift(trigger_time_s=trigger_s),)
            made = (Choice(setting="shift.trigger_time_s", value=f"{trigger_s:g}", why=why),)
        else:  # the user's trigger, every shot's
            trigger_s, own_shift, made = trigger_shift(records_steps, record), (), ()
        own_mute = None
        if muting is None:
            stream = Stream.load(folder / outcome.folder / STREAM_FILE)
            own_mute, muting_choices = mute(
                shift(stream, trigger_time_s=trigger_s), reports[record.name]
            )
            made = (*made, *muting_choices)
        own = records_steps.replace(
            steps=(
                *own_shift,
                *records_steps.steps[:before],
                *(() if own_mute is None else (own_mute,)),
                *records_steps.steps[before:],
            )
        )
        if own != records_steps:
            steps[record.name] = own
        choices[record.name] = made
    return steps, choices


def trigger(
    file_s: float | None,
    error_s: float | None,
    line_error_s: float | None,
    limits: SignalLimits,
) -> tuple[float, str]:
    """A shot's trigger (s, where its shot is on its record as recorded) and why, from its file's,
    `file_s` (None: its file gives none), and where its first breaks put the shot, `error_s` from
    it (from 0 where its file gives none; None: not measured, or not more precisely than
    `limits`' max_trigger_error_s): its file's unless they put the shot farther from it than that
    limit, else theirs. A shot not measured follows its line's measured shots, their median error
    `line_error_s` (None: none measured), as its own. Never before the record's start."""
    limit_ms = limits.max_trigger_error_s * 1_000
    if file_s is None:
        if error_s is not None:
            return max(0.0, error_s), "where its first breaks put the shot: its file gives none"
        if line_error_s is not None:
            why = "where its line's first breaks put its shots, their median: its file gives none"
            return max(0.0, line_error_s), f"{why}, its own not measured"
        return 0.0, "0 s: its file gives none, its line's first breaks not measured"
    if error_s is None and line_error_s is not None:
        error_s, whose = line_error_s, "its line's first breaks put its shots (their median)"
    else:
        whose = "its first breaks put the shot"
    if error_s is None:
        return file_s, "its file's: its line's first breaks not measured"
    found = f"{whose} {error_s * 1_000:+.0f} ms from it"
    if abs(error_s) <= limits.max_trigger_error_s:
        return file_s, f"its file's: {found}, within {limit_ms:g} ms"
    return max(0.0, file_s + error_s), f"moved from its file's: {found}, beyond {limit_ms:g} ms"


def mute(stream: Stream, report: SignalReport) -> tuple[Mute | None, tuple[Choice, ...]]:
    """A shot's mute and the choices it makes, on its record `stream` moved to its trigger, as
    measured (`report`): the least keeping KEPT_FRACTION of its energy over noise in its usable band
    (energy_cone; MUTE_BAND_OCTAVES of it at most), tapered over one period of that band's low
    edge; none without a band, nor where that mute would keep the whole record."""
    usable_hz = report.usable_band_hz
    if usable_hz is None:
        return None, (Choice(setting="muting", value="none", why="the record has no usable band"),)
    band_hz = (max(usable_hz[0], usable_hz[1] / 2**MUTE_BAND_OCTAVES), usable_hz[1])
    cone = energy_cone(stream, band_hz, KEPT_FRACTION)
    front, back = cone.max_velocity_m_per_s, cone.min_velocity_m_per_s
    if front is None and back is None:
        why = f"a mute keeping {KEPT_FRACTION:.1%} of its energy over noise would keep it whole"
        return None, (Choice(setting="muting", value="none", why=why),)
    low_hz = max(band_hz[0], stream.sampling_frequency_hz / stream.sample_count)
    muting = Mute(
        max_velocity_m_per_s=front,
        min_velocity_m_per_s=back,
        pulse_duration_s=None if back is None else cone.pulse_duration_s,
        taper_sample_count=round(stream.sampling_frequency_hz / low_hz),
    )
    choices: list[Choice] = []
    if front is not None:
        why = f"the latest front with {1 - KEPT_FRACTION:.1%} of the energy over noise before it at most"
        choices.append(Choice(setting="muting.max_velocity_m_per_s", value=f"{front:.4g}", why=why))
    if back is not None:
        why = f"the least time kept holding {KEPT_FRACTION:.1%} of the energy over noise"
        choices += [
            Choice(setting="muting.min_velocity_m_per_s", value=f"{back:.4g}", why=why),
            Choice(
                setting="muting.pulse_duration_s", value=f"{cone.pulse_duration_s:.4g}", why=why
            ),
        ]
    why = f"one period of the usable band's low edge ({low_hz:.3g} Hz)"
    taper = f"{muting.taper_sample_count}"
    return muting, (*choices, Choice(setting="muting.taper_sample_count", value=taper, why=why))

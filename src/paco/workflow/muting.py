"""The mute trial: whether a surface-wave mute makes better dispersion images, measured once the
line's window length is chosen, at that length (a mute changes the images, never the windows).

The cone comes from the shots' gathers (sigpipe's surface_wave_cone: the interquartile range of
the traces' envelope peaks, from the shot, and their median). Five candidates, from the least
cutting to the most, each on the same trial windows spread along the line, their records processed
with it, imaged, picked and judged by G3 as the length ladder does: no mute; the standard
80-1500 m/s mute G2 and G3 repair with; the cone widened by the square of WIDENING each side; the
cone widened by WIDENING; and the tight cone, the median peak velocity divided and multiplied by
WIDENING (strong refractions pull the peaks' fast quartile up; their median holds). The most
windows passing G3 wins, the tightest mute on a tie (the narrowest velocity window). Before it, the
line's trigger where the first breaks put the shots, when G1 finds them off by more than its limit:
a mute cuts around the shot. Each muted candidate's records judged by G1 as the line's are once a
mute is kept, so that the windows each counts are those the line will have. Active and
passive-active lines (a passive line has no muting); never a muting the user gave, which stays as
given."""

import math
import statistics
import threading
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Literal

import numpy as np
from sigpipe.algorithms.acquisition.windowing import build_windows
from sigpipe.algorithms.records.cone import peak_velocities_m_per_s, surface_wave_cone
from sigpipe.applications.line.folder import RECORDS_FOLDER
from sigpipe.applications.line.manifest import RecordOutcome
from sigpipe.applications.line.processing import (
    LineProcessing,
    ProcessingMode,
    read_record,
    shot_time,
)
from sigpipe.applications.line.runner import preprocess_records
from sigpipe.objects.acquisition.profile import Profile
from sigpipe.objects.acquisition.window import Exclusions
from sigpipe.objects.model import Model
from sigpipe.objects.records.cone import Cone
from sigpipe.pipelines.steps.files import Plot, Save
from sigpipe.pipelines.steps.records import Mute, Shift

from paco.workflow.g1_signal import mute_settings
from paco.workflow.gates import GateResult
from paco.workflow.record import TRIALS_FOLDER, Choice
from paco.workflow.settings import applied
from paco.workflow.trials import TRIAL_COUNT, trial_indices, try_windows

# Inside the run's TRIALS_FOLDER: each candidate's records and windows, <candidate>/.
MUTE_TRIALS_FOLDER = "mute"
# From the least cutting to the most: ties go to the earlier.
type Candidate = Literal["none", "standard", "wider", "cone", "tight"]
# G1 on a candidate's muted records (its trial folder, its processing, its records), as the line
# judges its records once a mute is kept: the traces and records it leaves out.
type Settle = Callable[[Path, LineProcessing, tuple[RecordOutcome, ...]], Exclusions]
# The records the cone is estimated from, spread along the line; the traces nearer the shot than
# this many receiver spacings left out of it, their envelope peaks in the near field.
CONE_RECORD_COUNT = 12
CONE_MIN_OFFSET_SPACINGS = 3.0
# The cone's interquartile range widened by this factor each side: the wave train's onset and tail
# around its peaks; the wider candidate by its square; the tight one, the median peak velocity
# divided and multiplied by it.
WIDENING = 1.5
# The standard mute's velocities, m/s: G2's and G3's.
STANDARD_MUTE_M_PER_S = (80.0, 1_500.0)
# The mute's width after its slow edge, s (the wave train's tail), and its taper, s.
MUTE_PULSE_DURATION_S = 0.05
MUTE_TAPER_S = 0.01


class MuteTrial(Model):
    """One candidate on the trial windows: its mute (None: no mute), G3's verdicts, and over the
    curves G3 passed, their median shortest and longest wavelengths, m."""

    candidate: Candidate
    mute: Mute | None
    verdicts: tuple[str, ...]
    passed_count: int
    flags: tuple[str, ...] = ()
    wavelength_band_m: tuple[float, float] | None = None


class MuteChoice(Model):
    """The trial's outcome: the candidate kept and its mute (None: no mute), the cone the gathers
    gave, the trigger every candidate ran with (None: the records' files'), the trial windows'
    length and xmids, every candidate's result, and the line's choice in words."""

    chosen: Candidate
    mute: Mute | None
    cone: Cone
    trigger_time_s: float | None
    window_receiver_count: int
    xmids_m: tuple[float, ...]
    trials: tuple[MuteTrial, ...]
    choice: Choice


def mutable(processing: LineProcessing) -> bool:
    """Whether `processing`'s line can be muted: its shots' records (active, passive-active)."""
    return processing.mode != ProcessingMode.PASSIVE


def estimate_cone(
    processing: LineProcessing, profile: Profile, profile_folder: Path
) -> Cone | None:
    """The surface waves' cone of CONE_RECORD_COUNT records spread along the line, from their
    gathers before any muting (each record's steps without its shift, mute and files); None when
    they give too few traces."""
    count = len(profile.records)
    picked = sorted(
        {round(float(index)) for index in np.linspace(0, count - 1, min(CONE_RECORD_COUNT, count))}
    )
    nearest_m = CONE_MIN_OFFSET_SPACINGS * profile.receiver_spacing_m
    velocities: list[np.ndarray] = []
    for index in picked:
        record = profile.records[index]
        steps = processing.steps_of(record.name)
        (stream,) = steps.without(Shift, Mute, Save, Plot).run(
            [read_record(profile_folder, profile, record)]
        )
        velocities.append(peak_velocities_m_per_s(stream, shot_time(steps, record), nearest_m))
    return surface_wave_cone(velocities)


def mute_candidates(cone: Cone, sampling_frequency_hz: float) -> dict[Candidate, Mute | None]:
    """Each candidate's mute, from the least cutting to the most: none, the standard, the wider
    cone, the cone, the tight cone."""

    def mute(min_m_per_s: float, max_m_per_s: float) -> Mute:
        return Mute(
            min_velocity_m_per_s=round(min_m_per_s, 1),
            max_velocity_m_per_s=round(max_m_per_s, 1),
            pulse_duration_s=MUTE_PULSE_DURATION_S,
            taper_sample_count=max(0, round(MUTE_TAPER_S * sampling_frequency_hz)),
        )

    low, median, high = (
        cone.min_velocity_m_per_s,
        cone.median_velocity_m_per_s,
        cone.max_velocity_m_per_s,
    )
    return {
        "none": None,
        "standard": mute(*STANDARD_MUTE_M_PER_S),
        "wider": mute(low / WIDENING**2, high * WIDENING**2),
        "cone": mute(low / WIDENING, high * WIDENING),
        "tight": mute(median / WIDENING, median * WIDENING),
    }


def choose_mute(
    processing: LineProcessing,
    profile: Profile,
    profile_folder: Path,
    run_folder: Path,
    cone: Cone,
    workers: int,
    *,
    exclusions: Exclusions | None = None,
    settle: Settle | None = None,
    trigger_time_s: float | None = None,
    stop: threading.Event | None = None,
) -> MuteChoice | None:
    """The mute trial on `profile`'s line, with `processing` (unmuted, at the line's window
    length) and the gathers' `cone`: without a mute, the traces and records G1 left out
    (`exclusions`) left out; with one, those G1 leaves out of its muted records (`settle`), the
    records it left out before staying out (without `settle`, `exclusions`); `trigger_time_s`, the
    line's trigger where the first breaks put the shots (line_trigger; None: each record's own),
    which each mute runs with. None when the line has no trial window."""
    window_receiver_count = processing.windowing.receiver_count
    trial = applied(processing, {"windowing.receiver_step": 1})
    windows = build_windows(profile, trial.windowing)
    if not windows:
        return None
    # The ladder's sample windows at the line's length.
    chosen = [windows[index] for index in trial_indices(len(windows), TRIAL_COUNT)]
    trials: list[MuteTrial] = []
    for candidate, mute in mute_candidates(cone, profile.sampling_frequency_hz).items():
        if stop is not None and stop.is_set():
            break
        # The trigger is the muting's: with a mute alone, the line's (each record's own when
        # None), unless the processing holds one already (the user's).
        shift = {} if trial.records.first(Shift) else {"Shift.trigger_time_s": trigger_time_s}
        tried_processing = (
            applied(trial, {**shift, **mute_settings(mute)}) if mute is not None else trial
        )
        folder = run_folder / TRIALS_FOLDER / MUTE_TRIALS_FOLDER / candidate
        records = preprocess_records(
            tried_processing, profile, profile_folder, folder, workers, stop=stop
        )
        # The records as G1 leaves them on the line with this mute: judged again once muted,
        # those it left out before staying out.
        judged = exclusions
        if settle is not None and mute is not None:
            judged = settle(folder, tried_processing, records)
            for name in exclusions.records if exclusions is not None else ():
                judged = judged.with_record(name)
        tried = try_windows(
            tried_processing,
            profile,
            chosen,
            records,
            folder / RECORDS_FOLDER,
            folder / "windows",
            workers,
            judged,
            stop=stop,
        )
        trials.append(
            MuteTrial(
                candidate=candidate,
                mute=mute,
                verdicts=tried.verdicts,
                passed_count=tried.passed_count,
                flags=tried.flags,
                wavelength_band_m=tried.wavelength_band_m,
            )
        )
    kept = kept_mute(trials)
    return MuteChoice(
        chosen=kept.candidate,
        mute=kept.mute,
        cone=cone,
        trigger_time_s=trigger_time_s,
        window_receiver_count=window_receiver_count,
        xmids_m=tuple(window.xmid_m for window in chosen),
        trials=tuple(trials),
        choice=Choice(
            setting="Mute",
            value=_value(kept.mute),
            why=_why(kept, trials, cone, window_receiver_count, profile.receiver_spacing_m),
        ),
    )


def kept_mute(trials: list[MuteTrial]) -> MuteTrial:
    """The candidate kept: the most trial windows passing G3, the tightest mute on a tie (the
    narrowest velocity window, its fastest velocity over its slowest; no mute the widest), the
    least cutting of those still tied."""

    def rank(trial: MuteTrial) -> tuple[int, float]:
        mute = trial.mute
        if mute is None or not mute.min_velocity_m_per_s or mute.max_velocity_m_per_s is None:
            return trial.passed_count, -math.inf
        return trial.passed_count, -mute.max_velocity_m_per_s / mute.min_velocity_m_per_s

    return max(trials, key=rank)


def line_trigger(
    results: Mapping[str, GateResult], triggers_s: Mapping[str, float | None], limit_s: float
) -> tuple[dict[str, float | None], tuple[str, ...]]:
    """The line's trigger before its mute trial, and its note: where the first breaks put the
    shots, the median over the records G1 judged (`results`, unmuted: their trigger error
    measured, not judged) of their file's trigger (`triggers_s`) and that error; none when the
    median error is within G1's `limit_s` (the files' triggers stay). Never before the records'
    start."""
    errors_s: list[float] = []
    shots_s: list[float] = []
    for name, result in results.items():
        measured = next(
            (one.value for one in result.measures if one.name == "trigger_error_s"), None
        )
        if measured is not None and math.isfinite(measured):
            errors_s.append(measured)
            shots_s.append((triggers_s.get(name) or 0.0) + measured)
    if not errors_s or abs(error_s := statistics.median(errors_s)) <= limit_s:
        return {}, ()
    trigger_s = round(max(statistics.median(shots_s), 0.0), 4)
    side = "before" if error_s < 0 else "after"
    return {"Shift.trigger_time_s": trigger_s}, (
        f"Shift.trigger_time_s {trigger_s:g} s: where the first breaks put the shots, "
        f"{abs(error_s) * 1_000:.0f} ms {side} their files' trigger (the median of the "
        f"{len(errors_s)} records G1 kept), set before the mute trial so that every mute cuts "
        "around the shot.",
    )


def _value(mute: Mute | None) -> str:
    """A mute as the line's choice writes it."""
    if mute is None:
        return "none"
    return f"{mute.min_velocity_m_per_s:g} to {mute.max_velocity_m_per_s:g} m/s"


def _named(trial: MuteTrial) -> str:
    names = {
        "standard": "the standard mute",
        "wider": "the wider cone",
        "cone": "the cone",
        "tight": "the tight cone",
    }
    if trial.mute is None:
        return "no mute"
    return f"{names[trial.candidate]} {_value(trial.mute)}"


def _why(
    kept: MuteTrial,
    trials: list[MuteTrial],
    cone: Cone,
    window_receiver_count: int,
    spacing_m: float,
) -> str:
    """The line's mute in words: what was kept and why, against the others."""
    none = trials[0]
    windows = (
        f"{len(kept.verdicts)} trial windows of {window_receiver_count} receivers "
        f"({(window_receiver_count - 1) * spacing_m:g} m)"
    )
    others = "; ".join(f"{_named(one)} {one.passed_count}" for one in trials if one is not kept)
    gathers = (
        f"the gathers' surface waves {cone.min_velocity_m_per_s:g} to "
        f"{cone.max_velocity_m_per_s:g} m/s, median {cone.median_velocity_m_per_s:g}"
    )
    if kept.mute is None:
        return (
            f"the mute trial ({gathers}): no mute, {none.passed_count} of {windows} passing G3, "
            f"kept; {others}."
        )
    return (
        f"the mute trial ({gathers}): {_named(kept)}, {kept.passed_count} of {windows} passing "
        f"G3, against {none.passed_count} without a mute; {others}."
    )

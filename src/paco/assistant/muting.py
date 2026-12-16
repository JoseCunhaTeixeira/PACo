"""The muting's settings, from the shots' gathers: the surface waves' cone (sigpipe's
surface_wave_cone: the interquartile range of the traces' envelope peaks, from the shot, and
their median), and the mutes a line's mute step offers, from the least cutting to the most: no
mute; the standard mute; the cone widened by the square of the choices' widening each side; the
cone widened by it; and the tight cone, the median peak velocity divided and multiplied by it
(strong refractions pull the peaks' fast quartile up; their median holds). And the line's
trigger, where the first breaks put the shots when G1 finds them off by more than its limit: a
mute cuts around the shot. Active and passive-active lines: a passive line has no muting."""

import math
import statistics
from collections.abc import Mapping
from pathlib import Path
from typing import Literal

import numpy as np
from sigpipe.algorithms.records.cone import peak_velocities_m_per_s, surface_wave_cone
from sigpipe.applications.line.processing import (
    LineProcessing,
    ProcessingMode,
    read_record,
    shot_time,
)
from sigpipe.objects.acquisition.profile import Profile
from sigpipe.objects.records.cone import Cone
from sigpipe.pipelines.steps.files import Plot, Save
from sigpipe.pipelines.steps.records import Mute, Shift

from paco.assistant.choices import choices
from paco.assistant.cleaning import GateResult

# From the least cutting to the most.
type Candidate = Literal["none", "standard", "wider", "cone", "tight"]
# The records the cone is estimated from, spread along the line; the traces nearer the shot than
# this many receiver spacings left out of it, their envelope peaks in the near field.
CONE_RECORD_COUNT = 12
CONE_MIN_OFFSET_SPACINGS = 3.0
# The mute's width after its slow edge, s (the wave train's tail), and its taper, s.
MUTE_PULSE_DURATION_S = 0.05
MUTE_TAPER_S = 0.01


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


def mute_candidates(
    cone: Cone | None, sampling_frequency_hz: float
) -> dict[Candidate, Mute | None]:
    """Each candidate's mute, from the least cutting to the most: none, the standard, the wider
    cone, the cone, the tight cone, as the choices say them (the standard's velocities, the cone's
    widening: its interquartile range widened so each side, the wave train's onset and tail around
    its peaks); without a `cone` (too few traces to read it), none and the standard."""

    def mute(min_m_per_s: float, max_m_per_s: float) -> Mute:
        return Mute(
            min_velocity_m_per_s=round(min_m_per_s, 1),
            max_velocity_m_per_s=round(max_m_per_s, 1),
            pulse_duration_s=MUTE_PULSE_DURATION_S,
            taper_sample_count=max(0, round(MUTE_TAPER_S * sampling_frequency_hz)),
        )

    chosen = choices()
    standard = mute(
        chosen.standard_mute_min_velocity_m_per_s, chosen.standard_mute_max_velocity_m_per_s
    )
    widening = chosen.mute_cone_widening
    if cone is None:
        return {"none": None, "standard": standard}
    low, median, high = (
        cone.min_velocity_m_per_s,
        cone.median_velocity_m_per_s,
        cone.max_velocity_m_per_s,
    )
    return {
        "none": None,
        "standard": standard,
        "wider": mute(low / widening**2, high * widening**2),
        "cone": mute(low / widening, high * widening),
        "tight": mute(median / widening, median * widening),
    }


def line_trigger(
    results: Mapping[str, GateResult], triggers_s: Mapping[str, float | None], limit_s: float
) -> tuple[dict[str, float | None], tuple[str, ...]]:
    """The line's trigger, which every mute runs with, and its note: where the first breaks put
    the shots, the median over the records G1 judged (`results`, unmuted: their trigger error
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
        f"{len(errors_s)} records G1 kept), so that every mute cuts around the shot.",
    )


def mute_settings(mute: Mute) -> dict[str, float | None]:
    """A mute's velocities, pulse and taper as flat settings (Mute.<field>)."""
    return {
        f"Mute.{name}": getattr(mute, name)
        for name in (
            "min_velocity_m_per_s",
            "max_velocity_m_per_s",
            "pulse_duration_s",
            "taper_sample_count",
        )
    }

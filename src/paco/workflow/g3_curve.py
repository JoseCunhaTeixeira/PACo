"""G3, the check of a picked curve: sigpipe's measures of mode 0's curve on its image, said in the
gates' language, and the curve's own rules: points under twice the receiver spacing flagged (the
picker follows its ridge as far as it holds, at either end), no jump onto another mode, no air
wave, the trend, enough points. A curve with too few points to invert, or none, is rejected once
no retry of its pick comes (unretried). Its asks of the picking are said, never applied: each
window is picked once."""

import math
from collections.abc import Sequence

import numpy as np
from pydantic import Field
from sigpipe.algorithms.measures.curve import jump_steps, measure_curve, slide_of
from sigpipe.algorithms.measures.pick import constant_wavelength_start, pick_samples, strong_band
from sigpipe.objects.acquisition.acquisition import known_acquisition
from sigpipe.objects.dispersion.dispersion import DispersionCurve, DispersionImage
from sigpipe.objects.dispersion.picking import Picking
from sigpipe.objects.measures.limits import CurveLimits, PickLimits
from sigpipe.objects.measures.report import Measure, PickMeasures

from paco.workflow.gates import Flag, GateResult, Keep, Kept, Override, Reject, verdict_of

GATE = "G3"
# The lowest relative coherence G3 suggests keeping more of a ridge with: points a tenth of their
# mode's typical coherence are noise, not the ridge.
COHERENCE_FLOOR = 0.1
# A frequency a hair off a tenth of a hertz, once in floating point, rounds onto it.
_ROUNDING_MARGIN_HZ = 1e-6
# The picking a curve's fixes start from when none is said: sigpipe's.
PICKING = Picking()


class CurveThresholds(CurveLimits):
    """G3's limits: sigpipe's CurveLimits (how a curve is measured, PAC's alike), and what its
    fixes use."""

    mute_min_velocity_m_per_s: float = Field(
        default=80.0, gt=0, description="m/s, the slowest wave the mute a retry asks keeps"
    )
    mute_max_velocity_m_per_s: float = Field(
        default=1_500.0, gt=0, description="m/s, the fastest wave the mute a retry asks keeps"
    )
    finest_wavelength_step_m: float = Field(
        default=0.1,
        gt=0,
        description="m, the finest wavelength step a curve is resampled at to keep its fewest "
        "points",
    )


def judge_curve(
    unit: str,
    image: DispersionImage,
    curve: DispersionCurve | None,
    thresholds: CurveThresholds,
    band_hz: tuple[float, float] | None = None,
    picking: Picking = PICKING,
    nearest_offset_m: float | None = None,
    mutable: bool = True,
    picked: DispersionCurve | None = None,
) -> GateResult:
    """G3's verdict on one window's mode 0 `curve`, with the band G2 found coherent when known
    (the band a fix narrows to), the picking the fixes start from, and the distance from the
    window's nearest shot to its receivers. `mutable`: whether a mute of the line's records is
    there to try (the line's trials); not (a window's own pick, a passive line, which has no
    muting), a flag only a mute would fix rejects. `picked`: the pick as made (the tracker's
    points before its curve was resampled, picked_mode_0), where known: the pick is judged on
    them, as the original judged its kept points; its curve's own measures on `curve`."""
    as_made = curve if picked is None else picked
    report = measure_curve(image, curve, thresholds, nearest_offset_m, as_made)
    pick = report.pick
    names = _pick_flags(pick, thresholds.pick_limits)
    band_hz = band_hz or pick.band_hz
    receivers = known_acquisition(image.acquisition).receivers
    length_m = abs(receivers[-1].x_m - receivers[0].x_m)
    samples = None if as_made is None else pick_samples(image, as_made)[1:]
    cut = _constant_wavelength_cut(samples, length_m)
    # Where the whole pick barely stands out or lies off its data, the band of it that does not.
    strong = (
        strong_band(
            image,
            as_made,
            thresholds.pick_limits.min_prominence,
            thresholds.pick_limits.min_on_data_fraction,
            picking.min_point_count,
        )
        if as_made is not None and {"prominence", "on_data"} & set(names)
        else None
    )
    flags = [_flag(name, pick, band_hz, thresholds, cut, mutable, strong) for name in names]
    trace_count = len(receivers)
    if curve is None or report.velocities_m_per_s is None:
        kept = Kept(band_hz=pick.band_hz, point_count=pick.point_count, trace_count=trace_count)
        return _result(unit, report.measures, flags, kept)

    # The picker follows its ridge as far as it holds, at either end: its points under twice the
    # spacing (the aliasing zone, where the ridge may be its alias) are flagged and kept, for G4
    # to judge; those past the window's reach are kept unflagged (sigpipe measures their
    # fraction).
    shortest_m, aliased = report.min_wavelength_m, report.aliased_fraction or 0.0
    if shortest_m and aliased > 0:
        flags.append(
            Flag(
                name="aliasing_zone",
                message=f"{100 * aliased:.0f} % of the points at wavelengths under "
                f"{shortest_m:g} m, twice the receiver spacing: the aliasing zone, where the "
                "ridge may be its alias.",
                stage="picking",
                action=Keep(note="points in the aliasing zone"),
                fixable=False,
            )
        )

    frequencies_hz = report.frequencies_hz
    velocities_m_per_s = report.velocities_m_per_s
    wavelengths_m = report.wavelengths_m
    assert frequencies_hz is not None and wavelengths_m is not None  # with the velocities
    point_count = int(velocities_m_per_s.size)
    if point_count < thresholds.min_point_count:
        flags.append(_too_few_points(samples, point_count, thresholds, picking))
    # However many its points, a narrow span resolves no layered model. Keeping more of the ridge
    # may widen it.
    ratio = report.wavelength_ratio
    if point_count and ratio is not None and ratio < thresholds.min_wavelength_ratio:
        flags.append(
            Flag(
                name="narrow_span",
                message=f"The curve spans wavelengths from {wavelengths_m.min():.1f} to "
                f"{wavelengths_m.max():.1f} m only: too narrow for a layered model. Keep more of "
                "the ridge.",
                stage="picking",
                action=Override(
                    stage="picking",
                    settings={"Picking.min_relative_coherence": _more_of_the_ridge(picking)},
                ),
            )
        )
    jump = report.largest_jump
    if jump is not None and jump > thresholds.max_jump:
        flags.append(
            _mode_jump(
                jump, frequencies_hz, velocities_m_per_s, picking, thresholds.min_point_count
            )
        )
    air = report.air_wave_fraction
    if air is not None and air > thresholds.max_air_wave_fraction:
        # No mute parts them: one just under the air wave's speed cuts a fraction of a
        # millisecond of it a metre, and every surface wave faster than it.
        low_m_per_s, high_m_per_s = thresholds.air_wave_band_m_per_s
        flags.append(
            Flag(
                name="air_wave",
                message=f"{100 * air:.0f} % of the points at {low_m_per_s:g} to "
                f"{high_m_per_s:g} m/s: the air wave, not the ground; no mute parts them.",
                stage="picking",
                action=Reject(reason="the air wave, not the ground"),
                fixable=False,
            )
        )
    # Normal dispersion: velocity rising with wavelength. The opposite is flagged, not rejected.
    trend = report.wavelength_trend_ratio
    if trend is not None and np.isfinite(trend) and trend < 0:
        flags.append(
            Flag(
                name="inverse_dispersion",
                message=f"Velocity falls with wavelength (rank correlation {trend:+.2f}): a "
                "stiff layer over a softer one, if the pick is right.",
                stage="picking",
                action=Keep(note="an inverse trend can be geology"),
            )
        )
    kept = Kept(
        band_hz=(float(frequencies_hz.min()), float(frequencies_hz.max()))
        if point_count
        else pick.band_hz,
        wavelength_band_m=(float(wavelengths_m.min()), float(wavelengths_m.max()))
        if point_count
        else None,
        point_count=point_count,
        trace_count=trace_count,
    )
    return _result(unit, report.measures, flags, kept)


# The flags of a curve the inversion cannot take, fewer points than its fewest or none, with the
# reason it is rejected once no retry of its pick comes.
_UNINVERTIBLE = {"too_few_points": "too few points to invert", "no_ridge": "no curve to invert"}


def unretried(result: GateResult) -> GateResult:
    """G3's `result` once no retry of its pick comes (each window is picked once): a curve with
    too few points to invert, or none, rejected; any other as it is."""
    if result.gate != GATE or result.verdict != "retry":
        return result
    if not any(flag.name in _UNINVERTIBLE for flag in result.flags):
        return result
    points = result.kept.point_count or 0
    said = {
        "too_few_points": f"{points} point{'s' if points != 1 else ''} in the curve, too few to "
        "invert.",
        "no_ridge": "No ridge kept above the noise floor, no curve to invert.",
    }
    flags = tuple(
        flag.replace(
            message=said[flag.name], action=Reject(reason=_UNINVERTIBLE[flag.name]), fixable=False
        )
        if flag.name in _UNINVERTIBLE
        else flag
        for flag in result.flags
    )
    return result.replace(verdict="reject", flags=flags)


def _pick_flags(pick: PickMeasures, limits: PickLimits) -> list[str]:
    """The flags of mode 0's pick from its measures: no ridge when they could not be made."""
    if (
        pick.sharpness is None
        or pick.prominence is None
        or pick.on_data_fraction is None
        or pick.constant_wavelength_fraction is None
    ):
        return ["no_ridge"]
    flags: list[str] = []
    if pick.sharpness < limits.min_sharpness:
        flags.append("sharpness")
    if pick.prominence < limits.min_prominence:
        flags.append("prominence")
    # Off its columns' brightest values and off any crest of theirs: competing ridges or noise. On
    # its own ridge's crest under a brighter one (mode 0 under a higher mode), no flag.
    on_a_ridge = (
        pick.on_ridge_fraction is not None and pick.on_ridge_fraction >= limits.min_on_data_fraction
    )
    if pick.on_data_fraction < limits.min_on_data_fraction and not on_a_ridge:
        flags.append("on_data")
    if pick.constant_wavelength_fraction > limits.max_constant_wavelength_fraction:
        flags.append("constant_wavelength")
    return flags


def _mode_jump(
    jump: float,
    frequencies_hz: np.ndarray,
    velocities_m_per_s: np.ndarray,
    picking: Picking,
    min_point_count: int,
) -> Flag:
    """The flag of a jump onto another mode: first cut the band where the largest steep step
    between points consecutive in frequency sits (after a jump the wavelengths interleave), or
    where a slide onto a faster mode, larger than any step, starts, the slower side below it kept
    (or where it ends, under `min_point_count` lying under it: the pick's low end off its ridge);
    once the band is cut, track with a narrower corridor."""
    order = np.argsort(frequencies_hz, kind="stable")
    sorted_hz, sorted_m_per_s = frequencies_hz[order], velocities_m_per_s[order]
    steps = jump_steps(sorted_hz, sorted_m_per_s)  # as the measure counts them
    at = int(np.argmax(steps))
    slid = slide_of(sorted_hz, sorted_m_per_s)
    sliding = slid is not None and slid.rise > float(steps[at])
    message = (
        f"A {100 * jump:.0f} % velocity step between neighbouring points: the pick jumped onto "
        "another mode."
    )
    if slid is not None and sliding:
        message = (
            f"A {100 * slid.rise:.0f} % rise of the velocity from {slid.start_frequency_hz:.1f} to "
            f"{slid.end_frequency_hz:.1f} Hz that does not come back: the pick slid onto a faster mode."
        )
    if picking.min_frequency_hz is None and picking.max_frequency_hz is None:
        where = "where it starts"
        if slid is not None and sliding:
            # The slower side below kept, mode 0's; unless too few points lie under its start to
            # make a curve: the pick's low end, off its ridge, climbing onto it.
            if int(np.sum(sorted_hz <= slid.start_frequency_hz)) < min_point_count:
                cut_hz, side, where = (
                    _up(slid.end_frequency_hz),
                    "min_frequency_hz",
                    "where it ends",
                )
            else:
                cut_hz, side = round(slid.start_frequency_hz, 1), "max_frequency_hz"
        else:
            cut_hz = round(float(sorted_hz[at] + sorted_hz[at + 1]) / 2, 1)
            side = "max_frequency_hz" if sorted_hz.size - at - 1 < at + 1 else "min_frequency_hz"
        return Flag(
            name="mode_jump",
            message=f"{message} Cut the band {where} ({side} {cut_hz:g} Hz).",
            stage="picking",
            action=Override(stage="picking", settings={f"Picking.{side}": cut_hz}),
        )
    return Flag(
        name="mode_jump",
        message=f"{message} Track with a narrower corridor.",
        stage="picking",
        action=Override(
            stage="picking", settings={"Picking.corridor": round(picking.corridor / 2, 3)}
        ),
    )


def _too_few_points(
    samples: tuple[np.ndarray, np.ndarray] | None,
    point_count: int,
    thresholds: CurveThresholds,
    picking: Picking,
) -> Flag:
    """Too few points: the ridge resampled finer when its wavelengths (`samples`: the curve
    sampled as a pick is) span enough for the fewest points at a step no finer than
    `finest_wavelength_step_m` (the resampling's grid starts and ends on whole steps: two more
    steps than points); else more of the ridge kept."""
    wavelengths_m = samples[1] / samples[0] if samples is not None else np.empty(0)
    span_m = float(wavelengths_m.max() - wavelengths_m.min()) if wavelengths_m.size else 0.0
    finest_m = thresholds.finest_wavelength_step_m
    step_m = math.floor(span_m / (thresholds.min_point_count + 1) / finest_m) * finest_m
    said = f"{point_count} point{'s' if point_count != 1 else ''} in the curve: too few"
    if finest_m <= step_m < picking.wavelength_step_m:
        step_m = round(step_m, 3)
        return Flag(
            name="too_few_points",
            message=f"{said}. The ridge spans {span_m:.2f} m of wavelength: resample it every "
            f"{step_m:g} m.",
            stage="picking",
            action=Override(stage="picking", settings={"Picking.wavelength_step_m": step_m}),
        )
    return Flag(
        name="too_few_points",
        message=f"{said}. Keep more of the ridge's points.",
        stage="picking",
        action=Override(
            stage="picking",
            settings={"Picking.min_relative_coherence": _more_of_the_ridge(picking)},
        ),
    )


def _more_of_the_ridge(picking: Picking) -> float:
    """The relative coherence that keeps more of the ridge's points: 0.6 of the pick's, never
    under COHERENCE_FLOOR, where the points kept are noise."""
    return round(max(COHERENCE_FLOOR, picking.min_relative_coherence * 0.6), 2)


def _constant_wavelength_cut(
    samples: tuple[np.ndarray, np.ndarray] | None, length_m: float
) -> float | None:
    """The longest wavelength to search, in window lengths, that leaves out the stretch where the
    pick (`samples`: sampled as a pick is) follows the edge of what the window resolves; None
    without such a stretch."""
    if samples is None or length_m <= 0 or samples[0].size < 2:
        return None
    start_m = constant_wavelength_start(*samples)
    return None if start_m is None else math.floor(start_m / length_m * 100) / 100


def _flag(
    name: str,
    pick: PickMeasures,
    band_hz: tuple[float, float] | None,
    thresholds: CurveThresholds,
    cut: float | None,
    mutable: bool,
    strong: tuple[float, float] | None,
) -> Flag:
    """The flag `name` raises; `strong`: the band of the pick that stands out on its data, where
    the whole does not (prominence, on_data), Hz."""
    match name:
        case "no_ridge":
            return Flag(
                name="no_ridge",
                message=f"No ridge kept above the noise floor ({pick.point_count} points): pick "
                "with a looser mode rule before giving up.",
                stage="picking",
                action=Override(stage="picking", settings={"Picking.min_mode_ratio": 1.2}),
            )
        case "sharpness":
            return Flag(
                name="sharpness",
                message=f"Peaks {pick.sharpness or 0.0:.2f} times as narrow as the window "
                "resolves: not a propagating wave at this window length.",
                stage="phase_shift",
                action=Reject(reason="peaks narrower than the window can resolve"),
                fixable=False,
            )
        case "prominence":
            said = (
                f"The ridge stands {pick.prominence or 0.0:.1f} times above the rest of the "
                "image: barely."
            )
            # A filter cannot change the image (the phase shift divides each trace's spectrum by
            # its own amplitude): a mute alone, the line's, on records not muted yet; a window's
            # own pick narrows to the band of it that stands out, if one does.
            if not mutable and strong is not None:
                return Flag(
                    name="prominence",
                    message=f"{said} From {_down(strong[0]):g} to {_up(strong[1]):g} Hz alone it "
                    "stands out on its data: pick there.",
                    stage="picking",
                    action=Override(stage="picking", settings=_band_cut(strong)),
                )
            if not mutable:
                return Flag(
                    name="prominence",
                    message=f"{said} A mute is the line's, made for every window (a passive line "
                    "has none): nothing to try on this one.",
                    stage="preprocessing",
                    action=Reject(reason="the ridge barely stands out"),
                    fixable=False,
                )
            return Flag(
                name="prominence",
                message=f"{said} Mute the line's records to their surface waves.",
                stage="preprocessing",
                action=Override(
                    stage="preprocessing",
                    settings={
                        "Mute.min_velocity_m_per_s": thresholds.mute_min_velocity_m_per_s,
                        "Mute.max_velocity_m_per_s": thresholds.mute_max_velocity_m_per_s,
                    },
                ),
            )
        case "on_data":
            said = (
                f"Only {100 * (pick.on_data_fraction or 0.0):.0f} % of the points sit on their "
                "frequency's brightest value: competing ridges."
            )
            # The image is the line's: the window's pick narrows to the band of it on its data,
            # or else to the coherent band.
            if strong is not None:
                return Flag(
                    name="on_data",
                    message=f"{said} Pick from {_down(strong[0]):g} to {_up(strong[1]):g} Hz "
                    "alone, where it stands out on its data.",
                    stage="picking",
                    action=Override(stage="picking", settings=_band_cut(strong)),
                )
            return Flag(
                name="on_data",
                message=f"{said} Pick in the coherent band alone.",
                stage="picking",
                action=Override(
                    stage="picking",
                    settings={
                        "Picking.min_frequency_hz": round(max(0.0, band_hz[0]), 1),
                        "Picking.max_frequency_hz": round(band_hz[1], 1),
                    }
                    if band_hz
                    else {},
                ),
            )
        case _:
            message = (
                f"{100 * (pick.constant_wavelength_fraction or 0.0):.0f} % of the points follow "
                "the edge of what the window resolves, not a dispersion curve"
            )
            if cut is None or cut <= 0:
                return Flag(
                    name="constant_wavelength",
                    message=f"{message}, away from its long wavelengths: no cut removes them.",
                    stage="picking",
                    action=Keep(note="not at the long wavelengths: a cut would not remove it"),
                )
            return Flag(
                name="constant_wavelength",
                message=f"{message}: cut the long wavelengths where it starts, {cut:g} window "
                "lengths.",
                stage="picking",
                action=Override(
                    stage="picking", settings={"Picking.max_wavelength_in_window_lengths": cut}
                ),
            )


def _band_cut(band_hz: tuple[float, float]) -> dict[str, float | None]:
    """The search bounds that keep `band_hz`'s columns, to a tenth of a hertz."""
    return {
        "Picking.min_frequency_hz": _down(band_hz[0]),
        "Picking.max_frequency_hz": _up(band_hz[1]),
    }


def _down(frequency_hz: float) -> float:
    return math.floor((frequency_hz + _ROUNDING_MARGIN_HZ) * 10) / 10


def _up(frequency_hz: float) -> float:
    return math.ceil((frequency_hz - _ROUNDING_MARGIN_HZ) * 10) / 10


def _result(
    unit: str, measures: Sequence[Measure], flags: Sequence[Flag], kept: Kept
) -> GateResult:
    return GateResult(
        gate=GATE,
        unit=unit,
        verdict=verdict_of(flags),
        measures=tuple(measures),
        flags=tuple(flags),
        kept=kept,
    )

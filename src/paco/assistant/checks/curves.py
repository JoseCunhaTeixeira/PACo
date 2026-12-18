"""Each window's curve of mode 0 checked as the original's G3 checked a pick (PACo e972a64,
qc/g3_curve.py and docs/gates/G3.md), on the measures sigpipe saved beside it (its CurveReport,
read by name, and its image's ImageReport): what each check finds, a mark, a note or a refusal,
and the re-pick it asks, the Auto-pick's tracker with other Picking settings (pick_window),
judged again within the retries' bounds (retries)."""

import math
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
from sigpipe.algorithms.dispersion.resolution import max_resolvable_wavelength
from sigpipe.algorithms.measures.curve import jump_steps, slide_of
from sigpipe.algorithms.measures.pick import constant_wavelength_start, strong_band
from sigpipe.applications.line.folder import IMAGE_FILE, load_image
from sigpipe.applications.line.picking import CURVES_FILE, load_curves
from sigpipe.objects.dispersion.dispersion import DispersionCurve, DispersionImage
from sigpipe.objects.dispersion.picking import (
    FINEST_STEP_FRACTION,
    REACHED_WAVELENGTH_IN_WINDOW_LENGTHS,
    Picking,
)
from sigpipe.objects.measures.limits import CurveLimits
from sigpipe.objects.measures.report import (
    CurveReport,
    ImageReport,
    Measure,
    Report,
    number_text,
    report_path,
    reported,
)

from paco.assistant.checks.retries import Judgement, allowed, merged, same_setting
from paco.assistant.picking import pick_window
from paco.assistant.record import NOTES, Mark, Retry, Verdict, WindowCheck

# The lowest relative coherence a re-pick keeps more of the ridge with: points a tenth of their
# mode's typical coherence are noise, not the ridge.
COHERENCE_FLOOR = 0.1
# More of the ridge: the relative coherence this fraction of the pick's.
MORE_OF_THE_RIDGE_FRACTION = 0.6
# The looser mode rule a re-pick finds a faint mode with (Picking.min_mode_ratio).
LOOSER_MODE_RATIO = 1.2
# A window's re-picks: at most so many a check asks, and in all.
CURVE_RETRIES_PER_CHECK = 2
CURVE_RETRIES = 2
# The checks refusing a window, left out of the inversion unless the user takes it back: the air
# wave at once, too few points or no curve once no re-pick comes, a faint ridge standing out
# nowhere (its prominence under its limit; one standing out somewhere is re-picked there). Sharpness
# (not_a_wave) only marks.
REFUSING = frozenset({"air_wave", "too_few_points", "no_curve", "faint_ridge"})
# Two frequencies within this of each other are one, Hz; a frequency within this of a tenth of a
# Hz, in tenths, is on it.
FREQUENCY_MARGIN_HZ = 1e-6
TENTH_MARGIN = 1e-6


def judge_curve(
    image: DispersionImage,
    curve: DispersionCurve | None,
    report: CurveReport | None,
    image_report: ImageReport | None,
    picking: Picking,
    window_length_m: float | None,
    refusing: frozenset[str] = REFUSING,
) -> Judgement:
    """`curve`, mode 0's on `image` as picked with `picking` (None: none picked), judged as G3
    judged a pick, on its `report` (None: none saved, judged as no curve) and its image's
    (`image_report`; None: none): what each check finds, and the re-pick it asks
    (`window_length_m`: the window's length along the ground, where the edge of what it resolves
    is cut; None: not known). A check in `refusing` refuses the window where it finds what it
    checks: no_curve and too_few_points once no re-pick comes."""
    if curve is None or report is None:
        mark = Mark(check="no_curve", said="No curve picked.", refuses="no_curve" in refusing)
        return Judgement(
            marks=(mark,), retries=(Retry(checks=("no_curve",), settings=_looser(picking)),)
        )
    measures = {one.name: one for one in report.measures}
    failed = {name for name, one in measures.items() if not one.passed}
    frequencies_hz, velocities_m_per_s = _points(report)
    _, min_point_count = _measured(measures, "curve_points")
    # Where the whole pick barely stands out or lies off its data, the band of it that does not.
    strong = (
        strong_band(
            image,
            curve,
            _measured(measures, "prominence")[1],
            _measured(measures, "on_data_fraction")[1],
            picking.min_point_count,
        )
        if {"prominence", "on_data_fraction"} & failed
        else None
    )
    found: list[tuple[Mark, dict[str, float] | None]] = []
    if "sharpness" in failed:
        value, limit = _measured(measures, "sharpness")
        said = f"Sharpness {number_text(value)}, under {number_text(limit)}: maybe not a wave."
        found.append((Mark(check="not_a_wave", said=said, refuses="not_a_wave" in refusing), None))
    if "prominence" in failed:
        value, limit = _measured(measures, "prominence")
        said = f"Prominence {number_text(value)}, under {number_text(limit)}: a faint ridge."
        refuses = strong is None and "faint_ridge" in refusing
        found.append(
            (
                Mark(check="faint_ridge", said=said, refuses=refuses),
                _band_cut(strong) if strong else None,
            )
        )
    if "on_data_fraction" in failed:
        value, limit = _measured(measures, "on_data_fraction")
        said = f"{percent_text(value)} of its points on the data, under {percent_text(limit)}."
        found.append((Mark(check="off_the_data", said=said), _on_the_data(strong, image_report)))
    if "constant_wavelength_fraction" in failed:
        value, limit = _measured(measures, "constant_wavelength_fraction")
        said = (
            f"{percent_text(value)} of its points at the edge of what the window resolves, over "
            f"{percent_text(limit)}."
        )
        cut = _constant_wavelength_cut(frequencies_hz, velocities_m_per_s, window_length_m)
        settings = None if cut is None else {"max_wavelength_in_window_lengths": cut}
        found.append((Mark(check="edge_of_resolution", said=said), settings))
    if "aliased_fraction" in failed:
        value, _ = _measured(measures, "aliased_fraction")
        said = (
            f"{percent_text(value)} of its wavelength range under twice the receiver spacing: "
            "maybe aliased."
        )
        found.append((Mark(check="aliasing_zone", said=said), None))
    if report.beyond_reach_fraction is not None and report.beyond_reach_fraction > 0:
        said = (
            f"{percent_text(report.beyond_reach_fraction)} of its wavelength range beyond "
            f"{REACHED_WAVELENGTH_IN_WINDOW_LENGTHS:g} window lengths."
        )
        found.append((Mark(check="beyond_reach", said=said), None))
    few = next((name for name in ("curve_points", "point_count") if name in failed), None)
    if few is not None:
        value, limit = _measured(measures, few)
        said = f"{value:_g} points, {limit:_g} at least."
        refuses = "too_few_points" in refusing
        found.append(
            (
                Mark(check="too_few_points", said=said, refuses=refuses),
                _more_points(report, picking, min_point_count),
            )
        )
    if "wavelength_ratio" in failed:
        value, limit = _measured(measures, "wavelength_ratio")
        said = (
            f"Its longest wavelength {number_text(value)} times its shortest, "
            f"{number_text(limit)} at least: too narrow a span."
        )
        settings = {"min_relative_coherence": _more_of_the_ridge(picking)}
        found.append((Mark(check="narrow_span", said=said), settings))
    if "max_jump" in failed:
        value, _ = _measured(measures, "max_jump")
        said, settings = _mode_jump(
            value, frequencies_hz, velocities_m_per_s, picking, int(min_point_count)
        )
        found.append((Mark(check="mode_jump", said=said), settings))
    if "air_wave_fraction" in failed:
        value, _ = _measured(measures, "air_wave_fraction")
        low_m_per_s, high_m_per_s = CurveLimits().air_wave_band_m_per_s
        said = (
            f"{percent_text(value)} of its wavelength range at {low_m_per_s:g}-{high_m_per_s:g} "
            "m/s: the air wave."
        )
        found.append((Mark(check="air_wave", said=said, refuses="air_wave" in refusing), None))
    if "trend" in failed:
        said = (
            "Its velocity falls with wavelength: a stiff layer over a softer one, or a wrong pick."
        )
        found.append((Mark(check="inverse_dispersion", said=said), None))
    return Judgement(
        marks=tuple(mark for mark, _ in found),
        retries=tuple(
            Retry(checks=(mark.check,), settings=settings) for mark, settings in found if settings
        ),
    )


def check_window(
    folder: Path,
    picking: Picking,
    given: frozenset[str],
    refusing: frozenset[str] = REFUSING,
    done: Sequence[Retry] = (),
) -> WindowCheck:
    """The curve of mode 0 in window folder `folder`, picked with `picking`, judged
    (judge_curve) and re-picked while its judgement asks retries allowed (retries.allowed:
    CURVE_RETRIES_PER_CHECK for a check and CURVE_RETRIES in all, those `done` already counted;
    none changing a Picking field in `given`, the user's), those asked together: each re-pick
    saved in place of the curve (none found: the curve removed), then judged again. A refusal no
    re-pick answers ends it, as G3's rejection did. Its verdict (verdict_of), its marks, a retry
    held back marking it (held_back), and its retries, `done`'s first."""
    image = load_image(folder)
    image_report = _saved(folder / IMAGE_FILE, ImageReport)
    window_length_m = max_resolvable_wavelength(image.acquisition)
    retries = list(done)
    while True:
        curve = next((one for one in load_curves(folder) if one.mode == 0), None)
        report = _saved(folder / CURVES_FILE, CurveReport)
        judgement = judge_curve(
            image, curve, report, image_report, picking, window_length_m, refusing
        )
        answers = [
            (
                retry,
                allowed(
                    retry,
                    retries,
                    given,
                    CURVE_RETRIES_PER_CHECK,
                    CURVE_RETRIES,
                    {name: getattr(picking, name) for name in retry.settings},
                ),
            )
            for retry in judgement.retries
        ]
        tried = [retry for retry, answer in answers if answer == "try"]
        settled = any(
            mark.refuses and not any(mark.check in retry.checks for retry in judgement.retries)
            for mark in judgement.marks
        )
        if settled or not tried:
            held = [_held_back(retry, given) for retry, answer in answers if answer == "given"]
            marks = (*judgement.marks, *held)
            return WindowCheck(verdict=verdict_of(marks), marks=marks, retries=tuple(retries))
        attempt = Retry(
            checks=tuple(check for retry in tried for check in retry.checks),
            settings=merged(tried),
        )
        picking = picking.replace(**attempt.settings)
        retries.append(attempt)
        pick_window(folder, picking)


def verdict_of(marks: Sequence[Mark]) -> Verdict:
    """Refused where a mark refuses; marked where any mark but a note stands; else passed."""
    if any(mark.refuses for mark in marks):
        return "refused"
    return "marked" if any(mark.check not in NOTES for mark in marks) else "passed"


def _held_back(retry: Retry, given: frozenset[str]) -> Mark:
    """The mark of `retry`, held back: it changes settings the user gave (`given`)."""
    names = ", ".join(name for name in retry.settings if name in given)
    return Mark(check="held_back", said=f"Its re-pick would change your {names}: not tried.")


def _mode_jump(
    jump: float,
    frequencies_hz: np.ndarray,
    velocities_m_per_s: np.ndarray,
    picking: Picking,
    min_point_count: int,
) -> tuple[str, dict[str, float]]:
    """What a jump onto another mode (`jump`, its measure) says, and its re-pick, as G3's, on
    the curve's points in frequency order: the band cut where the largest steep step between
    neighbours sits, the side with fewer points going; or where a slide onto a faster mode,
    larger than any step, starts, the slower side below kept (or where it ends, under
    `min_point_count` points lying below its start: the pick's low end, off its ridge, climbing
    onto it). Once the band is cut, a corridor half as wide."""
    steps = jump_steps(frequencies_hz, velocities_m_per_s)
    at = int(np.argmax(steps))
    slid = slide_of(frequencies_hz, velocities_m_per_s)
    if slid is not None and slid.rise > float(steps[at]):
        start_hz, end_hz = number_text(slid.start_frequency_hz), number_text(slid.end_frequency_hz)
        said = (
            f"Its velocity rises {percent_text(slid.rise)} from {start_hz} to {end_hz} Hz and "
            "stays: a slide onto a faster mode."
        )
        below = int(np.sum(frequencies_hz <= slid.start_frequency_hz + FREQUENCY_MARGIN_HZ))
        cut = (
            {"min_frequency_hz": _up(slid.end_frequency_hz)}
            if below < min_point_count
            else {"max_frequency_hz": round(slid.start_frequency_hz, 1)}
        )
    else:
        said = f"A {percent_text(jump)} velocity step: a jump onto another mode."
        middle_hz = round(float(frequencies_hz[at] + frequencies_hz[at + 1]) / 2, 1)
        above = frequencies_hz.size - at - 1
        cut = {"max_frequency_hz" if above < at + 1 else "min_frequency_hz": middle_hz}
    if picking.min_frequency_hz is None and picking.max_frequency_hz is None:
        return said, cut
    return said, {"corridor": round(picking.corridor / 2, 3)}


def _more_points(report: CurveReport, picking: Picking, min_point_count: float) -> dict[str, float]:
    """The re-pick that gives a curve with too few points more, as G3's: resampled finer, at the
    largest fraction, a whole number of FINEST_STEP_FRACTION, at which its wavelengths' span
    holds `min_point_count` points (the resampling's grid starts and ends on whole steps: a step
    more than points), where that is below the picking's; else a looser mode rule, or more of
    the ridge (_looser)."""
    wavelengths_m = report.wavelengths_m
    if wavelengths_m is None or wavelengths_m.size < 2:
        return _looser(picking)
    # The span holds log(longest / shortest) / log(1 + fraction) steps: min_point_count + 1.
    ratio = float(np.max(wavelengths_m) / np.min(wavelengths_m))
    largest = ratio ** (1 / (min_point_count + 1)) - 1
    count = math.floor(largest / FINEST_STEP_FRACTION)
    fraction = round(count * FINEST_STEP_FRACTION, 6)
    finer = fraction < picking.wavelength_step_fraction and not same_setting(
        fraction, picking.wavelength_step_fraction
    )
    if count >= 1 and finer:
        return {"wavelength_step_fraction": fraction}
    return _looser(picking)


def _looser(picking: Picking) -> dict[str, float]:
    """A looser mode rule (LOOSER_MODE_RATIO), where `picking`'s is stricter; else more of the
    ridge."""
    stricter = picking.min_mode_ratio > LOOSER_MODE_RATIO and not same_setting(
        picking.min_mode_ratio, LOOSER_MODE_RATIO
    )
    if stricter:
        return {"min_mode_ratio": LOOSER_MODE_RATIO}
    return {"min_relative_coherence": _more_of_the_ridge(picking)}


def _more_of_the_ridge(picking: Picking) -> float:
    """The relative coherence that keeps more of the ridge's points: MORE_OF_THE_RIDGE_FRACTION
    of `picking`'s, to the hundredth, never under COHERENCE_FLOOR (there, `picking`'s own: a
    change already tried)."""
    return round(
        max(COHERENCE_FLOOR, picking.min_relative_coherence * MORE_OF_THE_RIDGE_FRACTION), 2
    )


def _on_the_data(
    strong: tuple[float, float] | None, image_report: ImageReport | None
) -> dict[str, float] | None:
    """The band a pick off its data is re-picked in, as G3's: where it stands out on its data
    (`strong`), else the image's coherent band; None without either."""
    if strong is not None:
        return _band_cut(strong)
    if image_report is None or image_report.coherent_band_hz is None:
        return None
    low_hz, high_hz = image_report.coherent_band_hz
    return {"min_frequency_hz": round(max(0.0, low_hz), 1), "max_frequency_hz": round(high_hz, 1)}


def _constant_wavelength_cut(
    frequencies_hz: np.ndarray, velocities_m_per_s: np.ndarray, window_length_m: float | None
) -> float | None:
    """The longest wavelength to search, in window lengths (to the hundredth, down), that leaves
    out the stretch at the curve's long wavelengths following the edge of what the window
    resolves; None without one, or the window's length."""
    if window_length_m is None or window_length_m <= 0 or frequencies_hz.size < 2:
        return None
    start_m = constant_wavelength_start(frequencies_hz, velocities_m_per_s)
    if start_m is None:
        return None
    cut = math.floor(start_m / window_length_m * 100) / 100
    return cut if cut > 0 else None


def _band_cut(band_hz: tuple[float, float]) -> dict[str, float]:
    """The search bounds keeping `band_hz`'s columns, to a tenth of a Hz."""
    return {"min_frequency_hz": _down(band_hz[0]), "max_frequency_hz": _up(band_hz[1])}


def _down(frequency_hz: float) -> float:
    return math.floor(frequency_hz * 10 + TENTH_MARGIN) / 10


def _up(frequency_hz: float) -> float:
    return math.ceil(frequency_hz * 10 - TENTH_MARGIN) / 10


def _points(report: CurveReport) -> tuple[np.ndarray, np.ndarray]:
    """The points of `report`'s curve in frequency order: their frequencies (Hz) and velocities
    (m/s); none without a curve."""
    if report.frequencies_hz is None or report.velocities_m_per_s is None:
        return np.array([]), np.array([])
    order = np.argsort(report.frequencies_hz, kind="stable")
    return report.frequencies_hz[order], report.velocities_m_per_s[order]


def _measured(measures: Mapping[str, Measure], name: str) -> tuple[float, float]:
    """The value of the judged measure `name` and its limit. ValueError for one without them (a
    value not measured, a measure reported only): never failed."""
    measure = measures[name]
    if measure.value is None or measure.threshold is None:
        raise ValueError(f"The measure {name} holds no value or no limit.")
    return measure.value, measure.threshold


def percent_text(fraction: float) -> str:
    """A fraction as the checks' marks say it, in whole percents: never 0 % nor 100 % for a
    fraction that is neither."""
    percent = 100 * fraction
    if 0 < percent < 0.5:
        return "under 1 %"
    if 99.5 <= percent < 100:
        return "over 99 %"
    return f"{percent:.0f} %"


def _saved[R: Report](unit: Path, kind: type[R]) -> R | None:
    """The report of the unit in file `unit`, of `kind`, where it holds one as new as itself."""
    return kind.load(report_path(unit)) if reported(unit) else None

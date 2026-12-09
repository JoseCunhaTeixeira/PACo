"""The scores every step of the project is judged by on the synthetic library, each against the
line's truth (paco.synthetic.truth.LineTruth): mode 0 (`mode_0_score`, `windows_within_5`), the
window length (`length_ratio`), the image's band and grid (`band_kept`, `grid_kept`) and the
inversion's Vs (`shear_velocity_score`).

What they share:
- A share or a median of nothing is NaN, not a 0 or a 1: a true mode 0 with no frequency has none
  for a band to hold. A caller averaging scores over lines leaves the NaN out (np.nanmean).
- The points where a curve is not finite (mode 0 where the image holds no energy; the truth where
  the ground's mode 0 is not found, which is drawn to exist on the families' GRID_FREQUENCIES_HZ
  and searched for elsewhere) are left out of the mode 0 error, which then says nothing of the
  points a curve skips: `Mode0Score.covered`, the share of the truth's finite points the curve
  holds, counts them against it.
- The truth's mode 0 is computed at the frequencies asked (`LineTruth.mode_0_under`), read between
  the half hertz of GRID_FREQUENCIES_HZ it holds: where mode 0 changes faster than that (two
  modes nearly meeting, on a stiff crust), a ridge leaves the truth between them, over a little of
  the band, on a few lines.
- Two errors within ERROR_MARGIN are one: "within 5 %" is |error| <= 0.05 + ERROR_MARGIN, so that
  an error of exactly 5 % is within 5 % though floats round it up (1.05 * v / v - 1 is
  0.05000000000000004), and a ratio of errors (error_ratio) is 1 for two errors one to the
  floats' rounding.
"""

import math
from collections.abc import Mapping, Sequence

import numpy as np
from sigpipe.objects.grounds.velocity_model import VelocityModel
from sigpipe.objects.model import Model

from paco.synthetic.truth import LineTruth
from paco.workflow.images import WindowImage

# Two errors (shares, or |vs / true - 1|) this close are one: far over the floats' rounding of an
# error or of a mean of them (1e-16), far under the least error a score tells apart (a frequency
# of the hundred or so a window is read at).
ERROR_MARGIN = 1e-9
# The error "within 5 %" allows: 5 %, and the rounding of floats.
WITHIN_5 = 0.05 + ERROR_MARGIN


class Mode0Score(Model):
    """A mode 0 curve's scores (NaN: nothing to score): `median_error`, the median of
    |vs / true - 1| over the points both curves hold, `within_5`, the share of those within 5 %,
    and `covered`, the share of the truth's finite points at which the curve is finite. The error
    and its share are blind to the points the curve skips: `covered` counts them against it."""

    median_error: float
    within_5: float
    covered: float


def mode_0_score(
    frequencies_hz: np.ndarray, velocities_m_per_s: np.ndarray, true_velocities_m_per_s: np.ndarray
) -> Mode0Score:
    """The scores of the mode 0 curve `velocities_m_per_s` against the true mode 0
    `true_velocities_m_per_s`, both at `frequencies_hz`: the median of |velocity / true - 1| and
    the share of the points within 5 %, over the points where both curves are finite (a NaN or
    infinite pick is no pick: mode 0 is not picked where the image holds no energy; the truth has
    none where the ground's mode 0 is not found), and `covered`, the share of the truth's finite
    points at which the curve is finite.

    The error says nothing of the points the curve skips: one picked at 3 of 46 frequencies, all
    right, has a median error of 0, all its points within 5 %, and is covered at 3/46. A step that
    must not reward skipping reads `covered` beside the error. A NaN in the truth is no point to
    cover. With no point of both curves, the error and its share are NaN; with no finite truth
    point, `covered` is NaN too. ValueError on curves that are not one shape."""
    frequencies_hz, velocities_m_per_s, true_velocities_m_per_s = (
        np.asarray(values)
        for values in (frequencies_hz, velocities_m_per_s, true_velocities_m_per_s)
    )
    if not frequencies_hz.shape == velocities_m_per_s.shape == true_velocities_m_per_s.shape:
        raise ValueError(
            "frequencies_hz, velocities_m_per_s and true_velocities_m_per_s must be one shape, "
            f"got shapes {frequencies_hz.shape}, {velocities_m_per_s.shape} and "
            f"{true_velocities_m_per_s.shape}"
        )
    known = np.isfinite(true_velocities_m_per_s)
    covered = float(np.mean(np.isfinite(velocities_m_per_s[known]))) if known.any() else math.nan
    scored = np.isfinite(velocities_m_per_s) & known
    if not scored.any():
        return Mode0Score(median_error=math.nan, within_5=math.nan, covered=covered)
    error = np.abs(velocities_m_per_s[scored] / true_velocities_m_per_s[scored] - 1)
    return Mode0Score(
        median_error=float(np.median(error)),
        within_5=float(np.mean(error <= WITHIN_5)),
        covered=covered,
    )


def windows_within_5(scores: Sequence[Mode0Score]) -> float:
    """The share of a line's windows (their `mode_0_score`s) whose median mode 0 error is within 5
    %. A window is within 5 % by the points its curve holds, however few: one picked at 3 of 46
    frequencies, all right, is within 5 %, and its `covered` says how little of the truth it covers,
    to be read beside this share. A window with no median error (NaN: nothing of its curve to score)
    is not within 5 %: a window nothing was picked in is a miss, not a window left out. NaN for no
    window."""
    if not scores:
        return math.nan
    return sum(score.median_error <= WITHIN_5 for score in scores) / len(scores)


def mode_0_change(
    truth: LineTruth,
    receiver_x_m: np.ndarray,
    window_receiver_count: int,
    frequency_hz: float = 15.0,
) -> float:
    """How much the true mode 0 at `frequency_hz` changes along a line: the largest over the
    smallest of its values under the windows of `window_receiver_count` receivers (`receiver_x_m`,
    in their order) one receiver apart. NaN where it is missing under every window, or where no
    window fits."""
    x_m = np.asarray(receiver_x_m)
    frequencies_hz = np.array([frequency_hz])
    under = np.array(
        [
            truth.mode_0_under(
                float(x_m[i]), float(x_m[i + window_receiver_count - 1]), frequencies_hz
            )[0]
            for i in range(x_m.size - window_receiver_count + 1)
        ]
    )
    found = under[np.isfinite(under)]
    return float(found.max() / found.min()) if found.size else math.nan


# A peak of an image lies within this share of the true mode 0 to be the truth's.
RIDGE_WITHIN = 0.05


def ridge_error(
    image: WindowImage | None, true_velocities_m_per_s: np.ndarray, frequencies_hz: np.ndarray
) -> float:
    """The yardstick's error of `image` against the true mode 0 `true_velocities_m_per_s` at
    `frequencies_hz`. At each frequency the truth holds, the image is read there alone (its row at
    the nearest of its frequencies, nothing tracked from one frequency to the next): its slowest
    interior peak along velocity above its noise floor, a person's mode 0 there. The error is 1
    minus the share of those frequencies where that peak lies within RIDGE_WITHIN of the truth: a
    frequency outside the image's band, or with no peak above the floor, counts against it. It
    shares nothing with the workflow's reading (paco.workflow.reading). 1 for no image; NaN where
    the truth holds no finite frequency."""
    true_velocities_m_per_s = np.asarray(true_velocities_m_per_s)
    frequencies_hz = np.asarray(frequencies_hz)
    held = np.isfinite(true_velocities_m_per_s)
    if not held.any():
        return math.nan
    if image is None:
        return 1.0
    energies = image.energies
    peak = (
        (energies[:, 1:-1] > energies[:, :-2])
        & (energies[:, 1:-1] >= energies[:, 2:])
        & (energies[:, 1:-1] > image.noise_floor)
    )
    slowest_m_per_s = np.where(
        peak.any(axis=1), image.velocities_m_per_s[peak.argmax(axis=1) + 1], np.nan
    )
    asked_hz, true_there_m_per_s = frequencies_hz[held], true_velocities_m_per_s[held]
    half_step_hz = (
        0.5 * float(np.median(np.diff(image.frequencies_hz)))
        if image.frequencies_hz.size > 1
        else 0.0
    )
    inside = (asked_hz >= image.frequencies_hz[0] - half_step_hz) & (
        asked_hz <= image.frequencies_hz[-1] + half_step_hz
    )
    read_m_per_s = slowest_m_per_s[
        np.abs(image.frequencies_hz[None, :] - asked_hz[:, None]).argmin(axis=1)
    ]
    hit = (
        inside
        & np.isfinite(read_m_per_s)
        & (np.abs(read_m_per_s / true_there_m_per_s - 1) <= RIDGE_WITHIN)
    )
    return float(1.0 - hit.mean())


def length_ratio(errors_by_window_receiver_count: Mapping[int, float], chosen: int) -> float:
    """The error of the `chosen` window length (receivers) over the best length's (error_ratio):
    the mode 0 error of each length that was tried (`errors_by_window_receiver_count`), the least
    of them the best. 1 for the best length. The lengths with no error (NaN) are left out of the
    best; NaN if the chosen length has none. ValueError if `chosen` is not a length that was
    tried."""
    if chosen not in errors_by_window_receiver_count:
        tried = ", ".join(str(count) for count in sorted(errors_by_window_receiver_count))
        raise ValueError(f"The chosen length {chosen} is not among the lengths scored ({tried})")
    error = errors_by_window_receiver_count[chosen]
    if math.isnan(error):
        return math.nan
    best = min(e for e in errors_by_window_receiver_count.values() if not math.isnan(e))
    return error_ratio(error, best)


def error_ratio(error: float, best: float) -> float:
    """`error` over the `best` error: 1 where the two are one (within ERROR_MARGIN), infinite
    where the best alone is 0 (within it), no ratio to an error of 0."""
    if abs(error - best) <= ERROR_MARGIN:
        return 1.0
    return math.inf if best <= ERROR_MARGIN else error / best


def shear_velocity_score(
    depths_m: np.ndarray,
    shear_velocities_m_per_s: np.ndarray,
    true_ground: VelocityModel,
    informed_m: float,
) -> float:
    """The median of |Vs / true - 1| of a model down to the depth informed, `informed_m` (itself
    included). `shear_velocities_m_per_s` are the model's at each of `depths_m` (finite and >= 0),
    which the caller samples as it likes, every 0.1 m say: each depth counts once, so evenly
    spaced ones weigh each metre alike. The truth at a depth is the Vs of its layer in
    `true_ground`, the half-space's under the last interface; at an interface's own depth, the
    layer below it. The depths where the model has no Vs (NaN) are left out; with none left, NaN.

    The truth is the elastic Vs of the ground. The attenuation's dispersion makes the records' mode
    0 faster than the elastic one above Q_REFERENCE_FREQUENCY_HZ (10 Hz) and slower below it, by
    about gamma·(c/U)·ln(f / 10 Hz) (paco.synthetic.truth; at 120 Hz, 2.7 % faster at Q 30 and
    8.2 % at Q 10 where mode 0 is not dispersive, more where it is steep): an elastic inversion of
    these lines reads the layers the high frequencies inform high, by several % on the lines of
    low Q, and the deep ones informed below 10 Hz a little low. Allowing for it is the inversion
    step's: each line's Q is its description's (quality_factor, 10 to 60 on the library's lines).
    ValueError on depths and a model that are not one 1D shape, or depths that are not finite
    and >= 0."""
    depths_m = np.asarray(depths_m)
    shear_velocities_m_per_s = np.asarray(shear_velocities_m_per_s)
    if depths_m.ndim != 1 or depths_m.shape != shear_velocities_m_per_s.shape:
        raise ValueError(
            "depths_m and shear_velocities_m_per_s must be one 1D shape, got shapes "
            f"{depths_m.shape} and {shear_velocities_m_per_s.shape}"
        )
    if not (np.isfinite(depths_m) & (depths_m >= 0)).all():
        raise ValueError(f"The depths must be finite and >= 0, got {depths_m}")
    interfaces_m = np.cumsum(true_ground.thicknesses_m[:-1])  # the half-space's is ignored
    layers = np.searchsorted(interfaces_m, depths_m, side="right")
    true_shear_velocities_m_per_s = true_ground.shear_velocities_m_per_s[layers]
    scored = (depths_m <= informed_m) & ~np.isnan(shear_velocities_m_per_s)
    if not scored.any():
        return math.nan
    errors = shear_velocities_m_per_s[scored] / true_shear_velocities_m_per_s[scored] - 1
    return float(np.median(np.abs(errors)))


def band_kept(image_band_hz: tuple[float, float], true_frequencies_hz: np.ndarray) -> float:
    """The share of `true_frequencies_hz` (the frequencies where the true mode 0 holds energy) that
    lie inside `image_band_hz` ((low, high), ends included): how much of the true mode 0 the
    image's band holds. NaN frequencies are left out; with none left, NaN. ValueError on a band
    that is not low <= high."""
    return _fraction_inside(image_band_hz, true_frequencies_hz, "image_band_hz")


def grid_kept(
    velocity_range_m_per_s: tuple[float, float], true_velocities_m_per_s: np.ndarray
) -> float:
    """The share of `true_velocities_m_per_s` (the true mode 0's velocities at the frequencies
    where it holds energy) that lie inside `velocity_range_m_per_s` ((low, high), ends included):
    how much of the true mode 0 the image's velocities hold, so 1 for a ridge that is not
    truncated. NaN velocities are left out; with none left, NaN. ValueError on a range that is not
    low <= high."""
    return _fraction_inside(
        velocity_range_m_per_s, true_velocities_m_per_s, "velocity_range_m_per_s"
    )


def _fraction_inside(bounds: tuple[float, float], values: np.ndarray, name: str) -> float:
    """The fraction of the non-NaN `values` within `bounds` (low, high), ends included; NaN for
    none."""
    low, high = bounds
    if not low <= high:
        raise ValueError(f"{name} must be (low, high) with low <= high, got {bounds}")
    kept = np.asarray(values)
    kept = kept[~np.isnan(kept)]
    if kept.size == 0:
        return math.nan
    return float(np.mean((kept >= low) & (kept <= high)))

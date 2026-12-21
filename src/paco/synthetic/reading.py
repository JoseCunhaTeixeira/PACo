"""The workflow's reading of a window's image, without the truth: the slowest ridge followed from
its low-frequency lobe up (mode 0, the slowest ridge everywhere: a wide lobe at the low frequencies,
thinning at the high ones), and whether it reads clean: covering most of the band, rising into its
lobe at the low frequencies, with no break, that is, neither a big jump (a leap its neighbouring
frequencies do not share: onto another mode or a blob of noise, and back) nor a gap inside the band.
Mode 0 ends where the ridge leaps for good onto one MUCH_FASTER times as fast (a fast event past
where mode 0 fades: mode 0 never leaps so), and the band with it. A small smooth bump (a velocity
inversion) is kept, a smooth or wide ridge reads as clean as a sharp one, and nothing rewards
sharpness, depth or a setting. Only what the window resolves is read: wavelengths from twice its
receiver spacing (shorter ones alias) to its span (longer ones it does not resolve), and only peaks
on a ridge (a lone peak above the floor is noise); the band is where the image holds a ridge, up to
where mode 0 would alias. The profile's window length is the one whose images read clean at the most
xmids, an image clean where it also reads most of what the other lengths read there, the most
consistent between neighbouring xmids on a tie, then the shorter. The yardstick's reading against
the truth (paco.synthetic.scoring.ridge_error) shares nothing with this one. The fractions below are
set once, for every profile: none is fitted to a profile or to the truth."""

import math
from collections.abc import Collection, Mapping, Sequence
from itertools import pairwise

import numpy as np
from sigpipe.algorithms.measures.traces import snr_reach
from sigpipe.objects.model import Array, Model

from paco.synthetic.images import WindowImage

# A reading is clean where it covers at least this fraction of the band...
CLEAN_COVER = 0.7
# ...breaks nowhere: no step of more than BIG_JUMP in the logarithm of velocity, one frequency to
# the next, that is also BIG_TIMES its neighbouring steps, and no gap inside the band longer than
# GAP_STEPS frequencies...
BIG_JUMP = 0.08
BIG_TIMES = 4.0
GAP_STEPS = 2
# ...and its lowest third of frequencies lies at least RISE above its highest third.
RISE = 0.02
# A peak lies on a ridge where it is on a run of RIDGE_ROWS frequencies or more, each peak
# within BIG_JUMP of one at the frequency before: a lone peak above the floor is noise.
RIDGE_ROWS = GAP_STEPS + 1
# A ridge at least MUCH_FASTER times as fast as the reading before it is not mode 0, which never
# doubles from one frequency to the next: a leap onto it that the reading never comes back from
# ends mode 0 there (on ge_active_p1, a fast event at 1,600 to 2,800 m/s past 45 Hz, where mode 0
# at 240 m/s fades); a leap onto mode 1 (1.1 to 1.6 times mode 0), or one that comes back, stays
# a break.
MUCH_FASTER = 2.0


class RidgeReading(Model):
    """An image's slowest ridge: `velocities_m_per_s` at `frequencies_hz`, NaN where it holds
    none; the fraction of the band it `covered`, its `jumps` (its breaks: big jumps and gaps inside
    the band), whether it `rises` into a low-frequency lobe, and whether it reads `clean`."""

    frequencies_hz: Array
    velocities_m_per_s: Array
    covered: float
    jumps: int
    rises: bool
    clean: bool


def _peaks(image: WindowImage) -> list[np.ndarray]:
    """Each frequency's interior peaks along velocity above the image's noise floor (m/s,
    slowest first), at the wavelengths the window resolves."""
    v = image.energies
    peak = (v[:, 1:-1] > v[:, :-2]) & (v[:, 1:-1] >= v[:, 2:]) & (v[:, 1:-1] > image.noise_floor)
    inner_velocities_m_per_s = image.velocities_m_per_s[1:-1]
    with np.errstate(divide="ignore"):
        wavelengths_m = inner_velocities_m_per_s[None, :] / image.frequencies_hz[:, None]
    peak &= (image.frequencies_hz > 0)[:, None]
    if image.spacing_m is not None:
        peak &= wavelengths_m >= 2 * image.spacing_m
    if image.span_m is not None:
        peak &= wavelengths_m <= image.span_m
    return [inner_velocities_m_per_s[np.flatnonzero(row)] for row in peak]


def _nearest(row: np.ndarray, velocity_m_per_s: float) -> float:
    """The peak of `row` nearest to `velocity_m_per_s`, in the logarithm."""
    return float(row[np.argmin(np.abs(np.log(row / velocity_m_per_s)))])


def _on_ridges(peaks: Sequence[np.ndarray]) -> list[np.ndarray]:
    """Each frequency's peaks that lie on a ridge: on a run of RIDGE_ROWS frequencies or more,
    each peak within BIG_JUMP of one at the frequency before."""

    def runs(order: Sequence[np.ndarray]) -> list[np.ndarray]:
        """The longest run ending at each peak, from the first frequency of `order` on."""
        found = [np.ones(row.size, dtype=np.int64) for row in order]
        for k in range(1, len(order)):
            before, row = order[k - 1], order[k]
            if before.size and row.size:
                near = np.abs(np.log(row[:, None] / before[None, :])) <= BIG_JUMP
                found[k] = 1 + np.where(near, found[k - 1][None, :], 0).max(axis=1)
        return found

    upward, downward = runs(peaks), runs(peaks[::-1])[::-1]
    return [
        row[up + down - 1 >= RIDGE_ROWS]
        for row, up, down in zip(peaks, upward, downward, strict=True)
    ]


def _breaks(velocities_m_per_s: np.ndarray) -> int:
    """The big jumps and the gaps inside the band of a ridge `velocities_m_per_s` (NaN where
    none)."""
    found = np.flatnonzero(np.isfinite(velocities_m_per_s))
    if found.size < 2:
        return 0
    gaps = int(np.sum(np.diff(found) > GAP_STEPS + 1))
    steps = np.abs(np.diff(np.log(velocities_m_per_s[found])))
    jumps = 0
    for k, step in enumerate(steps):
        shared = max(steps[k - 1] if k > 0 else 0.0, steps[k + 1] if k + 1 < steps.size else 0.0)
        if step > BIG_JUMP and step > BIG_TIMES * shared:
            jumps += 1
    return gaps + jumps


def _leaves_for_good(velocities_m_per_s: np.ndarray) -> int | None:
    """Where a ridge `velocities_m_per_s` (by frequency, NaN where none) leaps onto one at least
    MUCH_FASTER times as fast as its reading before, never to come back under that: the index of
    the first frequency on it; None where it does not."""
    found = np.flatnonzero(np.isfinite(velocities_m_per_s))
    for before, at in pairwise(found):
        level_m_per_s = MUCH_FASTER * velocities_m_per_s[before]
        if (velocities_m_per_s[found[found >= at]] >= level_m_per_s).all():
            return int(at)
    return None


def lies_on_mode_0(velocities_m_per_s: np.ndarray, reading: RidgeReading) -> bool:
    """Whether a curve labelled mode 0 (`velocities_m_per_s`, its picks) can lie on the slowest
    ridge `reading` reads in its image: not where even its slowest pick is MUCH_FASTER times mode
    0's lobe, where the reading starts (its fastest: a leap off the ridge elsewhere does not count),
    the whole curve on a much faster ridge, as a fast event; as labelled where the image reads no
    ridge."""
    read = np.flatnonzero(np.isfinite(reading.velocities_m_per_s))
    if read.size == 0:
        return True
    lobe_m_per_s = float(reading.velocities_m_per_s[read[0]])
    return float(np.min(velocities_m_per_s)) < MUCH_FASTER * lobe_m_per_s


def read_ridge(image: WindowImage | None) -> RidgeReading:
    """The slowest ridge of `image`: from the slowest peak on a ridge at the lowest frequency
    holding one, then at each higher frequency the peak on a ridge nearest to the last one read
    (none: the ridge missing there), up to where the last one read would alias, or to where it
    leaps for good onto a ridge MUCH_FASTER times as fast (mode 0 ends there); with its fraction
    of the frequencies holding a ridge up to there, its breaks, its rise and whether it reads
    clean. An image with no ridge, or none, reads no ridge and is not clean."""
    if image is None:
        empty = np.empty(0)
        return RidgeReading(
            frequencies_hz=empty,
            velocities_m_per_s=empty,
            covered=0.0,
            jumps=0,
            rises=False,
            clean=False,
        )
    peaks = _on_ridges(_peaks(image))
    held = np.array([row.size > 0 for row in peaks], dtype=bool)
    velocities_m_per_s = np.full(image.frequencies_hz.size, np.nan)
    band = held.copy()
    if held.any():
        start = int(np.flatnonzero(held)[0])
        last_velocity_m_per_s = float(peaks[start][0])
        velocities_m_per_s[start] = last_velocity_m_per_s
        for k in range(start + 1, image.frequencies_hz.size):
            if (
                image.spacing_m is not None
                and last_velocity_m_per_s / image.frequencies_hz[k] < 2 * image.spacing_m
            ):
                band[k:] = False  # Mode 0 aliases from here: nothing it can be read in
                break
            if peaks[k].size:
                last_velocity_m_per_s = _nearest(peaks[k], last_velocity_m_per_s)
                velocities_m_per_s[k] = last_velocity_m_per_s
    end = _leaves_for_good(velocities_m_per_s)
    if end is not None:
        velocities_m_per_s[end:] = np.nan
        band[end:] = False  # Mode 0 ends here: past it, a much faster ridge alone
    found = np.isfinite(velocities_m_per_s)
    covered = float(found.sum() / band.sum()) if band.any() else 0.0
    jumps = _breaks(velocities_m_per_s)
    kept = velocities_m_per_s[found]
    third = max(1, kept.size // 3)
    rises = kept.size >= 3 and float(np.median(kept[:third])) > (1 + RISE) * float(
        np.median(kept[-third:])
    )
    clean = covered >= CLEAN_COVER and jumps == 0 and rises
    return RidgeReading(
        frequencies_hz=image.frequencies_hz,
        velocities_m_per_s=velocities_m_per_s,
        covered=covered,
        jumps=jumps,
        rises=bool(rises),
        clean=bool(clean),
    )


def _inconsistency(readings: Sequence[RidgeReading]) -> float:
    """The median, over neighbouring xmids, of the median |log| ratio of their ridges where both
    hold one: how much the ridges change from one xmid to the next (inf: no pair to compare)."""
    changes = []
    for a, b in pairwise(readings):
        if a.velocities_m_per_s.shape != b.velocities_m_per_s.shape:
            continue
        both = np.isfinite(a.velocities_m_per_s) & np.isfinite(b.velocities_m_per_s)
        if both.any():
            ratios = a.velocities_m_per_s[both] / b.velocities_m_per_s[both]
            changes.append(float(np.median(np.abs(np.log(ratios)))))
    return float(np.median(changes)) if changes else math.inf


def _compared_frequencies(readings: Collection[RidgeReading]) -> np.ndarray:
    """The frequencies (Hz) `readings` are compared at: from the lowest any of them has to the
    highest, at the finest step any has (a passive profile's lengths each have their own step, their
    segments' durations; an active profile's share one)."""
    steps_hz = [
        float(np.median(np.diff(reading.frequencies_hz)))
        for reading in readings
        if reading.frequencies_hz.size > 1
    ]
    if not steps_hz:
        return np.empty(0)
    step_hz = min(steps_hz)
    low_hz = min(float(r.frequencies_hz[0]) for r in readings if r.frequencies_hz.size > 1)
    high_hz = max(float(r.frequencies_hz[-1]) for r in readings if r.frequencies_hz.size > 1)
    return np.arange(low_hz, high_hz + step_hz / 2, step_hz)


def _read_at(frequencies_hz: np.ndarray, reading: RidgeReading) -> np.ndarray:
    """Whether `reading` reads mode 0 at each of `frequencies_hz`: where its own frequency nearest
    to it holds a velocity, within half a step past its first and last frequencies."""
    own_hz = reading.frequencies_hz
    if own_hz.size < 2:
        return np.zeros(frequencies_hz.size, dtype=bool)
    nearest = np.abs(own_hz[None, :] - frequencies_hz[:, None]).argmin(axis=1)
    inside = (frequencies_hz >= own_hz[0] - (own_hz[1] - own_hz[0]) / 2) & (
        frequencies_hz <= own_hz[-1] + (own_hz[-1] - own_hz[-2]) / 2
    )
    return inside & np.isfinite(reading.velocities_m_per_s[nearest])


def profile_verdicts(readings: Mapping[int, Sequence[RidgeReading]]) -> dict[int, list[bool]]:
    """Each length's verdict at each xmid (`readings`, each length's by xmid along the profile, the
    same xmids; a length counted in receivers): clean where its image reads clean and reads
    CLEAN_COVER at least of the frequencies any length reads there, the band the profile's images
    show mode 0 in at that xmid (a window too short for mode 0's longest wavelengths there is not
    clean beside a longer one), compared in hertz (_compared_frequencies)."""
    xmid_counts = {len(found) for found in readings.values()}
    if len(xmid_counts) != 1:
        raise ValueError("every length is read at the same xmids")
    verdicts: dict[int, list[bool]] = {
        window_receiver_count: [] for window_receiver_count in readings
    }
    for at in range(xmid_counts.pop()):
        here = {
            window_receiver_count: found[at] for window_receiver_count, found in readings.items()
        }
        frequencies_hz = _compared_frequencies(list(here.values()))
        read = {
            window_receiver_count: _read_at(frequencies_hz, reading)
            for window_receiver_count, reading in here.items()
        }
        union = np.logical_or.reduce(list(read.values()))
        for window_receiver_count, reading in here.items():
            covered = read[window_receiver_count][union].mean() if union.any() else reading.covered
            verdicts[window_receiver_count].append(bool(reading.clean and covered >= CLEAN_COVER))
    return verdicts


def choose_profile_length(readings: Mapping[int, Sequence[RidgeReading]]) -> int:
    """The profile's window length (receivers) among `readings` (each length's readings, by xmid
    along the profile, the same xmids): the one clean at the most xmids (profile_verdicts); on a
    tie, the one whose ridges change least between neighbouring xmids; then the shorter."""
    if not readings:
        raise ValueError("a window length is chosen among at least one length")
    verdicts = profile_verdicts(readings)
    return min(
        readings,
        key=lambda window_receiver_count: (
            -sum(verdicts[window_receiver_count]),
            _inconsistency(readings[window_receiver_count]),
            window_receiver_count,
        ),
    )


def nearest_shot(reading: RidgeReading) -> float | None:
    """A window's nearest shot (m from its middle): half the longest wavelength its ridge
    resolves, so that the near field does not bend the longest wavelengths its image holds; None
    where the reading holds no ridge."""
    found = np.isfinite(reading.velocities_m_per_s)
    if not found.any():
        return None
    return float(np.max(reading.velocities_m_per_s[found] / reading.frequencies_hz[found])) / 2


def farthest_shot(
    measured: Sequence[tuple[np.ndarray, np.ndarray]], threshold_db: float, bin_m: float
) -> float | None:
    """A window's farthest shot (m from its middle): how far from the shots its own traces still
    carry the wave, the profile's reach rule (sigpipe's snr_reach: `measured`, each of its records'
    offsets and SNRs, binned every `bin_m` m, where their median falls under `threshold_db`) on the
    window's traces alone; None where it never falls under."""
    return snr_reach(measured, threshold_db, bin_m)

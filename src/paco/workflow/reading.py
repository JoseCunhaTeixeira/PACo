"""The workflow's reading of a window's image, without the truth: the slowest ridge followed from
its low-frequency lobe up (mode 0, the slowest ridge everywhere: a wide lobe at the low frequencies,
thinning at the high ones), and whether it reads clean: covering most of the band, rising into
its lobe at the low frequencies, with no break, that is, neither a big jump (a leap its
neighbouring frequencies do not share: onto another mode or a blob of noise, and back) nor a gap
inside the band. A small smooth bump (a velocity inversion) is kept, a smooth or wide ridge reads
as clean as a sharp one, and nothing rewards sharpness, depth or a setting. Only what the
window resolves is read: wavelengths from twice its receiver spacing (shorter ones alias) to its
span (longer ones it does not resolve), and only peaks on a ridge (a lone peak above the floor is
noise); the band is where the image holds a ridge, up to where mode 0 would alias. The line's window
length is the one whose images read clean at the most xmids, an image clean where it also reads
most of what the other lengths read there, the most consistent between neighbouring xmids on a
tie, then the shorter. The yardstick's reading against the truth
(paco.synthetic.scoring.ridge_error) shares nothing with this one. The shares below are set
once, for every line: none is fitted to a line or to the truth."""

import math
from collections.abc import Mapping, Sequence
from itertools import pairwise

import numpy as np
from sigpipe.algorithms.measures.traces import snr_reach
from sigpipe.objects.model import Array, Model

from paco.workflow.images import WindowImage

# A reading is clean where it covers at least this share of the band...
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


class RidgeReading(Model):
    """An image's slowest ridge: `vs` (m/s) at `fs` (Hz), NaN where it holds none; the share of
    the band it `covered`, its `jumps` (its breaks: big jumps and gaps inside the band), whether
    it `rises` into a low-frequency lobe, and whether it reads `clean`."""

    fs: Array
    vs: Array
    covered: float
    jumps: int
    rises: bool
    clean: bool


def _peaks(image: WindowImage) -> list[np.ndarray]:
    """Each frequency's interior peaks along velocity above the image's noise floor (m/s,
    slowest first), at the wavelengths the window resolves."""
    v = image.energies
    peak = (v[:, 1:-1] > v[:, :-2]) & (v[:, 1:-1] >= v[:, 2:]) & (v[:, 1:-1] > image.noise_floor)
    inner = image.velocities[1:-1]
    with np.errstate(divide="ignore"):
        wavelengths = inner[None, :] / image.frequencies[:, None]
    peak &= (image.frequencies > 0)[:, None]
    if image.spacing_m > 0:
        peak &= wavelengths >= 2 * image.spacing_m
    if image.span_m > 0:
        peak &= wavelengths <= image.span_m
    return [inner[np.flatnonzero(row)] for row in peak]


def _nearest(row: np.ndarray, velocity: float) -> float:
    """The peak of `row` nearest to `velocity`, in the logarithm."""
    return float(row[np.argmin(np.abs(np.log(row / velocity)))])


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


def _breaks(vs: np.ndarray) -> int:
    """The big jumps and the gaps inside the band of a ridge `vs` (NaN where none)."""
    found = np.flatnonzero(np.isfinite(vs))
    if found.size < 2:
        return 0
    gaps = int(np.sum(np.diff(found) > GAP_STEPS + 1))
    steps = np.abs(np.diff(np.log(vs[found])))
    jumps = 0
    for k, step in enumerate(steps):
        shared = max(steps[k - 1] if k > 0 else 0.0, steps[k + 1] if k + 1 < steps.size else 0.0)
        if step > BIG_JUMP and step > BIG_TIMES * shared:
            jumps += 1
    return gaps + jumps


def read_ridge(image: WindowImage | None) -> RidgeReading:
    """The slowest ridge of `image`: from the slowest peak on a ridge at the lowest frequency
    holding one, then at each higher frequency the peak on a ridge nearest to the last one read
    (none: the ridge missing there), up to where the last one read would alias; with its share
    of the frequencies holding a ridge up to there, its breaks, its rise and whether it reads
    clean. An image with no ridge, or none, reads no ridge and is not clean."""
    if image is None:
        empty = np.empty(0)
        return RidgeReading(fs=empty, vs=empty, covered=0.0, jumps=0, rises=False, clean=False)
    peaks = _on_ridges(_peaks(image))
    held = np.array([row.size > 0 for row in peaks], dtype=bool)
    vs = np.full(image.frequencies.size, np.nan)
    band = held.copy()
    if held.any():
        start = int(np.flatnonzero(held)[0])
        last = float(peaks[start][0])
        vs[start] = last
        for k in range(start + 1, image.frequencies.size):
            if image.spacing_m > 0 and last / image.frequencies[k] < 2 * image.spacing_m:
                band[k:] = False  # Mode 0 aliases from here: nothing it can be read in
                break
            if peaks[k].size:
                last = _nearest(peaks[k], last)
                vs[k] = last
    found = np.isfinite(vs)
    covered = float(found.sum() / band.sum()) if band.any() else 0.0
    jumps = _breaks(vs)
    kept = vs[found]
    third = max(1, kept.size // 3)
    rises = kept.size >= 3 and float(np.median(kept[:third])) > (1 + RISE) * float(
        np.median(kept[-third:])
    )
    clean = covered >= CLEAN_COVER and jumps == 0 and rises
    return RidgeReading(
        fs=image.frequencies,
        vs=vs,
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
        if a.vs.shape != b.vs.shape:
            continue
        both = np.isfinite(a.vs) & np.isfinite(b.vs)
        if both.any():
            changes.append(float(np.median(np.abs(np.log(a.vs[both] / b.vs[both])))))
    return float(np.median(changes)) if changes else math.inf


def line_verdicts(readings: Mapping[int, Sequence[RidgeReading]]) -> dict[int, list[bool]]:
    """Each length's verdict at each xmid (`readings`, each length's by xmid along the line, the
    same xmids): clean where its image reads clean and reads CLEAN_COVER at least of the
    frequencies any length reads there, the band the line's images show mode 0 in at that xmid (a
    window too short for mode 0's longest wavelengths there is not clean beside a longer one)."""
    counts = {len(found) for found in readings.values()}
    if len(counts) != 1:
        raise ValueError("every length is read at the same xmids")
    verdicts: dict[int, list[bool]] = {length: [] for length in readings}
    for at in range(counts.pop()):
        here = {length: found[at] for length, found in readings.items()}
        shapes = {reading.vs.shape for reading in here.values()}
        union = (
            np.logical_or.reduce([np.isfinite(reading.vs) for reading in here.values()])
            if len(shapes) == 1
            else None
        )
        for length, reading in here.items():
            share = (
                np.isfinite(reading.vs)[union].mean()
                if union is not None and union.any()
                else reading.covered
            )
            verdicts[length].append(bool(reading.clean and share >= CLEAN_COVER))
    return verdicts


def choose_line_length(readings: Mapping[int, Sequence[RidgeReading]]) -> int:
    """The line's window length among `readings` (each length's readings, by xmid along the
    line, the same xmids): the one clean at the most xmids (line_verdicts); on a tie, the one
    whose ridges change least between neighbouring xmids; then the shorter."""
    if not readings:
        raise ValueError("a window length is chosen among at least one length")
    verdicts = line_verdicts(readings)
    return min(
        readings,
        key=lambda length: (
            -sum(verdicts[length]),
            _inconsistency(readings[length]),
            length,
        ),
    )


def nearest_shot(reading: RidgeReading) -> float | None:
    """A window's nearest shot (m from its middle): half the longest wavelength its ridge
    resolves, so that the near field does not bend the longest wavelengths its image holds (the
    rule PAC's workflow kept on its trial curves); None where the reading holds no ridge."""
    found = np.isfinite(reading.vs)
    if not found.any():
        return None
    return float(np.max(reading.vs[found] / reading.fs[found])) / 2


def farthest_shot(
    measured: Sequence[tuple[np.ndarray, np.ndarray]], threshold_db: float, bin_m: float
) -> float | None:
    """A window's farthest shot (m from its middle): how far from the shots its own traces still
    carry the wave, the line's reach rule (sigpipe's snr_reach: `measured`, each of its records'
    offsets and SNRs, binned every `bin_m` m, where their median falls under `threshold_db`) on the
    window's traces alone; None where it never falls under."""
    return snr_reach(measured, threshold_db, bin_m)

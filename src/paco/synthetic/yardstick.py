"""The yardstick of step 1: at the windows of a synthetic line, the best image the data allow,
scored by the truth (scoring.ridge_error), and code's choices scored against it.

A line's windows are compared at the xmids every length of the ladder holds (those of its longest
length; the lengths the workflow tries, paco.workflow.windows.ladder: up to half the line's
receivers), so that no length is favoured by the number of its windows, every `sample`-th of them:
- each length's image at each xmid, with every shot off the window out to the line's reach
  (sigpipe's snr_reach) and PAC's stacking; the best single length the one whose mean error is the
  least (the shorter on a tie);
- at that length, each xmid's nearest and farthest shot searched over a grid of the window's
  length (NEARER, FARTHER), with PAC's stacking and with the other (images.ACTIVE_STACKINGS; a
  passive-active line's shots imaged through their correlations, PASSIVE_STACKINGS): each xmid's
  best range for each stacking. A passive line has no shot: its lengths alone.

Code's choices (code_score) are made as the workflow makes them, on images on PAC's grid (the
preset's band to the records' Nyquist, its velocities; paco.workflow.images, the window's geometry
read): the length choose_line_length takes from their readings, then at each xmid the range the
workflow sets (paco.workflow.windows: window_range, the line's reach where the window's own traces
carry the wave throughout; a passive-active window's passive_active_range). They are scored against
the best length (scoring.length_ratio) and each xmid's best range at that length, PAC's stacking;
and, so that the best is not flattered by its own noise (the least of many tries is partly the
luckiest), both are scored again on the line drawn with other noise (its file's noise.draw), the
choices made on the first draw.

The yardstick's images' band is the wavelet's (a passive line's, its field's) and their
velocities cover the true mode 0 under the line's windows with room: the harness's grid, the same
for every image it scores, not a setting a step chooses (step 5 chooses the band and the grid)."""

import hashlib
import math
import shutil
from collections.abc import Sequence
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np
from sigpipe.algorithms.measures.signal import line_reach
from sigpipe.algorithms.measures.traces import trace_snrs
from sigpipe.algorithms.windowing.building import build_windows
from sigpipe.base.workspace import Folders
from sigpipe.dataio.profile import load_profile
from sigpipe.objects.limits import SignalLimits
from sigpipe.objects.modeling import PassiveField
from sigpipe.objects.profile import ProcessingMode, Profile
from sigpipe.objects.window import Window, Windowing
from sigpipe.pipelines.line.processing import preset
from sigpipe.pipelines.steps.imaging import DispersionPhaseShift
from synthlines.config import LineFile
from synthlines.dataio.run import write_run
from synthlines.lines import Line, make_line

from paco.synthetic import scoring
from paco.workflow.images import (
    ACTIVE_STACKINGS,
    PASSIVE_STACKINGS,
    Stacking,
    WindowImage,
    window_image,
)
from paco.workflow.reading import RidgeReading, choose_line_length, read_ridge
from paco.workflow.windows import ladder, passive_active_range, window_range, with_shot_range

LADDER = (5, 7, 9, 11, 13, 15, 17, 21, 25, 33, 41, 47)
# The nearest and farthest shot searched, times the window's length (m); None: no nearest, and
# the line's reach for the farthest.
NEARER: tuple[float | None, ...] = (None, 0.25, 0.5, 1.0, 2.0)
FARTHER: tuple[float | None, ...] = (1.0, 2.0, 4.0, None)
# An image's velocities, and their room about the true mode 0 under the line's windows.
VELOCITIES = 400
ROOM = (0.6, 1.8)


@dataclass(frozen=True, slots=True)
class ShotChoice:
    """A window's shot range (m from its middle; None: no bound) and stacking, and its error."""

    xmid: float
    min_distance: float | None
    max_distance: float | None
    stacking: Stacking
    error: float


@dataclass(frozen=True, slots=True)
class LineYardstick:
    """A line's yardstick: its `lengths`, the `xmids` compared (every `sampled`-th of those every
    length holds), each length's `errors` and `readings` there (every shot to the line's reach,
    PAC's stacking), the `best_length`, and at it each xmid's best `ranges` for each stacking
    (empty for a passive line); each length's `code_readings` there, of the images the
    workflow makes, which code chooses from; and the line's `reach` (None: passive)."""

    file: LineFile
    lengths: tuple[int, ...]
    xmids: tuple[float, ...]
    errors: dict[int, list[float]]
    readings: dict[int, list[RidgeReading]]
    best_length: int
    ranges: dict[str, list[ShotChoice]]
    sampled: int
    code_readings: dict[int, list[RidgeReading]]
    reach: float | None = None


@dataclass(frozen=True, slots=True)
class CodeScore:
    """Code's choices on a line: its `length`, its error over the best length's
    (`length_ratio`), and at each xmid its range's error over the best range's at that length
    (`range_ratios`, PAC's stacking; empty for a passive line); the errors themselves beside,
    code's and the best's (`length_errors`, `range_errors`), for a bar that allows points too;
    and the same errors on the line's other noise draw (`heldout_length_errors`,
    `heldout_range_errors`), the choices made on the first; and code's `ranges` (m from each
    xmid, nearest and farthest; None: no bound)."""

    length: int
    length_ratio: float
    range_ratios: list[float]
    length_errors: tuple[float, float]
    range_errors: list[tuple[float, float]]
    heldout_length_errors: tuple[float, float]
    heldout_range_errors: list[tuple[float, float]]
    ranges: list[tuple[float | None, float | None]] = field(default_factory=list)


@dataclass(frozen=True)
class _Line:
    """A line made and written, with what its images share."""

    line: Line
    records: dict[str, np.ndarray]  # each record's traces, as the images read them
    profile: Profile
    passive: bool
    band: tuple[float, float]
    velocities: tuple[float, float, int]
    reach: float | None
    measured: dict[str, tuple[np.ndarray, np.ndarray]]  # each record's offsets and SNRs
    passive_active: bool  # its shots imaged through their correlations, as PAC images them
    workflow_band: tuple[float, float]  # PAC's preset's, to the records' Nyquist
    workflow_velocities: tuple[float, float, int]


# Cached by its file, which pydantic hashes by its values (frozen): pyright sees no hash on a
# model, hence the ignores where it is called.
@lru_cache(maxsize=2)
def _prepared(file: LineFile, scratch: Path) -> _Line:
    line = make_line(file)
    name = hashlib.sha1(file.model_dump_json().encode()).hexdigest()[:12]
    folder = scratch / f"yardstick-{name}"
    shutil.rmtree(folder, ignore_errors=True)  # an earlier run's: the line is written anew
    write_run(line, folder / "input" / "line")
    profile = load_profile(
        "line", Folders(input_dir=folder / "input", output_dir=folder / "output", workers=1)
    )
    passive = file.mode == "passive"
    if passive:
        noise_field = file.field or PassiveField()
        band = (noise_field.min_frequency, noise_field.max_frequency)
    else:
        band = (file.source.wavelet.min_frequency, file.source.wavelet.max_frequency)
    x = line.receiver_positions
    span = float(x[-1] - x[0])
    limits = SignalLimits()
    measured = {
        name: found
        for name, stream in line.records.items()
        if name in line.truth.source_positions
        # From each shot's time in its record, its trigger error, as the truth knows it.
        and (
            found := trace_snrs(
                stream,
                limits.min_group_velocity,
                limits.max_group_velocity,
                limits.window_padding,
                line.truth.shot_time(name),
            )
        )
        is not None
    }
    reach = None if passive else line_reach(list(measured.values()), limits, span)
    shortest = ladder(LADDER, file.receivers.count)[0]
    probe = np.linspace(band[0], band[1], 6)
    under = np.concatenate(
        [
            line.truth.mode_0_under(float(x[i]), float(x[i + shortest - 1]), probe)
            for i in range(x.size - shortest + 1)
        ]
    )
    found = under[np.isfinite(under)]
    velocities = (ROOM[0] * float(found.min()), ROOM[1] * float(found.max()), VELOCITIES)
    # PAC's imaging, the mode's preset's dispersion step: its band, held to the records' Nyquist
    # frequency, and its velocities.
    grid = preset(ProcessingMode(file.mode)).windows.first(DispersionPhaseShift)
    assert grid is not None  # every preset images its windows
    workflow_band = (
        grid.min_frequency,
        min(grid.max_frequency, file.record.sampling_frequency / 2),
    )
    workflow_velocities = (grid.min_velocity, grid.max_velocity, grid.velocity_count)
    records = {name: stream.amplitudes for name, stream in line.records.items()}
    return _Line(
        line, records, profile, passive, band, velocities, reach, measured,
        file.mode == "passive-active", workflow_band, workflow_velocities,
    )  # fmt: skip


def _key(xmid: float) -> float:
    return round(xmid, 6)


def _windows(line: _Line, length: int) -> dict[float, Window]:
    """The line's windows of `length` receivers by xmid, every shot off them out to the line's
    reach."""
    built = build_windows(line.profile, Windowing(length=length))
    if line.reach is not None:
        built = [with_shot_range(w, line.profile, None, line.reach) for w in built]
    return {_key(w.xmid): w for w in built}


def _image(line: _Line, window: Window, stacking: Stacking | None = None) -> WindowImage | None:
    return window_image(
        line.records,
        line.line.receiver_positions,
        window,
        line.line.file.record.sampling_frequency,
        line.band,
        line.velocities,
        stacking,
        passive=line.passive,
        passive_active=line.passive_active,
    )


def _stackings(line: _Line) -> tuple[Stacking, ...]:
    """The stackings a line's shot windows are imaged with, PAC's first: a passive-active line's,
    its correlations'."""
    return PASSIVE_STACKINGS if line.passive_active else ACTIVE_STACKINGS


def _workflow_image(line: _Line, window: Window) -> WindowImage | None:
    """The window's image as the workflow makes it: PAC's grid, PAC's stacking."""
    return window_image(
        line.records,
        line.line.receiver_positions,
        window,
        line.line.file.record.sampling_frequency,
        line.workflow_band,
        line.workflow_velocities,
        passive=line.passive,
        passive_active=line.passive_active,
    )


def _error(line: _Line, window: Window, image: WindowImage | None) -> float:
    if image is None:
        return 1.0
    x = line.line.receiver_positions[np.array(window.receiver_indices)]
    truth = line.line.truth.mode_0_under(float(x[0]), float(x[-1]), image.frequencies)
    error = scoring.ridge_error(image, truth, image.frequencies)
    return 1.0 if math.isnan(error) else error


def _ranges(window_span: float, reach: float | None) -> list[tuple[float | None, float | None]]:
    """The shot ranges searched for a window `window_span` (m) long: each nearest under each
    farthest."""
    pairs = []
    for near in NEARER:
        for far in FARTHER:
            low = None if near is None else near * window_span
            high = reach if far is None else far * window_span
            if low is None or high is None or low < high:
                pairs.append((low, high))
    return pairs


def _best_range(line: _Line, window: Window, length: int, stacking: Stacking) -> ShotChoice:
    window_span = (length - 1) * line.line.file.receivers.spacing
    best: ShotChoice | None = None
    for low, high in _ranges(window_span, line.reach):
        ranged = with_shot_range(window, line.profile, low, high)
        error = _error(line, ranged, _image(line, ranged, stacking))
        if best is None or error < best.error:
            best = ShotChoice(window.xmid, low, high, stacking, error)
    assert best is not None
    return best


def yardstick(file: LineFile, scratch: Path, sample: int = 1) -> LineYardstick:
    """The yardstick of the line `file` makes (written under `scratch`), every `sample`-th of the
    xmids every length holds (the module says how)."""
    line = _prepared(file, scratch)  # pyright: ignore[reportArgumentType]
    lengths = ladder(LADDER, file.receivers.count)
    by_length = {length: _windows(line, length) for length in lengths}
    xmids = tuple(sorted(by_length[lengths[-1]]))[::sample]
    errors: dict[int, list[float]] = {}
    readings: dict[int, list[RidgeReading]] = {}
    code_readings: dict[int, list[RidgeReading]] = {}
    for length in lengths:
        images = [_image(line, by_length[length][x]) for x in xmids]
        errors[length] = [
            _error(line, by_length[length][x], im) for x, im in zip(xmids, images, strict=True)
        ]
        readings[length] = [read_ridge(im) for im in images]
        code_readings[length] = [
            read_ridge(_workflow_image(line, by_length[length][x])) for x in xmids
        ]
    means = {length: float(np.mean(errors[length])) for length in lengths}
    best = min(lengths, key=lambda length: (means[length], length))
    ranges: dict[str, list[ShotChoice]] = {}
    if not line.passive:
        for stacking in _stackings(line):
            ranges[stacking] = [
                _best_range(line, by_length[best][x], best, stacking) for x in xmids
            ]
    return LineYardstick(
        file, lengths, xmids, errors, readings, best, ranges, sample, code_readings, line.reach
    )


def _window_measured(line: _Line, window: Window) -> list[tuple[np.ndarray, np.ndarray]]:
    """Each of the window's records' offsets and SNRs at the window's receivers alone."""
    indices = np.array(window.receiver_indices)
    return [
        (line.measured[name][0][indices], line.measured[name][1][indices])
        for name in window.records
        if name in line.measured
    ]


def _mean_error(line: _Line, length: int, xmids: Sequence[float]) -> float:
    """The mean error at `xmids` of the line's windows of `length`, every shot to its reach."""
    windows = _windows(line, length)
    return float(np.mean([_error(line, windows[x], _image(line, windows[x])) for x in xmids]))


def code_score(file: LineFile, stick: LineYardstick, scratch: Path) -> CodeScore:
    """Code's choices on the line `file` makes, scored against its yardstick `stick`, and again
    on the line's other noise draw (the module says how). The first draw is let go before the
    other is made: one line's records at a time."""
    line = _prepared(file, scratch)  # pyright: ignore[reportArgumentType]
    length = choose_line_length(stick.code_readings)
    means = {n: float(np.mean(stick.errors[n])) for n in stick.lengths}
    ratio = scoring.length_ratio(means, length)
    length_errors = (means[length], means[stick.best_length])
    ratios: list[float] = []
    errors: list[tuple[float, float]] = []
    # Each xmid's two ranges, code's and the best's at code's length, to score on the other draw.
    chosen: list[tuple[float, tuple[float | None, float | None], tuple[float | None, float | None]]]
    chosen = []
    if not line.passive:
        windows = _windows(line, length)
        span = float(line.line.receiver_positions[-1] - line.line.receiver_positions[0])
        fixed = _stackings(line)[0]
        for i, x in enumerate(stick.xmids):
            window = windows[x]
            ranged = (
                passive_active_range(window, line.profile)
                if line.passive_active
                else window_range(
                    window, line.profile, stick.code_readings[length][i],
                    _window_measured(line, window), SignalLimits().reach_snr_db, span / 15,
                    line.reach,
                )
            )  # fmt: skip
            error = _error(line, ranged, _image(line, ranged))
            best = (
                stick.ranges[fixed][i]
                if length == stick.best_length
                else _best_range(line, window, length, fixed)
            )
            ratios.append(_ratio(error, best.error))
            errors.append((error, best.error))
            chosen.append(
                (
                    x,
                    (ranged.min_distance, ranged.max_distance),
                    (best.min_distance, best.max_distance),
                )
            )
    # A clean line draws no noise: its other draw is itself.
    if file.noise.clean:
        other = line
    else:
        del line
        _prepared.cache_clear()
        other = _prepared(file.replace(noise=file.noise.replace(draw=1)), scratch)  # pyright: ignore[reportArgumentType]
    heldout_lengths = (
        _mean_error(other, length, stick.xmids),
        _mean_error(other, stick.best_length, stick.xmids),
    )
    heldout: list[tuple[float, float]] = []
    others = _windows(other, length) if chosen else {}
    for x, code_range, best_range in chosen:
        code_there = with_shot_range(others[x], other.profile, *code_range)
        best_there = with_shot_range(others[x], other.profile, *best_range)
        heldout.append(
            (
                _error(other, code_there, _image(other, code_there)),
                _error(other, best_there, _image(other, best_there)),
            )
        )
    if not file.noise.clean:
        _prepared.cache_clear()  # the other draw too: the next line made alone
    return CodeScore(
        length, ratio, ratios, length_errors, errors, heldout_lengths, heldout,
        [code for _, code, _ in chosen],
    )  # fmt: skip


def _ratio(error: float, best: float) -> float:
    """`error` over `best`: 1 where both are 0, infinite where only `best` is."""
    if best == 0.0:
        return 1.0 if error == 0.0 else math.inf
    return error / best


def summary(
    scores: Sequence[CodeScore],
    within: float = 1.2,
    points: float | None = None,
    *,
    heldout: bool = False,
) -> dict[str, float]:
    """The shares of lines whose length, and of xmids whose range, lie within `within` times the
    best's error, or (`points` given) within `points` of it; on the lines' other noise draws
    where `heldout`."""

    def kept(code: float, best: float) -> bool:
        close = points is not None and code - best <= points
        return close or _ratio(code, best) <= within

    lengths = [kept(*(s.heldout_length_errors if heldout else s.length_errors)) for s in scores]
    ranges = [
        kept(*pair)
        for s in scores
        for pair in (s.heldout_range_errors if heldout else s.range_errors)
    ]
    return {
        "lines_within": float(np.mean(lengths)) if lengths else math.nan,
        "xmids_within": float(np.mean(ranges)) if ranges else math.nan,
    }

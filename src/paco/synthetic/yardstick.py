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

Code's choices (code_score) are made as the workflow makes them, on images on the grid of PACo's
preset (its band to the records' Nyquist, its velocities; paco.workflow.images, the window's
geometry read): the length choose_line_length takes from their readings, then at each xmid the
range the workflow sets (paco.workflow.windows: window_range, the line's reach where the window's
own traces carry the wave throughout; a passive-active window's passive_active_range). They are
scored against the best length (scoring.length_ratio) and each xmid's best range at that length,
PAC's stacking; and, so that the best is not flattered by its own noise (the least of many tries is
partly the luckiest), both are scored again on the line drawn with other noise (its file's
noise.draw), the choices made on the first draw.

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
from sigpipe.algorithms.acquisition.windowing import build_windows
from sigpipe.algorithms.measures.signal import line_reach
from sigpipe.algorithms.measures.traces import trace_snrs
from sigpipe.io.profile_folder import read_profile
from sigpipe.objects.acquisition.profile import ProcessingMode, Profile
from sigpipe.objects.acquisition.window import Window, Windowing
from sigpipe.objects.forward.modeling import PassiveField
from sigpipe.objects.measures.limits import SignalLimits
from sigpipe.pipelines.steps.dispersion import DispersionPhaseShift
from synthlines.config import LineFile
from synthlines.dataio.run import write_run
from synthlines.lines import Line, make_line

from paco.presets import preset
from paco.synthetic import scoring
from paco.workflow.images import (
    ACTIVE_STACKINGS,
    PASSIVE_STACKINGS,
    Stacking,
    WindowImage,
    window_image,
)
from paco.workflow.reading import RidgeReading, choose_line_length, read_ridge
from paco.workflow.windows import (
    WINDOW_RECEIVER_COUNTS,
    ladder,
    passive_active_range,
    window_range,
    with_shot_range,
)

# The nearest and farthest shot searched, times the window's span (m); None: no nearest, and the
# line's reach for the farthest.
NEARER: tuple[float | None, ...] = (None, 0.25, 0.5, 1.0, 2.0)
FARTHER: tuple[float | None, ...] = (1.0, 2.0, 4.0, None)
# How many velocities an image holds, and their room about the true mode 0 under the line's
# windows.
VELOCITY_COUNT = 400
ROOM = (0.6, 1.8)


@dataclass(frozen=True, slots=True)
class ShotChoice:
    """A window's shot range (from its middle; None: no bound) and stacking, and its error."""

    xmid_m: float
    min_distance_m: float | None
    max_distance_m: float | None
    stacking: Stacking
    error: float


@dataclass(frozen=True, slots=True)
class LineYardstick:
    """A line's yardstick: its window lengths in receivers, `window_receiver_counts`, the `xmids_m`
    compared (every `sampled`-th of those every length holds), each length's `errors` and
    `readings` there (every shot to the line's reach, PAC's stacking), the
    `best_window_receiver_count`, and at it each xmid's best `ranges` for each stacking (empty for
    a passive line); each length's `code_readings` there, of the images the workflow makes, which
    code chooses from; and the line's `reach_m` (None: passive)."""

    file: LineFile
    window_receiver_counts: tuple[int, ...]
    xmids_m: tuple[float, ...]
    errors: dict[int, list[float]]
    readings: dict[int, list[RidgeReading]]
    best_window_receiver_count: int
    ranges: dict[str, list[ShotChoice]]
    sampled: int
    code_readings: dict[int, list[RidgeReading]]
    reach_m: float | None = None


@dataclass(frozen=True, slots=True)
class CodeScore:
    """Code's choices on a line: its window length in receivers, `window_receiver_count`, its error
    over the best length's (`length_ratio`), and at each xmid its range's error over the best
    range's at that length (`range_ratios`, PAC's stacking; empty for a passive line); the errors
    themselves beside, code's and the best's (`length_errors`, `range_errors`), for a bar that
    allows points too; and the same errors on the line's other noise draw
    (`heldout_length_errors`, `heldout_range_errors`), the choices made on the first; and code's
    `ranges_m` (from each xmid, nearest and farthest; None: no bound)."""

    window_receiver_count: int
    length_ratio: float
    range_ratios: list[float]
    length_errors: tuple[float, float]
    range_errors: list[tuple[float, float]]
    heldout_length_errors: tuple[float, float]
    heldout_range_errors: list[tuple[float, float]]
    ranges_m: list[tuple[float | None, float | None]] = field(default_factory=list)


@dataclass(frozen=True)
class _Line:
    """A line made and written, with what its images share."""

    line: Line
    records: dict[str, np.ndarray]  # each record's traces, as the images read them
    profile: Profile
    passive: bool
    band_hz: tuple[float, float]
    velocity_grid: tuple[float, float, int]  # least and most m/s, and how many
    reach_m: float | None
    measured: dict[str, tuple[np.ndarray, np.ndarray]]  # each record's offsets and SNRs
    passive_active: bool  # its shots imaged through their correlations, as PAC images them
    workflow_band_hz: tuple[float, float]  # PACo's preset's, to the records' Nyquist
    workflow_velocity_grid: tuple[float, float, int]


# Cached by its file, which pydantic hashes by its values (frozen): pyright sees no hash on a
# model, hence the ignores where it is called.
@lru_cache(maxsize=2)
def _prepared(file: LineFile, scratch: Path) -> _Line:
    line = make_line(file)
    name = hashlib.sha1(file.model_dump_json().encode()).hexdigest()[:12]
    folder = scratch / f"yardstick-{name}"
    shutil.rmtree(folder, ignore_errors=True)  # an earlier run's: the line is written anew
    profile_folder = folder / "input" / "line"
    write_run(line, profile_folder)
    profile = read_profile(profile_folder)
    passive = file.mode == "passive"
    if passive:
        noise_field = file.field or PassiveField()
        band_hz = (noise_field.min_frequency_hz, noise_field.max_frequency_hz)
    else:
        band_hz = (file.source.wavelet.min_frequency_hz, file.source.wavelet.max_frequency_hz)
    receiver_x_m = line.receiver_positions
    span_m = float(receiver_x_m[-1] - receiver_x_m[0])
    limits = SignalLimits()
    measured = {
        name: found
        for name, stream in line.records.items()
        if name in line.truth.source_positions
        # From each shot's time in its record, its trigger error, as the truth knows it.
        and (
            found := trace_snrs(
                stream,
                limits.min_group_velocity_m_per_s,
                limits.max_group_velocity_m_per_s,
                limits.window_padding_s,
                line.truth.shot_time(name),
            )
        )
        is not None
    }
    reach_m = None if passive else line_reach(list(measured.values()), limits, span_m)
    shortest = ladder(WINDOW_RECEIVER_COUNTS, file.receivers.count)[0]
    probe_frequencies_hz = np.linspace(band_hz[0], band_hz[1], 6)
    under_m_per_s = np.concatenate(
        [
            line.truth.mode_0_under(
                float(receiver_x_m[i]), float(receiver_x_m[i + shortest - 1]), probe_frequencies_hz
            )
            for i in range(receiver_x_m.size - shortest + 1)
        ]
    )
    found_m_per_s = under_m_per_s[np.isfinite(under_m_per_s)]
    velocity_grid = (
        ROOM[0] * float(found_m_per_s.min()),
        ROOM[1] * float(found_m_per_s.max()),
        VELOCITY_COUNT,
    )
    # The workflow's imaging, the mode's preset's (paco.presets) dispersion step: its band, held to
    # the records' Nyquist frequency, and its velocities.
    grid = preset(ProcessingMode(file.mode)).windows.first(DispersionPhaseShift)
    assert grid is not None  # every preset images its windows
    workflow_band_hz = (
        grid.min_frequency_hz,
        min(grid.max_frequency_hz, file.record.sampling_frequency / 2),
    )
    workflow_velocity_grid = (
        grid.min_velocity_m_per_s,
        grid.max_velocity_m_per_s,
        grid.velocity_count,
    )
    records = {name: stream.amplitudes for name, stream in line.records.items()}
    return _Line(
        line, records, profile, passive, band_hz, velocity_grid, reach_m, measured,
        file.mode == "passive-active", workflow_band_hz, workflow_velocity_grid,
    )  # fmt: skip


def _key(xmid_m: float) -> float:
    return round(xmid_m, 6)


def _windows(line: _Line, window_receiver_count: int) -> dict[float, Window]:
    """The line's windows of `window_receiver_count` receivers by xmid, every shot off them out to
    the line's reach."""
    built = build_windows(line.profile, Windowing(receiver_count=window_receiver_count))
    if line.reach_m is not None:
        built = [with_shot_range(w, line.profile, None, line.reach_m) for w in built]
    return {_key(w.xmid_m): w for w in built}


def _image(line: _Line, window: Window, stacking: Stacking | None = None) -> WindowImage | None:
    return window_image(
        line.records,
        line.line.receiver_positions,
        window,
        line.line.file.record.sampling_frequency,
        line.band_hz,
        line.velocity_grid,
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
        line.workflow_band_hz,
        line.workflow_velocity_grid,
        passive=line.passive,
        passive_active=line.passive_active,
    )


def _error(line: _Line, window: Window, image: WindowImage | None) -> float:
    if image is None:
        return 1.0
    receiver_x_m = line.line.receiver_positions[np.array(window.receiver_indices)]
    true_velocities_m_per_s = line.line.truth.mode_0_under(
        float(receiver_x_m[0]), float(receiver_x_m[-1]), image.frequencies_hz
    )
    error = scoring.ridge_error(image, true_velocities_m_per_s, image.frequencies_hz)
    return 1.0 if math.isnan(error) else error


def _ranges(window_span_m: float, reach_m: float | None) -> list[tuple[float | None, float | None]]:
    """The shot ranges searched for a window `window_span_m` long: each nearest under each
    farthest."""
    pairs = []
    for near in NEARER:
        for far in FARTHER:
            low_m = None if near is None else near * window_span_m
            high_m = reach_m if far is None else far * window_span_m
            if low_m is None or high_m is None or low_m < high_m:
                pairs.append((low_m, high_m))
    return pairs


def _best_range(
    line: _Line, window: Window, window_receiver_count: int, stacking: Stacking
) -> ShotChoice:
    window_span_m = (window_receiver_count - 1) * line.line.file.receivers.spacing
    best: ShotChoice | None = None
    for low_m, high_m in _ranges(window_span_m, line.reach_m):
        ranged = with_shot_range(window, line.profile, low_m, high_m)
        error = _error(line, ranged, _image(line, ranged, stacking))
        if best is None or error < best.error:
            best = ShotChoice(window.xmid_m, low_m, high_m, stacking, error)
    assert best is not None
    return best


def yardstick(file: LineFile, scratch: Path, sample: int = 1) -> LineYardstick:
    """The yardstick of the line `file` makes (written under `scratch`), every `sample`-th of the
    xmids every length holds (the module says how)."""
    line = _prepared(file, scratch)  # pyright: ignore[reportArgumentType]
    window_receiver_counts = ladder(WINDOW_RECEIVER_COUNTS, file.receivers.count)
    windows_by_count = {
        window_receiver_count: _windows(line, window_receiver_count)
        for window_receiver_count in window_receiver_counts
    }
    xmids_m = tuple(sorted(windows_by_count[window_receiver_counts[-1]]))[::sample]
    errors: dict[int, list[float]] = {}
    readings: dict[int, list[RidgeReading]] = {}
    code_readings: dict[int, list[RidgeReading]] = {}
    for window_receiver_count in window_receiver_counts:
        windows = windows_by_count[window_receiver_count]
        images = [_image(line, windows[xmid_m]) for xmid_m in xmids_m]
        errors[window_receiver_count] = [
            _error(line, windows[xmid_m], image)
            for xmid_m, image in zip(xmids_m, images, strict=True)
        ]
        readings[window_receiver_count] = [read_ridge(image) for image in images]
        code_readings[window_receiver_count] = [
            read_ridge(_workflow_image(line, windows[xmid_m])) for xmid_m in xmids_m
        ]
    means = {
        window_receiver_count: float(np.mean(errors[window_receiver_count]))
        for window_receiver_count in window_receiver_counts
    }
    best = min(
        window_receiver_counts,
        key=lambda window_receiver_count: (means[window_receiver_count], window_receiver_count),
    )
    ranges: dict[str, list[ShotChoice]] = {}
    if not line.passive:
        for stacking in _stackings(line):
            ranges[stacking] = [
                _best_range(line, windows_by_count[best][xmid_m], best, stacking)
                for xmid_m in xmids_m
            ]
    return LineYardstick(
        file,
        window_receiver_counts,
        xmids_m,
        errors,
        readings,
        best,
        ranges,
        sample,
        code_readings,
        line.reach_m,
    )


def _window_measured(line: _Line, window: Window) -> list[tuple[np.ndarray, np.ndarray]]:
    """Each of the window's records' offsets and SNRs at the window's receivers alone."""
    indices = np.array(window.receiver_indices)
    return [
        (line.measured[name][0][indices], line.measured[name][1][indices])
        for name in window.records
        if name in line.measured
    ]


def _mean_error(line: _Line, window_receiver_count: int, xmids_m: Sequence[float]) -> float:
    """The mean error at `xmids_m` of the line's windows of `window_receiver_count` receivers,
    every shot to its reach."""
    windows = _windows(line, window_receiver_count)
    return float(
        np.mean(
            [_error(line, windows[xmid_m], _image(line, windows[xmid_m])) for xmid_m in xmids_m]
        )
    )


def code_score(file: LineFile, stick: LineYardstick, scratch: Path) -> CodeScore:
    """Code's choices on the line `file` makes, scored against its yardstick `stick`, and again
    on the line's other noise draw (the module says how). The first draw is let go before the
    other is made: one line's records at a time."""
    line = _prepared(file, scratch)  # pyright: ignore[reportArgumentType]
    window_receiver_count = choose_line_length(stick.code_readings)
    means = {count: float(np.mean(stick.errors[count])) for count in stick.window_receiver_counts}
    ratio = scoring.length_ratio(means, window_receiver_count)
    length_errors = (means[window_receiver_count], means[stick.best_window_receiver_count])
    ratios: list[float] = []
    errors: list[tuple[float, float]] = []
    # Each xmid's two ranges, code's and the best's at code's length, to score on the other draw.
    chosen: list[tuple[float, tuple[float | None, float | None], tuple[float | None, float | None]]]
    chosen = []
    if not line.passive:
        windows = _windows(line, window_receiver_count)
        span_m = float(line.line.receiver_positions[-1] - line.line.receiver_positions[0])
        fixed = _stackings(line)[0]
        for i, xmid_m in enumerate(stick.xmids_m):
            window = windows[xmid_m]
            ranged = (
                passive_active_range(window, line.profile)
                if line.passive_active
                else window_range(
                    window, line.profile, stick.code_readings[window_receiver_count][i],
                    _window_measured(line, window), SignalLimits().reach_snr_db, span_m / 15,
                    line.reach_m,
                )
            )  # fmt: skip
            error = _error(line, ranged, _image(line, ranged))
            best = (
                stick.ranges[fixed][i]
                if window_receiver_count == stick.best_window_receiver_count
                else _best_range(line, window, window_receiver_count, fixed)
            )
            ratios.append(_ratio(error, best.error))
            errors.append((error, best.error))
            chosen.append(
                (
                    xmid_m,
                    (ranged.min_distance_m, ranged.max_distance_m),
                    (best.min_distance_m, best.max_distance_m),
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
        _mean_error(other, window_receiver_count, stick.xmids_m),
        _mean_error(other, stick.best_window_receiver_count, stick.xmids_m),
    )
    heldout: list[tuple[float, float]] = []
    others = _windows(other, window_receiver_count) if chosen else {}
    for xmid_m, code_range_m, best_range_m in chosen:
        code_there = with_shot_range(others[xmid_m], other.profile, *code_range_m)
        best_there = with_shot_range(others[xmid_m], other.profile, *best_range_m)
        heldout.append(
            (
                _error(other, code_there, _image(other, code_there)),
                _error(other, best_there, _image(other, best_there)),
            )
        )
    if not file.noise.clean:
        _prepared.cache_clear()  # the other draw too: the next line made alone
    return CodeScore(
        window_receiver_count, ratio, ratios, length_errors, errors, heldout_lengths, heldout,
        [code_range_m for _, code_range_m, _ in chosen],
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

"""The yardstick of step 1: at the windows of a synthetic line, the best image the data allow,
scored by the truth (scoring.ridge_error), and code's choices scored against it.

A line's windows are compared at the xmids every length of the ladder holds (those of its longest
length, each length's window there the one paco.synthetic.windows.at_xmid finds; the lengths the
workflow tries, paco.synthetic.windows.ladder: up to half the line's receivers), so that no length
is favoured by the number of its windows, every `sample`-th of them:
- each length's image at each xmid, with every shot off the window out to the line's reach
  (sigpipe's snr_reach) and PAC's stacking; the best single length the one whose mean error is the
  least (the shorter on a tie);
- at that length, each xmid's nearest and farthest shot searched over a grid of the window's
  length (NEARER, FARTHER), with PAC's stacking and with the other (images.ACTIVE_STACKINGS): each
  xmid's best range for each stacking.

Code's choices (code_score) are made as step 1 makes them, on images on the grid of PACo's preset
(its band to the records' Nyquist, its velocities; paco.synthetic.images, the window's geometry
read; the line's grid and each window's band step 5 chooses are scored on the workflow's own runs,
paco.synthetic.workflow_scores): the length choose_line_length takes from their readings, then at
each xmid the range the workflow sets (paco.synthetic.windows: window_range, the line's reach where
the window's own traces carry the wave throughout). They are scored against the best length
(scoring.length_ratio) and each xmid's best range at that length, PAC's stacking; and, so that the
best is not flattered by its own noise (the least of many tries is partly the luckiest), both are
scored again on the same line drawn with other noise (its description's noise.draw), the choices
made on the first draw.

The lines are the ones made (paco.synthetic.lines.make_line) in their folders: modeling one takes
minutes, so the yardstick reads them and models nothing.

The yardstick's images' band is the wavelet's and their velocities cover the true mode 0 under the
line's windows with room: the harness's grid, the same for every image it scores, not a setting a
step chooses (step 5 chooses the band and the grid)."""

import math
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np
from sigpipe.algorithms.acquisition.windowing import build_windows
from sigpipe.algorithms.measures.signal import line_reach
from sigpipe.algorithms.measures.traces import trace_snrs
from sigpipe.applications.line.modeling import receiver_spacing_m
from sigpipe.applications.line.processing import ProcessingMode
from sigpipe.objects.acquisition.window import Window, Windowing
from sigpipe.objects.measures.limits import SignalLimits
from sigpipe.objects.model import Float32Array, Float64Array, Model
from sigpipe.pipelines.pipeline import Pipeline
from sigpipe.pipelines.steps.dispersion import DispersionPhaseShift
from sigpipe.pipelines.steps.files import Plot, Save

from paco.presets import preset
from paco.synthetic import scoring
from paco.synthetic.images import ACTIVE_STACKINGS, Stacking, WindowImage, window_image
from paco.synthetic.library import sheet_window_receiver_count
from paco.synthetic.lines import MadeLine, read_line, source_band_hz
from paco.synthetic.reading import RidgeReading, choose_line_length, read_ridge
from paco.synthetic.windows import (
    at_xmid,
    ladder,
    passive_active_range,
    window_range,
    with_shot_range,
)
from paco.workflow.trials import WINDOW_RECEIVER_COUNTS

# The nearest and farthest shot searched, times the window's span (m); None: no nearest, and the
# line's reach for the farthest.
NEARER: tuple[float | None, ...] = (None, 0.25, 0.5, 1.0, 2.0)
FARTHER: tuple[float | None, ...] = (1.0, 2.0, 4.0, None)
# How many velocities an image holds, and their room about the true mode 0 under the line's
# windows.
VELOCITY_COUNT = 400
ROOM = (0.6, 1.8)


class ShotChoice(Model):
    """A window's shot range (from its middle; None: no bound) and stacking, and its error."""

    xmid_m: float
    min_distance_m: float | None
    max_distance_m: float | None
    stacking: Stacking
    error: float


class LineYardstick(Model):
    """The yardstick of the line made in `folder`: its window lengths in receivers,
    `window_receiver_counts`, the `xmids_m` compared (every `sampled`-th of those every length
    holds), each length's `errors` and `readings` there (every shot to the line's reach, PAC's
    stacking), the `best_window_receiver_count`, and at it each xmid's best `ranges` for each
    stacking; each length's `code_readings` there, of the images the workflow makes, which code
    chooses from; and the line's `reach_m` (None: its traces carry the wave throughout)."""

    folder: Path
    window_receiver_counts: tuple[int, ...]
    xmids_m: tuple[float, ...]
    errors: dict[int, list[float]]
    readings: dict[int, list[RidgeReading]]
    best_window_receiver_count: int
    ranges: dict[str, list[ShotChoice]]
    sampled: int
    code_readings: dict[int, list[RidgeReading]]
    reach_m: float | None = None


class CodeScore(Model):
    """Code's choices on a line: its window length in receivers, `window_receiver_count`, its error
    over the best length's (`length_ratio`), and at each xmid its range's error over the best
    range's at that length (`range_ratios`, PAC's stacking); the errors themselves beside, code's
    and the best's (`length_errors`, `range_errors`), for a bar that allows points too; and the
    same errors on the line's other noise draw (`heldout_length_errors`, `heldout_range_errors`),
    the choices made on the first; and code's `ranges_m` (from each xmid, nearest and farthest;
    None: no bound)."""

    window_receiver_count: int
    length_ratio: float
    range_ratios: list[float]
    length_errors: tuple[float, float]
    range_errors: list[tuple[float, float]]
    heldout_length_errors: tuple[float, float]
    heldout_range_errors: list[tuple[float, float]]
    ranges_m: list[tuple[float | None, float | None]]


class _Line(Model):
    """A line made and read back, with what its images share."""

    made: MadeLine
    records: dict[str, Float32Array]  # each record's traces, as the images read them
    receiver_x_m: Float64Array
    band_hz: tuple[float, float]
    velocity_grid: tuple[float, float, int]  # least and most m/s, and how many
    reach_m: float | None
    measured: dict[str, tuple[Float64Array, Float64Array]]  # each record's offsets and SNRs
    workflow_band_hz: tuple[float, float]  # PACo's preset's, to the records' Nyquist
    workflow_velocity_grid: tuple[float, float, int]

    @property
    def sampling_frequency_hz(self) -> float:
        return self.made.description.record.sampling_frequency_hz


def _prepared(folder: Path) -> _Line:
    """The line made in `folder`, read back with what its images share (a second at most: each
    function reads the line it scores, none kept)."""
    made = read_line(folder)
    description = made.description
    band_hz = source_band_hz(description)
    receiver_x_m = made.receiver_positions_m
    span_m = float(receiver_x_m[-1] - receiver_x_m[0])
    limits = SignalLimits()
    shot_times_s = {shot.record: shot.time_s for shot in made.drew.shots}
    measured = {
        name: found
        for name, stream in made.records.items()
        # From each shot's time in its record, its trigger error, as the line drew it.
        if (
            found := trace_snrs(
                stream,
                limits.min_group_velocity_m_per_s,
                limits.max_group_velocity_m_per_s,
                limits.window_padding_s,
                shot_times_s[name],
            )
        )
        is not None
    }
    reach_m = line_reach(list(measured.values()), limits, span_m)
    shortest = ladder(WINDOW_RECEIVER_COUNTS, receiver_x_m.size)[0]
    probe_frequencies_hz = np.linspace(band_hz[0], band_hz[1], 6)
    under_m_per_s = np.concatenate(
        [
            made.truth.mode_under(
                0,
                float(receiver_x_m[i]),
                float(receiver_x_m[i + shortest - 1]),
                probe_frequencies_hz,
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
    # The workflow's imaging, the preset's (paco.presets) dispersion step: its band, held to the
    # records' Nyquist frequency, and its velocities.
    grid = preset(ProcessingMode.ACTIVE).windows.first(DispersionPhaseShift)
    if grid is None:
        raise ValueError("The active preset images no window")
    workflow_band_hz = (
        grid.min_frequency_hz,
        min(grid.max_frequency_hz, description.record.sampling_frequency_hz / 2),
    )
    workflow_velocity_grid = (
        grid.min_velocity_m_per_s,
        grid.max_velocity_m_per_s,
        grid.velocity_count,
    )
    records = {name: stream.amplitudes for name, stream in made.records.items()}
    return _Line(
        made=made,
        records=records,
        receiver_x_m=receiver_x_m,
        band_hz=band_hz,
        velocity_grid=velocity_grid,
        reach_m=reach_m,
        measured=measured,
        workflow_band_hz=workflow_band_hz,
        workflow_velocity_grid=workflow_velocity_grid,
    )


def _windows_at(line: _Line, window_receiver_count: int, xmids_m: Sequence[float]) -> list[Window]:
    """The line's windows of `window_receiver_count` receivers at `xmids_m` (at_xmid), every shot
    off them out to the line's reach. ValueError where the line has none at an xmid."""
    built = build_windows(line.made.profile, Windowing(receiver_count=window_receiver_count))
    by_xmid = {window.xmid_m: window for window in built}
    windows = []
    for xmid_m in xmids_m:
        window = at_xmid(by_xmid, xmid_m)
        if window is None:
            raise ValueError(
                f"The line has no window of {window_receiver_count} receivers at {xmid_m:g} m"
            )
        if line.reach_m is not None:
            window = with_shot_range(window, line.made.profile, None, line.reach_m)
        windows.append(window)
    return windows


def _image(
    line: _Line, window: Window, stacking: Stacking | None = None, *, passive_active: bool = False
) -> WindowImage | None:
    return window_image(
        line.records,
        line.receiver_x_m,
        window,
        line.sampling_frequency_hz,
        line.band_hz,
        line.velocity_grid,
        stacking,
        passive_active=passive_active,
    )


def _workflow_image(line: _Line, window: Window) -> WindowImage | None:
    """The window's image as the workflow makes it: PAC's grid, PAC's stacking."""
    return window_image(
        line.records,
        line.receiver_x_m,
        window,
        line.sampling_frequency_hz,
        line.workflow_band_hz,
        line.workflow_velocity_grid,
    )


def _error(line: _Line, window: Window, image: WindowImage | None) -> float:
    if image is None:
        return 1.0
    window_x_m = line.receiver_x_m[np.array(window.receiver_indices)]
    true_velocities_m_per_s = line.made.truth.mode_under(
        0, float(window_x_m[0]), float(window_x_m[-1]), image.frequencies_hz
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
    """The shot range of `window` whose image with `stacking` errs least, of those `_ranges` gives
    (the first of them on a tie)."""
    receivers = line.made.description.receivers
    assert receivers is not None  # a made line's: sigpipe makes none without
    window_span_m = (window_receiver_count - 1) * receiver_spacing_m(receivers)
    return min(
        (
            _range_choice(line, window, low_m, high_m, stacking)
            for low_m, high_m in _ranges(window_span_m, line.reach_m)
        ),
        key=lambda choice: choice.error,
    )


def _range_choice(
    line: _Line, window: Window, low_m: float | None, high_m: float | None, stacking: Stacking
) -> ShotChoice:
    """`window` with its shots between `low_m` and `high_m` from it (None: no bound), imaged with
    `stacking`, and its error."""
    ranged = with_shot_range(window, line.made.profile, low_m, high_m)
    return ShotChoice(
        xmid_m=window.xmid_m,
        min_distance_m=low_m,
        max_distance_m=high_m,
        stacking=stacking,
        error=_error(line, ranged, _image(line, ranged, stacking)),
    )


def yardstick(folder: Path, sample: int = 1) -> LineYardstick:
    """The yardstick of the line made in `folder`, every `sample`-th of the xmids every length
    holds (the module says how)."""
    line = _prepared(folder)
    window_receiver_counts = ladder(WINDOW_RECEIVER_COUNTS, line.receiver_x_m.size)
    longest = build_windows(line.made.profile, Windowing(receiver_count=window_receiver_counts[-1]))
    xmids_m = tuple(sorted(window.xmid_m for window in longest))[::sample]
    windows_by_count = {
        window_receiver_count: _windows_at(line, window_receiver_count, xmids_m)
        for window_receiver_count in window_receiver_counts
    }
    errors: dict[int, list[float]] = {}
    readings: dict[int, list[RidgeReading]] = {}
    code_readings: dict[int, list[RidgeReading]] = {}
    for window_receiver_count in window_receiver_counts:
        windows = windows_by_count[window_receiver_count]
        images = [_image(line, window) for window in windows]
        errors[window_receiver_count] = [
            _error(line, window, image) for window, image in zip(windows, images, strict=True)
        ]
        readings[window_receiver_count] = [read_ridge(image) for image in images]
        code_readings[window_receiver_count] = [
            read_ridge(_workflow_image(line, window)) for window in windows
        ]
    means = {
        window_receiver_count: float(np.mean(errors[window_receiver_count]))
        for window_receiver_count in window_receiver_counts
    }
    best = min(
        window_receiver_counts,
        key=lambda window_receiver_count: (means[window_receiver_count], window_receiver_count),
    )
    ranges = {
        stacking: [_best_range(line, window, best, stacking) for window in windows_by_count[best]]
        for stacking in ACTIVE_STACKINGS
    }
    return LineYardstick(
        folder=folder,
        window_receiver_counts=window_receiver_counts,
        xmids_m=xmids_m,
        errors=errors,
        readings=readings,
        best_window_receiver_count=best,
        ranges=ranges,
        sampled=sample,
        code_readings=code_readings,
        reach_m=line.reach_m,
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
    windows = _windows_at(line, window_receiver_count, xmids_m)
    return float(np.mean([_error(line, window, _image(line, window)) for window in windows]))


def records_error(
    folder: Path, steps_of: Callable[[str], Pipeline], *, passive_active: bool = False
) -> float:
    """Mode 0's mean error on the images of the line made in `folder`, each record run through
    its steps, `steps_of(<its file's name>)` (nothing saved nor drawn): at the sheet's window
    length (sheet_window_receiver_count), at each of its xmids, every shot out to the line's
    reach; `passive_active`, its shots imaged through their correlations, those the workflow
    keeps (passive_active_range)."""
    line = _prepared(folder)
    records: dict[str, Float32Array] = {}
    for name, stream in line.made.records.items():
        steps = steps_of(name)
        computing = tuple(step for step in steps.steps if not isinstance(step, Save | Plot))
        (made,) = steps.replace(steps=computing).run([stream])
        records[name] = np.asarray(made.amplitudes, np.float32)
    scored = line.replace(records=records)
    count = sheet_window_receiver_count(line.receiver_x_m.size)
    built = build_windows(line.made.profile, Windowing(receiver_count=count))
    windows = _windows_at(line, count, [window.xmid_m for window in built])
    if passive_active:
        windows = [passive_active_range(window, line.made.profile) for window in windows]
    return float(
        np.mean(
            [
                _error(scored, window, _image(scored, window, passive_active=passive_active))
                for window in windows
            ]
        )
    )


def code_score(folder: Path, stick: LineYardstick, held_out: Path) -> CodeScore:
    """Code's choices on the line made in `folder`, scored against its yardstick `stick`, and again
    on `held_out`, the same line drawn with other noise (the module says how; `folder` itself for
    a clean line, which draws no noise: its other draw is itself). The first draw is let go before
    the other is read: one line's records at a time."""
    line = _prepared(folder)
    window_receiver_count = choose_line_length(stick.code_readings)
    means = {count: float(np.mean(stick.errors[count])) for count in stick.window_receiver_counts}
    ratio = scoring.length_ratio(means, window_receiver_count)
    length_errors = (means[window_receiver_count], means[stick.best_window_receiver_count])
    ratios: list[float] = []
    errors: list[tuple[float, float]] = []
    # Each xmid's two ranges, code's and the best's at code's length, to score on the other draw.
    chosen: list[tuple[tuple[float | None, float | None], tuple[float | None, float | None]]]
    chosen = []
    windows = _windows_at(line, window_receiver_count, stick.xmids_m)
    span_m = float(line.receiver_x_m[-1] - line.receiver_x_m[0])
    fixed = ACTIVE_STACKINGS[0]
    for i, window in enumerate(windows):
        ranged = window_range(
            window, line.made.profile, stick.code_readings[window_receiver_count][i],
            _window_measured(line, window), SignalLimits().reach_snr_db, span_m / 15,
            line.reach_m,
        )  # fmt: skip
        error = _error(line, ranged, _image(line, ranged))
        best = (
            stick.ranges[fixed][i]
            if window_receiver_count == stick.best_window_receiver_count
            else _best_range(line, window, window_receiver_count, fixed)
        )
        ratios.append(scoring.error_ratio(error, best.error))
        errors.append((error, best.error))
        chosen.append(
            (
                (ranged.min_distance_m, ranged.max_distance_m),
                (best.min_distance_m, best.max_distance_m),
            )
        )
    if held_out == folder:
        other = line
    else:
        del line  # one line's records at a time
        other = _prepared(held_out)
    heldout_lengths = (
        _mean_error(other, window_receiver_count, stick.xmids_m),
        _mean_error(other, stick.best_window_receiver_count, stick.xmids_m),
    )
    heldout: list[tuple[float, float]] = []
    others = _windows_at(other, window_receiver_count, stick.xmids_m)
    for there, (code_range_m, best_range_m) in zip(others, chosen, strict=True):
        code_there = with_shot_range(there, other.made.profile, *code_range_m)
        best_there = with_shot_range(there, other.made.profile, *best_range_m)
        heldout.append(
            (
                _error(other, code_there, _image(other, code_there)),
                _error(other, best_there, _image(other, best_there)),
            )
        )
    return CodeScore(
        window_receiver_count=window_receiver_count,
        length_ratio=ratio,
        range_ratios=ratios,
        length_errors=length_errors,
        range_errors=errors,
        heldout_length_errors=heldout_lengths,
        heldout_range_errors=heldout,
        ranges_m=[code_range_m for code_range_m, _ in chosen],
    )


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
        return close or scoring.error_ratio(code, best) <= within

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

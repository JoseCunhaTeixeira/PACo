"""The yardstick of the window length and the shot ranges: at the windows of a synthetic profile,
the best image the data allow, scored by the truth (scoring.ridge_error), and code's choices scored
against it.

A profile's windows are compared at the xmids every length of the ladder holds (those of its longest
length, each length's window there the one paco.synthetic.windows.at_xmid finds; the lengths the
workflow tries, paco.assistant.profile.ladder: up to half the profile's receivers), so that no
length is favoured by the number of its windows, every `sample`-th of them:
- each length's image at each xmid, with every shot off the window out to the profile's reach
  (sigpipe's snr_reach) and PAC's stacking; the best single length the one whose mean error is the
  least (the shorter on a tie);
- at that length, each xmid's nearest and farthest shot searched over a grid of the window's
  length (NEARER, FARTHER), with PAC's stacking and with the other (images.ACTIVE_STACKINGS): each
  xmid's best range for each stacking.

Code's choices (code_score) are made as the code chooses a length and the shot ranges, on images on
the grid of PACo's preset (its band to the records' Nyquist, its velocities; paco.synthetic.images,
the window's geometry read; the profile's grid and each window's band not scored here): the length
choose_profile_length takes from their readings, then at each xmid the range the workflow sets
(paco.synthetic.windows: window_range, the profile's reach where the window's own traces carry the
wave throughout). They are scored against the best length (scoring.length_ratio) and each xmid's
best range at that length, PAC's stacking; and, so that the best is not flattered by its own noise
(the least of many tries is partly the luckiest), both are scored again on the same profile drawn
with other noise (its description's noise.draw), the choices made on the first draw.

The profiles are the ones modeled (paco.synthetic.profiles.model_synthetic_profile) in their
folders: modeling one takes minutes, so the yardstick reads them and models nothing.

The yardstick's images' band is the wavelet's and their velocities cover the true mode 0 under the
profile's windows with room: the harness's grid, the same for every image it scores, not a setting
chosen for the profile."""

import math
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np
from sigpipe.algorithms.acquisition.windowing import build_windows
from sigpipe.algorithms.measures.signal import profile_reach
from sigpipe.algorithms.measures.traces import trace_snrs
from sigpipe.applications.profile.modeling import receiver_spacing_m
from sigpipe.applications.profile.processing import ProcessingMode
from sigpipe.objects.acquisition.window import Window, Windowing
from sigpipe.objects.measures.limits import SignalLimits
from sigpipe.objects.model import Float32Array, Float64Array, Model
from sigpipe.pipelines.pipeline import Pipeline
from sigpipe.pipelines.steps.dispersion import DispersionPhaseShift
from sigpipe.pipelines.steps.files import Plot, Save

from paco.assistant.profile import ladder
from paco.presets import preset
from paco.synthetic import scoring
from paco.synthetic.images import ACTIVE_STACKINGS, Stacking, WindowImage, window_image
from paco.synthetic.library import sheet_window_receiver_count
from paco.synthetic.profiles import SyntheticProfile, read_synthetic_profile, source_band_hz
from paco.synthetic.reading import RidgeReading, choose_profile_length, read_ridge
from paco.synthetic.windows import (
    at_xmid,
    passive_active_range,
    window_range,
    with_shot_range,
)

# The nearest and farthest shot searched, times the window's span (m); None: no nearest, and the
# profile's reach for the farthest.
NEARER: tuple[float | None, ...] = (None, 0.25, 0.5, 1.0, 2.0)
FARTHER: tuple[float | None, ...] = (1.0, 2.0, 4.0, None)
# How many velocities an image holds, and their room about the true mode 0 under the profile's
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


class ProfileYardstick(Model):
    """The yardstick of the profile modeled in `folder`: its window lengths in receivers,
    `window_receiver_counts`, the `xmids_m` compared (every `sampled`-th of those every length
    holds), each length's `errors` and `readings` there (every shot to the profile's reach, PAC's
    stacking), the `best_window_receiver_count`, and at it each xmid's best `ranges` for each
    stacking; each length's `code_readings` there, of the images the workflow makes, which code
    chooses from; and the profile's `reach_m` (None: its traces carry the wave throughout)."""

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
    """Code's choices on a profile: its window length in receivers, `window_receiver_count`, its
    error over the best length's (`length_ratio`), and at each xmid its range's error over the best
    range's at that length (`range_ratios`, PAC's stacking); the errors themselves beside, code's
    and the best's (`length_errors`, `range_errors`), for a bar that allows points too; and the
    same errors on the profile's other noise draw (`heldout_length_errors`, `heldout_range_errors`),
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


class _Profile(Model):
    """A profile modeled and read back, with what its images share."""

    synthetic: SyntheticProfile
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
        return self.synthetic.description.record.sampling_frequency_hz


def _prepared(folder: Path) -> _Profile:
    """The profile modeled in `folder`, read back with what its images share (a second at most: each
    function reads the profile it scores, none kept)."""
    synthetic = read_synthetic_profile(folder)
    description = synthetic.description
    band_hz = source_band_hz(description)
    receiver_x_m = synthetic.receiver_positions_m
    span_m = float(receiver_x_m[-1] - receiver_x_m[0])
    limits = SignalLimits()
    shot_times_s = {shot.record: shot.time_s for shot in synthetic.drew.shots}
    measured = {
        name: found
        for name, stream in synthetic.records.items()
        # From each shot's time in its record, its trigger error, as the profile drew it.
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
    reach_m = profile_reach(list(measured.values()), limits, span_m)
    shortest = ladder(receiver_x_m.size)[0]
    probe_frequencies_hz = np.linspace(band_hz[0], band_hz[1], 6)
    under_m_per_s = np.concatenate(
        [
            synthetic.truth.mode_under(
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
    records = {name: stream.amplitudes for name, stream in synthetic.records.items()}
    return _Profile(
        synthetic=synthetic,
        records=records,
        receiver_x_m=receiver_x_m,
        band_hz=band_hz,
        velocity_grid=velocity_grid,
        reach_m=reach_m,
        measured=measured,
        workflow_band_hz=workflow_band_hz,
        workflow_velocity_grid=workflow_velocity_grid,
    )


def _windows_at(
    profile: _Profile, window_receiver_count: int, xmids_m: Sequence[float]
) -> list[Window]:
    """The profile's windows of `window_receiver_count` receivers at `xmids_m` (at_xmid), every shot
    off them out to the profile's reach. ValueError where the profile has none at an xmid."""
    built = build_windows(
        profile.synthetic.profile, Windowing(receiver_count=window_receiver_count)
    )
    by_xmid = {window.xmid_m: window for window in built}
    windows = []
    for xmid_m in xmids_m:
        window = at_xmid(by_xmid, xmid_m)
        if window is None:
            raise ValueError(
                f"The profile has no window of {window_receiver_count} receivers at {xmid_m:g} m"
            )
        if profile.reach_m is not None:
            window = with_shot_range(window, profile.synthetic.profile, None, profile.reach_m)
        windows.append(window)
    return windows


def _image(
    profile: _Profile,
    window: Window,
    stacking: Stacking | None = None,
    *,
    passive_active: bool = False,
) -> WindowImage | None:
    return window_image(
        profile.records,
        profile.receiver_x_m,
        window,
        profile.sampling_frequency_hz,
        profile.band_hz,
        profile.velocity_grid,
        stacking,
        passive_active=passive_active,
    )


def _workflow_image(profile: _Profile, window: Window) -> WindowImage | None:
    """The window's image as the workflow makes it: PAC's grid, PAC's stacking."""
    return window_image(
        profile.records,
        profile.receiver_x_m,
        window,
        profile.sampling_frequency_hz,
        profile.workflow_band_hz,
        profile.workflow_velocity_grid,
    )


def _error(profile: _Profile, window: Window, image: WindowImage | None) -> float:
    if image is None:
        return 1.0
    window_x_m = profile.receiver_x_m[np.array(window.receiver_indices)]
    true_velocities_m_per_s = profile.synthetic.truth.mode_under(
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
    profile: _Profile, window: Window, window_receiver_count: int, stacking: Stacking
) -> ShotChoice:
    """The shot range of `window` whose image with `stacking` errs least, of those `_ranges` gives
    (the first of them on a tie)."""
    receivers = profile.synthetic.description.receivers
    assert receivers is not None  # a modeled profile's: sigpipe models none without
    window_span_m = (window_receiver_count - 1) * receiver_spacing_m(receivers)
    return min(
        (
            _range_choice(profile, window, low_m, high_m, stacking)
            for low_m, high_m in _ranges(window_span_m, profile.reach_m)
        ),
        key=lambda choice: choice.error,
    )


def _range_choice(
    profile: _Profile, window: Window, low_m: float | None, high_m: float | None, stacking: Stacking
) -> ShotChoice:
    """`window` with its shots between `low_m` and `high_m` from it (None: no bound), imaged with
    `stacking`, and its error."""
    ranged = with_shot_range(window, profile.synthetic.profile, low_m, high_m)
    return ShotChoice(
        xmid_m=window.xmid_m,
        min_distance_m=low_m,
        max_distance_m=high_m,
        stacking=stacking,
        error=_error(profile, ranged, _image(profile, ranged, stacking)),
    )


def yardstick(folder: Path, sample: int = 1) -> ProfileYardstick:
    """The yardstick of the profile modeled in `folder`, every `sample`-th of the xmids every length
    holds (the module says how)."""
    profile = _prepared(folder)
    window_receiver_counts = ladder(profile.receiver_x_m.size)
    longest = build_windows(
        profile.synthetic.profile, Windowing(receiver_count=window_receiver_counts[-1])
    )
    xmids_m = tuple(sorted(window.xmid_m for window in longest))[::sample]
    windows_by_count = {
        window_receiver_count: _windows_at(profile, window_receiver_count, xmids_m)
        for window_receiver_count in window_receiver_counts
    }
    errors: dict[int, list[float]] = {}
    readings: dict[int, list[RidgeReading]] = {}
    code_readings: dict[int, list[RidgeReading]] = {}
    for window_receiver_count in window_receiver_counts:
        windows = windows_by_count[window_receiver_count]
        images = [_image(profile, window) for window in windows]
        errors[window_receiver_count] = [
            _error(profile, window, image) for window, image in zip(windows, images, strict=True)
        ]
        readings[window_receiver_count] = [read_ridge(image) for image in images]
        code_readings[window_receiver_count] = [
            read_ridge(_workflow_image(profile, window)) for window in windows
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
        stacking: [
            _best_range(profile, window, best, stacking) for window in windows_by_count[best]
        ]
        for stacking in ACTIVE_STACKINGS
    }
    return ProfileYardstick(
        folder=folder,
        window_receiver_counts=window_receiver_counts,
        xmids_m=xmids_m,
        errors=errors,
        readings=readings,
        best_window_receiver_count=best,
        ranges=ranges,
        sampled=sample,
        code_readings=code_readings,
        reach_m=profile.reach_m,
    )


def _window_measured(profile: _Profile, window: Window) -> list[tuple[np.ndarray, np.ndarray]]:
    """Each of the window's records' offsets and SNRs at the window's receivers alone."""
    indices = np.array(window.receiver_indices)
    return [
        (profile.measured[name][0][indices], profile.measured[name][1][indices])
        for name in window.records
        if name in profile.measured
    ]


def _mean_error(profile: _Profile, window_receiver_count: int, xmids_m: Sequence[float]) -> float:
    """The mean error at `xmids_m` of the profile's windows of `window_receiver_count` receivers,
    every shot to its reach."""
    windows = _windows_at(profile, window_receiver_count, xmids_m)
    return float(np.mean([_error(profile, window, _image(profile, window)) for window in windows]))


def records_error(
    folder: Path, steps_of: Callable[[str], Pipeline], *, passive_active: bool = False
) -> float:
    """Mode 0's mean error on the images of the profile modeled in `folder`, each record run through
    its steps, `steps_of(<its file's name>)` (nothing saved nor drawn): at the sheet's window
    length (sheet_window_receiver_count), at each of its xmids, every shot out to the profile's
    reach; `passive_active`, its shots imaged through their correlations, those the workflow
    keeps (passive_active_range)."""
    profile = _prepared(folder)
    records: dict[str, Float32Array] = {}
    for name, stream in profile.synthetic.records.items():
        steps = steps_of(name)
        computing = tuple(step for step in steps.steps if not isinstance(step, Save | Plot))
        (made,) = steps.replace(steps=computing).run([stream])
        records[name] = np.asarray(made.amplitudes, np.float32)
    scored = profile.replace(records=records)
    count = sheet_window_receiver_count(profile.receiver_x_m.size)
    built = build_windows(profile.synthetic.profile, Windowing(receiver_count=count))
    windows = _windows_at(profile, count, [window.xmid_m for window in built])
    if passive_active:
        windows = [passive_active_range(window, profile.synthetic.profile) for window in windows]
    return float(
        np.mean(
            [
                _error(scored, window, _image(scored, window, passive_active=passive_active))
                for window in windows
            ]
        )
    )


def code_score(folder: Path, stick: ProfileYardstick, held_out: Path) -> CodeScore:
    """Code's choices on the profile modeled in `folder`, scored against its yardstick `stick`, and
    again on `held_out`, the same profile drawn with other noise (the module says how; `folder`
    itself for a clean profile, which draws no noise: its other draw is itself). The first draw is
    let go before the other is read: one profile's records at a time."""
    profile = _prepared(folder)
    window_receiver_count = choose_profile_length(stick.code_readings)
    means = {count: float(np.mean(stick.errors[count])) for count in stick.window_receiver_counts}
    ratio = scoring.length_ratio(means, window_receiver_count)
    length_errors = (means[window_receiver_count], means[stick.best_window_receiver_count])
    ratios: list[float] = []
    errors: list[tuple[float, float]] = []
    # Each xmid's two ranges, code's and the best's at code's length, to score on the other draw.
    chosen: list[tuple[tuple[float | None, float | None], tuple[float | None, float | None]]]
    chosen = []
    windows = _windows_at(profile, window_receiver_count, stick.xmids_m)
    span_m = float(profile.receiver_x_m[-1] - profile.receiver_x_m[0])
    fixed = ACTIVE_STACKINGS[0]
    for i, window in enumerate(windows):
        ranged = window_range(
            window, profile.synthetic.profile, stick.code_readings[window_receiver_count][i],
            _window_measured(profile, window), SignalLimits().reach_snr_db, span_m / 15,
            profile.reach_m,
        )  # fmt: skip
        error = _error(profile, ranged, _image(profile, ranged))
        best = (
            stick.ranges[fixed][i]
            if window_receiver_count == stick.best_window_receiver_count
            else _best_range(profile, window, window_receiver_count, fixed)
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
        other = profile
    else:
        del profile  # one profile's records at a time
        other = _prepared(held_out)
    heldout_lengths = (
        _mean_error(other, window_receiver_count, stick.xmids_m),
        _mean_error(other, stick.best_window_receiver_count, stick.xmids_m),
    )
    heldout: list[tuple[float, float]] = []
    others = _windows_at(other, window_receiver_count, stick.xmids_m)
    for there, (code_range_m, best_range_m) in zip(others, chosen, strict=True):
        code_there = with_shot_range(there, other.synthetic.profile, *code_range_m)
        best_there = with_shot_range(there, other.synthetic.profile, *best_range_m)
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
    """The fractions of profiles whose length, and of xmids whose range, lie within `within` times
    the best's error, or (`points` given) within `points` of it; on the profiles' other noise draws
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
        "profiles_within": float(np.mean(lengths)) if lengths else math.nan,
        "xmids_within": float(np.mean(ranges)) if ranges else math.nan,
    }

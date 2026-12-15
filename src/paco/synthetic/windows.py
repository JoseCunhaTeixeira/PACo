"""The shot ranges and window lengths step 1's yardstick compares (paco.synthetic.yardstick), as
step 1 of the fresh workflow set them: the lengths up to half the line's receivers, a window's own
shot range from its image's reading (paco.synthetic.reading) and its own traces' reach, a
passive-active window's shots one to two window lengths away."""

from collections.abc import Mapping, Sequence

import numpy as np
from sigpipe.algorithms.acquisition.windowing import Geometry, apply_exclusions, window_shots
from sigpipe.applications.line.folder import XMID_MARGIN_M
from sigpipe.objects.acquisition.profile import Profile
from sigpipe.objects.acquisition.window import Exclusions, Window

from paco.synthetic.reading import RidgeReading, farthest_shot, nearest_shot


def at_xmid[T](by_xmid: Mapping[float, T], xmid_m: float) -> T | None:
    """What `by_xmid` (by window xmid, m) holds for the window at `xmid_m`: the value of the xmid
    within sigpipe's XMID_MARGIN_M of it (an xmid read back from its window's folder is one);
    None where none is."""
    return next(
        (value for key_m, value in by_xmid.items() if abs(key_m - xmid_m) <= XMID_MARGIN_M), None
    )


def ladder(window_receiver_counts: Sequence[int], line_receiver_count: int) -> tuple[int, ...]:
    """The window lengths of `window_receiver_counts` a line of `line_receiver_count` receivers
    tries, shortest first: those up to half its receivers, longer ones losing the lateral detail
    the line was shot for; a line too short for any, the shortest that fits it."""
    fits = sorted(count for count in window_receiver_counts if count <= line_receiver_count)
    return tuple(count for count in fits if count <= line_receiver_count // 2) or tuple(fits[:1])


def with_shot_range(
    window: Window,
    profile: Profile,
    min_distance_m: float | None,
    max_distance_m: float | None,
) -> Window:
    """`window` with the shots build_windows keeps at the bounds `min_distance_m` and
    `max_distance_m` (from its middle; None: no bound), the bounds recorded on it: a window's own
    shot range, its receivers and middle unchanged. Its receiver_indices_by_record go, made for
    its former records: exclusions are applied after it."""
    receivers = tuple(profile.receivers[i] for i in window.receiver_indices)
    records, acquisitions = window_shots(
        profile, receivers, window.xmid_m, min_distance_m, max_distance_m
    )
    return window.replace(
        records=tuple(records),
        acquisitions=tuple(acquisitions),
        receiver_indices_by_record=None,
        min_distance_m=min_distance_m,
        max_distance_m=max_distance_m,
    )


def window_range(
    window: Window,
    profile: Profile,
    reading: RidgeReading,
    own: Sequence[tuple[np.ndarray, np.ndarray]],
    threshold_db: float,
    bin_m: float,
    line_far_m: float | None,
    *,
    exclusions: Exclusions | None = None,
    geometry: Geometry = "per_record",
) -> Window:
    """`window` with its own shot range (with_shot_range): its nearest shot from its image's
    `reading` (nearest_shot), its farthest how far its own traces still carry the wave
    (farthest_shot, sigpipe's snr_reach on `own`, each of its records' offsets and SNRs at its
    receivers, binned every `bin_m` m), `line_far_m` where they never fall under `threshold_db`. A
    range that would leave it no shot the run's `exclusions` keep (its records shared as
    `geometry` shares them) leaves `window` as it is."""
    far_m = farthest_shot(own, threshold_db, bin_m) if own else None
    ranged = with_shot_range(
        window, profile, nearest_shot(reading), far_m if far_m is not None else line_far_m
    )
    return _kept(ranged, window, exclusions, geometry)


def passive_active_range(
    window: Window,
    profile: Profile,
    *,
    exclusions: Exclusions | None = None,
    geometry: Geometry = "shared",
) -> Window:
    """A passive-active `window` (its shots imaged through their correlations) with its own shot
    range (with_shot_range): its shots one to two window lengths from its middle, the best range
    on the step-1 library (its image worse there with nearer or farther shots). A range that
    would leave it no shot the run's `exclusions` keep (its records shared as `geometry` shares
    them) leaves `window` as it is."""
    x_m = [profile.receivers[i].x_m for i in window.receiver_indices]
    span_m = max(x_m) - min(x_m)
    return _kept(with_shot_range(window, profile, span_m, 2 * span_m), window, exclusions, geometry)


def _kept(
    ranged: Window, window: Window, exclusions: Exclusions | None, geometry: Geometry
) -> Window:
    """`ranged`, or `window` as it is where `ranged` holds no shot the run's `exclusions` keep."""
    usable = bool(ranged.records) and (
        exclusions is None or apply_exclusions(ranged, exclusions, geometry) is not None
    )
    return ranged if usable else window

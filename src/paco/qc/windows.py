"""A line's windows as the workflow sets them: the lengths a line tries, and each window's own
shot range, its nearest and farthest shot."""

from collections.abc import Iterable, Sequence

import numpy as np
from sigpipe.algorithms.windowing import apply_exclusions
from sigpipe.algorithms.windowing.building import Geometry, window_shots
from sigpipe.base.profile import Profile
from sigpipe.base.window import Exclusions, MASWWindow
from sigpipe.dataio.run import WindowOutcome

from paco.qc.reading import RidgeReading, farthest_shot, nearest_shot


def ladder(lengths: Sequence[int], receivers: int) -> tuple[int, ...]:
    """The window lengths of `lengths` (receivers) a line of `receivers` receivers tries, shortest
    first: those up to half its receivers, longer ones losing the lateral detail the line was shot
    for; a line too short for any, the shortest that fits it."""
    fits = sorted(length for length in lengths if length <= receivers)
    return tuple(length for length in fits if length <= receivers // 2) or tuple(fits[:1])


def own_ranges(
    windows: Iterable[MASWWindow], profile: Profile, outcomes: Iterable[WindowOutcome]
) -> dict[str, MASWWindow]:
    """`windows` by folder (xmid_<x>), each whose outcome in the run (`outcomes`, run.json's
    windows) records its own shot range with that range (with_shot_range)."""
    own = {
        outcome.folder: (outcome.distance_min, outcome.distance_max)
        for outcome in outcomes
        if outcome.distance_min is not None or outcome.distance_max is not None
    }
    by_folder: dict[str, MASWWindow] = {}
    for window in windows:
        folder = f"xmid_{window.xmid:.2f}"
        by_folder[folder] = (
            with_shot_range(window, profile, *own[folder]) if folder in own else window
        )
    return by_folder


def with_shot_range(
    window: MASWWindow,
    profile: Profile,
    distance_min: float | None,
    distance_max: float | None,
) -> MASWWindow:
    """`window` with the shots build_windows keeps at the bounds `distance_min` and `distance_max`
    (m from its middle; None: no bound), the bounds recorded on it: a window's own shot range, its
    receivers and middle unchanged. Its record_receivers go, made for its former records:
    exclusions are applied after it."""
    receivers = tuple(profile.receivers[i] for i in window.receiver_indices)
    files, acquisitions = window_shots(profile, receivers, window.xmid, distance_min, distance_max)
    return window.model_copy(
        update={
            "selected_files": files,
            "acquisitions": acquisitions,
            "record_receivers": None,
            "distance_min": distance_min,
            "distance_max": distance_max,
        }
    )


def window_range(
    window: MASWWindow,
    profile: Profile,
    reading: RidgeReading,
    own: Sequence[tuple[np.ndarray, np.ndarray]],
    threshold_db: float,
    bin_m: float,
    line_far: float | None,
    *,
    exclusions: Exclusions | None = None,
    geometry: Geometry = "per_record",
) -> MASWWindow:
    """`window` with its own shot range (with_shot_range): its nearest shot from its image's
    `reading` (nearest_shot), its farthest how far its own traces still carry the wave
    (farthest_shot, G1's rule on `own`, each of its records' offsets and SNRs at its receivers,
    binned every `bin_m` m), `line_far` where they never fall under `threshold_db`. A range that
    would leave it no shot the run's `exclusions` keep (its records shared as `geometry` shares
    them) leaves `window` as it is."""
    far = farthest_shot(own, threshold_db, bin_m) if own else None
    ranged = with_shot_range(
        window, profile, nearest_shot(reading), far if far is not None else line_far
    )
    return _kept(ranged, window, exclusions, geometry)


def passive_active_range(
    window: MASWWindow,
    profile: Profile,
    *,
    exclusions: Exclusions | None = None,
    geometry: Geometry = "shared",
) -> MASWWindow:
    """A passive-active `window` (its shots imaged through their correlations) with its own shot
    range (with_shot_range): its shots one to two window lengths from its middle, the best range
    on the step-1 library (its image worse there with nearer or farther shots). A range that
    would leave it no shot the run's `exclusions` keep (its records shared as `geometry` shares
    them) leaves `window` as it is."""
    x = [profile.receivers[i].x for i in window.receiver_indices]
    span = max(x) - min(x)
    return _kept(with_shot_range(window, profile, span, 2 * span), window, exclusions, geometry)


def _kept(
    ranged: MASWWindow, window: MASWWindow, exclusions: Exclusions | None, geometry: Geometry
) -> MASWWindow:
    """`ranged`, or `window` as it is where `ranged` holds no shot the run's `exclusions` keep."""
    usable = bool(ranged.selected_files) and (
        exclusions is None or apply_exclusions(ranged, exclusions, geometry) is not None
    )
    return ranged if usable else window

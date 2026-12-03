"""A window's own shot range: the workflow sets each window's nearest and farthest shot."""

from sigpipe.masw.profiles import Profile
from sigpipe.masw.windows.building import window_shots
from sigpipe.masw.windows.models import MASWWindow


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

"""A passive line's segments: their length follows the window's span, the slowest wave crossing
the window SEGMENT_CROSSINGS times in a segment, end to end (sized_slicing)."""

from sigpipe.objects.acquisition.profile import Profile
from sigpipe.objects.measures.limits import SignalLimits

# The segments' length, end to end, in times the slowest wave (SignalLimits' slowest group
# velocity) takes to cross the window's receivers.
SEGMENT_CROSSINGS = 10.0
LIMITS = SignalLimits()
# The segments' settings sized_slicing sizes.
SEGMENT_DURATION_SETTING = "SliceSegments.segment_duration_s"
SEGMENT_STEP_SETTING = "SliceSegments.segment_step_s"


def sized_slicing(window_receiver_count: int, profile: Profile) -> dict[str, float]:
    """The segments for windows of `window_receiver_count` receivers, as settings: end to end, as
    long as the slowest wave takes to cross such a window SEGMENT_CROSSINGS times, within a tenth
    of a second and the shortest record."""
    shortest_s = min(record.duration_s for record in profile.records)
    crossing_s = (
        (window_receiver_count - 1)
        * profile.receiver_spacing_m
        / (LIMITS.min_group_velocity_m_per_s)
    )
    segment_s = min(max(round(SEGMENT_CROSSINGS * crossing_s, 2), 0.1), shortest_s)
    return {SEGMENT_DURATION_SETTING: segment_s, SEGMENT_STEP_SETTING: segment_s}

"""A passive profile's segments: their length follows the window's span, the slowest wave crossing
the window a number of times in a segment (SEGMENT_CROSSINGS the usual), end to end
(segment_settings)."""

from sigpipe.objects.measures.limits import SignalLimits

# The segments' length, end to end, in times the slowest wave (SignalLimits' slowest group
# velocity) takes to cross the window's receivers.
SEGMENT_CROSSINGS = 10
LIMITS = SignalLimits()
# The shortest segment, s.
MIN_SEGMENT_S = 0.1
# The segments' settings.
SEGMENT_DURATION_SETTING = "SliceSegments.segment_duration_s"
SEGMENT_STEP_SETTING = "SliceSegments.segment_step_s"


def segment_settings(
    window_length_m: float, shortest_record_s: float, crossings: int = SEGMENT_CROSSINGS
) -> dict[str, float]:
    """The segments for windows `window_length_m` long, as settings: end to end, as long as the
    slowest wave takes to cross such a window `crossings` times, to the hundredth of a second,
    within MIN_SEGMENT_S and the shortest record (`shortest_record_s`)."""
    crossing_s = window_length_m / LIMITS.min_group_velocity_m_per_s
    segment_s = min(max(round(crossings * crossing_s, 2), MIN_SEGMENT_S), shortest_record_s)
    return {SEGMENT_DURATION_SETTING: segment_s, SEGMENT_STEP_SETTING: segment_s}

"""A passive profile's segments, sized by its windows' span: the slowest wave crossing the window a
number of times in a segment."""

from paco.assistant.slicing import segment_settings


def test_a_segment_lasts_the_slowest_wave_s_crossings_of_the_window() -> None:
    # 10 crossings of 18 m at 80 m/s.
    assert segment_settings(18.0, 120.0) == {
        "SliceSegments.segment_duration_s": 2.25,
        "SliceSegments.segment_step_s": 2.25,
    }
    # 3 crossings, to the hundredth of a second.
    assert segment_settings(18.0, 120.0, 3)["SliceSegments.segment_duration_s"] == 0.68
    # Never longer than the shortest record, nor under a tenth of a second.
    assert segment_settings(18.0, 1.5)["SliceSegments.segment_duration_s"] == 1.5
    assert segment_settings(1.0, 120.0, 3)["SliceSegments.segment_duration_s"] == 0.1

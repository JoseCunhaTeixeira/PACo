"""A passive line's segments, sized by its windows' span."""

from sigpipe.objects.acquisition.profile import Profile, ProfileKind, Record
from sigpipe.objects.coordinate import Coordinate

from paco.assistant.slicing import sized_slicing


def test_a_passive_lines_segments_take_the_slowest_wave_ten_crossings_of_its_windows() -> None:
    receivers = tuple(Coordinate(x_m=1.5 * index, y_m=0.0, z_m=0.0) for index in range(24))
    record = Record(
        name="1.dat",
        trace_count=24,
        sampling_frequency_hz=500.0,
        duration_s=120.0,
        source=None,
        trigger_time_s=None,
    )
    profile = Profile(
        name="passive",
        kind=ProfileKind.PASSIVE,
        records=(record,),
        receivers=receivers,
        trace_indices=tuple(range(24)),
    )

    # 10 crossings of 12 spacings of 1.5 m at 80 m/s.
    assert sized_slicing(13, profile) == {
        "SliceSegments.segment_duration_s": 2.25,
        "SliceSegments.segment_step_s": 2.25,
    }

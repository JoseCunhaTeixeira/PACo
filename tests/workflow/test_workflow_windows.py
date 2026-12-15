"""A line's windows: its length, every length of the ladder up to half the line imaged and read,
the one read clean at the most xmids kept; each window's own shot range."""

import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from sigpipe.algorithms.acquisition.windowing import build_windows
from sigpipe.algorithms.measures.traces import snr_reach, trace_snrs
from sigpipe.applications.line.folder import (
    RECORDS_FOLDER,
    RunError,
    record_folder,
    window_folder,
    xmid_of,
)
from sigpipe.applications.line.measuring import record_before_muting, record_reports
from sigpipe.applications.line.processing import LineProcessing, ProcessingMode
from sigpipe.applications.line.runner import preprocess_records
from sigpipe.io.profile_folder import read_profile
from sigpipe.objects.acquisition.profile import Profile
from sigpipe.objects.acquisition.window import Exclusions, Window, Windowing
from sigpipe.objects.measures.limits import SignalLimits
from sigpipe.pipelines.steps.files import Save
from sigpipe.pipelines.steps.records import Mute, SliceSegments
from workflow_lines import RECEIVER_COUNT, WORKERS, Lines, run_folder

from paco.presets import preset
from paco.workflow.reading import RidgeReading
from paco.workflow.windows import (
    WINDOW_RECEIVER_COUNTS,
    at_length,
    at_xmid,
    ladder,
    line_length,
    own_ranges,
    passive_active_range,
    sized_slicing,
    slicing_choices,
    window_range,
    with_step,
)


class _Chosen:
    """The stored line's run up to its window length: its profile, processing, records, chosen
    length and readings; the processing sigpipe's preset, unless given."""

    def __init__(
        self, lines: Lines, tmp_path: Path, processing: LineProcessing | None = None
    ) -> None:
        _, self.profile, self.profile_folder = lines["active"]
        self.folder = run_folder(tmp_path)
        self.processing = processing or preset(ProcessingMode.ACTIVE)
        self.records = preprocess_records(
            self.processing, self.profile, self.profile_folder, self.folder, WORKERS
        )
        self.chosen, self.every_reading = line_length(
            self.profile, self.processing, self.records, self.folder, WORKERS
        )
        self.readings = self.every_reading[self.chosen.window_receiver_count]


def test_the_line_takes_the_length_read_clean_most(lines: Lines, tmp_path: Path) -> None:
    run = _Chosen(lines, tmp_path)
    chosen = run.chosen
    tried = ladder(WINDOW_RECEIVER_COUNTS, RECEIVER_COUNT)
    assert chosen.window_receiver_count in tried
    assert chosen.choice.setting == "windowing.receiver_count"
    assert chosen.choice.value == str(chosen.window_receiver_count)
    assert [one.window_receiver_count for one in chosen.tried] == list(tried)
    (kept,) = (
        one for one in chosen.tried if one.window_receiver_count == chosen.window_receiver_count
    )
    assert chosen.choice.why.startswith(f"clean at {sum(kept.clean)} of {len(kept.clean)}")
    assert set(run.readings) == {window.xmid_m for window in chosen.windows}
    # Every length's readings, its windows' (the grid's check reads them all).
    assert set(run.every_reading) == set(tried)
    assert all((run.folder / "trials" / f"{count}").is_dir() for count in tried)


def test_a_line_no_length_fits_is_refused(lines: Lines, tmp_path: Path) -> None:
    _, profile, profile_folder = lines["active"]
    folder = run_folder(tmp_path)
    processing = preset(ProcessingMode.ACTIVE)
    records = preprocess_records(processing, profile, profile_folder, folder, WORKERS)
    with pytest.raises(RunError, match="No window length"):
        line_length(
            profile,
            processing,
            records,
            folder,
            WORKERS,
            window_receiver_counts=(47,),
        )


def _muted(processing: LineProcessing) -> LineProcessing:
    """`processing` with each record muted of what is faster than 1.5 km/s, after its detrends."""
    steps = processing.records.steps
    at = next(index for index, step in enumerate(steps) if isinstance(step, Save))
    muting = Mute(max_velocity_m_per_s=1_500.0)
    return processing.replace(
        records=processing.records.replace(steps=(*steps[:at], muting, *steps[at:]))
    )


def test_active_windows_take_their_own_shot_ranges(lines: Lines, tmp_path: Path) -> None:
    run = _Chosen(lines, tmp_path, _muted(preset(ProcessingMode.ACTIVE)))
    # The records as sigpipe measured them: each trace's SNR before its muting, the line's reach.
    reports = record_reports(run.folder, run.records)
    snrs = {
        name: (one.trace_distances_m, one.trace_snrs_db)
        for name, one in reports.items()
        if one.trace_distances_m is not None and one.trace_snrs_db is not None
    }
    assert set(snrs) == {record.name for record in run.records}
    reach_m = next(iter(reports.values())).reach_m
    # As the workflow measured them itself before: on each record before its muting.
    limits = SignalLimits()
    before = []
    for record in run.profile.records:
        found = record_before_muting(
            run.processing, record, record_folder(run.folder / RECORDS_FOLDER, record.name)
        )
        assert found is not None  # the line is muted: each record's folder holds it unmuted
        stream, shot = found
        before.append(
            trace_snrs(
                stream,
                limits.min_group_velocity_m_per_s,
                limits.max_group_velocity_m_per_s,
                limits.window_padding_s,
                shot,
            )
        )
    span_m = run.profile.receivers[-1].x_m - run.profile.receivers[0].x_m
    measured = [one for one in before if one is not None]
    assert reach_m == pytest.approx(snr_reach(measured, limits.reach_snr_db, span_m / 15), abs=0.01)
    windowing = run.processing.windowing.replace(max_distance_m=reach_m)
    ranged, choices = own_ranges(
        run.chosen.windows, run.profile, ProcessingMode.ACTIVE, run.readings, snrs, windowing
    )
    assert [window.xmid_m for window in ranged] == [window.xmid_m for window in run.chosen.windows]
    assert all(window.records for window in ranged)
    for window in ranged:
        made = {choice.setting: choice for choice in choices[window_folder(window.xmid_m)]}
        assert set(made) == {"windowing.min_distance_m", "windowing.max_distance_m"}
        for name, bound_m in (("min", window.min_distance_m), ("max", window.max_distance_m)):
            assert made[f"windowing.{name}_distance_m"].value == (
                "none" if bound_m is None else f"{bound_m:g}"
            )
    assert any(window.min_distance_m is not None for window in ranged)


def test_passive_active_windows_take_shots_one_to_two_lengths_away(test_records_dir: Path) -> None:
    profile, _ = _window(test_records_dir)
    windowing = Windowing(receiver_count=11, receiver_step=24)
    windows = build_windows(profile, windowing)
    ranged, choices = own_ranges(windows, profile, ProcessingMode.PASSIVE_ACTIVE, {}, {}, windowing)
    for window in ranged:
        why = choices[window_folder(window.xmid_m)][0].why
        if window.min_distance_m is None:  # no shot one to two lengths away: the line's bounds
            assert "holds no usable shot" in why
            continue
        x_m = [profile.receivers[i].x_m for i in window.receiver_indices]
        span_m = max(x_m) - min(x_m)
        assert (window.min_distance_m, window.max_distance_m) == pytest.approx((span_m, 2 * span_m))
        assert "one to two window lengths" in why
    assert any(window.min_distance_m is not None for window in ranged)


def test_a_given_bound_is_every_windows_the_other_its_own(test_records_dir: Path) -> None:
    # The user's nearest shot 10 m from each middle, under one window length (15 m): the farthest
    # still each window's own, two window lengths away.
    profile, _ = _window(test_records_dir)
    windowing = Windowing(receiver_count=11, receiver_step=24, min_distance_m=10.0)
    windows = build_windows(profile, windowing)
    ranged, choices = own_ranges(
        windows,
        profile,
        ProcessingMode.PASSIVE_ACTIVE,
        {},
        {},
        windowing,
        given={"windowing.min_distance_m": "10"},
    )
    for window in ranged:
        made = choices[window_folder(window.xmid_m)]
        assert [choice.setting for choice in made] == ["windowing.max_distance_m"]
        if "holds no usable shot" in made[0].why:  # the line's bounds, as the window was built
            continue
        x_m = [profile.receivers[i].x_m for i in window.receiver_indices]
        span_m = max(x_m) - min(x_m)
        assert (window.min_distance_m, window.max_distance_m) == pytest.approx((10.0, 2 * span_m))
    assert any(window.min_distance_m is not None for window in ranged)


def test_given_bounds_leave_every_window_as_built(test_records_dir: Path) -> None:
    profile, _ = _window(test_records_dir)
    windowing = Windowing(
        receiver_count=11, receiver_step=24, min_distance_m=10.0, max_distance_m=40.0
    )
    windows = build_windows(profile, windowing)
    given = {"windowing.min_distance_m": "10", "windowing.max_distance_m": "40"}
    ranged, choices = own_ranges(
        windows, profile, ProcessingMode.PASSIVE_ACTIVE, {}, {}, windowing, given=given
    )
    assert ranged == windows and choices == {}


def test_passive_windows_keep_their_records(test_records_dir: Path) -> None:
    profile = read_profile(test_records_dir / "test_passive_profile")
    windowing = Windowing(receiver_count=11, receiver_step=24)
    windows = build_windows(profile, windowing)
    ranged, choices = own_ranges(windows, profile, ProcessingMode.PASSIVE, {}, {}, windowing)
    assert ranged == windows and choices == {}


def test_a_range_leaving_no_shot_keeps_the_window_and_records_the_lines_bounds(
    lines: Lines,
) -> None:
    _, profile, _ = lines["active"]
    # The line's bounds: its nearest shot 2 m from a window's middle, its reach 30 m.
    windowing = preset(ProcessingMode.ACTIVE).windowing.replace(
        min_distance_m=2.0, max_distance_m=30.0
    )
    window = build_windows(profile, windowing)[0]
    # Its longest wavelength 2 km: its nearest shot 1 km away, past the line's end.
    far_off = RidgeReading(
        frequencies_hz=np.array([5.0, 10.0]),
        velocities_m_per_s=np.array([10_000.0, 10_000.0]),
        covered=1.0,
        jumps=0,
        rises=True,
        clean=True,
    )
    ranged, choices = own_ranges(
        [window], profile, ProcessingMode.ACTIVE, {window.xmid_m: far_off}, {}, windowing
    )
    assert ranged == [window]
    made = choices[window_folder(window.xmid_m)]
    # The line's bounds, as its shots were taken: not "none", which says no bound.
    assert [choice.value for choice in made] == ["2", "30"]
    assert all("holds no usable shot" in choice.why for choice in made)


# A ridge whose longest wavelength is 60 m (300 m/s at 5 Hz): a nearest shot 30 m from the middle.
READ = RidgeReading(
    frequencies_hz=np.array([5.0, 10.0]),
    velocities_m_per_s=np.array([300.0, 250.0]),
    covered=1.0,
    jumps=0,
    rises=True,
    clean=True,
)


def test_a_windows_reading_is_found_through_float_noise_in_its_xmid(lines: Lines) -> None:
    _, profile, _ = lines["active"]
    windowing = preset(ProcessingMode.ACTIVE).windowing
    window = build_windows(profile, windowing)[0]  # 0 to 8 m: its xmid 4 m

    def nearest(readings: dict[float, RidgeReading]) -> str:
        _, choices = own_ranges([window], profile, ProcessingMode.ACTIVE, readings, {}, windowing)
        return choices[window_folder(window.xmid_m)][0].value

    # Its reading keyed by its xmid a float step off, as another sum makes it: READ's nearest
    # shot, 30 m. One half a spacing away (1 m) is another window's: no ridge, no nearest shot.
    assert nearest({math.nextafter(window.xmid_m, math.inf): READ}) == "30"
    assert nearest({window.xmid_m + 1.0: READ}) == "none"


def test_a_windows_reading_is_found_from_the_xmid_its_folder_holds() -> None:
    # A window at 4.003 m (receivers surveyed to the millimetre), its folder xmid_4.00: the xmid
    # read back from its folder (to the centimetre: 3 mm off) is the window's, within sigpipe's
    # XMID_MARGIN_M; 7 mm off, past half the centimetre, none is.
    xmid_m = 4.003
    read_back_m = xmid_of(window_folder(xmid_m))
    assert at_xmid({read_back_m: READ}, xmid_m) is READ
    assert at_xmid({read_back_m + 0.01: READ}, xmid_m) is None


def test_a_line_tries_the_ladders_lengths_up_to_half_its_receivers() -> None:
    # Longer windows lose the lateral detail the line was shot for; a line too short for any
    # takes the shortest that fits it.
    window_receiver_counts = (5, 7, 9, 11, 13, 15, 17, 21, 25, 33, 41, 47)
    assert ladder(window_receiver_counts, 96) == window_receiver_counts
    assert ladder(window_receiver_counts, 48) == (5, 7, 9, 11, 13, 15, 17, 21)
    assert ladder(window_receiver_counts, 24) == (5, 7, 9, 11)
    assert ladder(window_receiver_counts, 8) == (5,)
    assert ladder(window_receiver_counts, 4) == ()


def _window(test_records_dir: Path) -> tuple[Profile, Window]:
    profile = read_profile(test_records_dir / "test_active_profile")
    return profile, build_windows(profile, Windowing(receiver_count=11, receiver_step=24))[1]


def test_a_window_whose_traces_carry_the_wave_throughout_takes_the_lines_reach(
    test_records_dir: Path,
) -> None:
    profile, window = _window(test_records_dir)

    ranged = window_range(window, profile, READ, [], 10.0, 5.0, 80.0)

    assert (ranged.min_distance_m, ranged.max_distance_m) == (30.0, 80.0)


def test_a_range_that_would_leave_no_shot_leaves_the_window_as_it_is(
    test_records_dir: Path,
) -> None:
    # The line's reach 1 m from the middle, inside the window: no shot lies in the range.
    profile, window = _window(test_records_dir)

    ranged = window_range(window, profile, READ, [], 10.0, 5.0, 1.0)

    assert ranged.records == window.records
    assert (ranged.min_distance_m, ranged.max_distance_m) == (
        window.min_distance_m,
        window.max_distance_m,
    )


def test_a_passive_active_window_takes_its_shots_one_to_two_window_lengths_away(
    test_records_dir: Path,
) -> None:
    # Its shots imaged through their correlations: those one to two window lengths from its
    # middle, the step-1 library's best range (11 receivers 1.5 m apart: 15 to 30 m).
    profile, window = _window(test_records_dir)

    ranged = passive_active_range(window, profile)

    assert (ranged.min_distance_m, ranged.max_distance_m) == (15.0, 30.0)
    assert ranged.records == ("117.dat", "149.dat")


def test_a_passive_active_range_whose_shots_are_left_out_keeps_the_windows_shots(
    test_records_dir: Path,
) -> None:
    profile, window = _window(test_records_dir)
    excluded = Exclusions(records=("117.dat", "149.dat"))

    ranged = passive_active_range(window, profile, exclusions=excluded, geometry="shared")

    assert ranged.records == window.records
    assert (ranged.min_distance_m, ranged.max_distance_m) == (
        window.min_distance_m,
        window.max_distance_m,
    )


def test_the_length_trial_slices_each_length_as_its_window_asks() -> None:
    # 15 receivers 1.5 m apart, 21 m: at 80 m/s five crossings make 1.31 s; 61 receivers would ask
    # 5.62 s, held to the shortest record's 5 s.
    profile = SimpleNamespace(
        receivers=[SimpleNamespace(x_m=1.5 * k) for k in range(96)],
        records=[SimpleNamespace(duration_s=5.0)],
    )

    def sized(window_receiver_count: int) -> SliceSegments:
        return sized_slicing(window_receiver_count, profile, 80.0)  # pyright: ignore[reportArgumentType]

    assert sized(15) == SliceSegments(segment_duration_s=1.31, segment_step_s=1.31)
    assert sized(61) == SliceSegments(segment_duration_s=5.0, segment_step_s=5.0)


def test_a_passive_lines_segments_are_sized_to_each_length(test_records_dir: Path) -> None:
    profile = read_profile(test_records_dir / "test_passive_profile")
    processing = preset(ProcessingMode.PASSIVE)

    at = at_length(processing, profile, 9)

    sized = sized_slicing(9, profile, SignalLimits().min_group_velocity_m_per_s)
    assert at.windowing == processing.windowing.replace(receiver_count=9)
    assert at.windows.first(SliceSegments) == sized
    assert [(choice.setting, choice.value) for choice in slicing_choices(at)] == [
        ("SliceSegments.segment_duration_s", f"{sized.segment_duration_s:g}"),
        ("SliceSegments.segment_step_s", f"{sized.segment_step_s:g}"),
    ]


def test_a_passive_lines_given_segments_are_every_lengths(test_records_dir: Path) -> None:
    # The user's 2 s segments: kept at every length, no choice made.
    profile = read_profile(test_records_dir / "test_passive_profile")
    processing = preset(ProcessingMode.PASSIVE)
    slicing = SliceSegments(segment_duration_s=2.0, segment_step_s=2.0)
    given = {"SliceSegments.segment_duration_s": "2", "SliceSegments.segment_step_s": "2"}
    sliced = processing.replace(windows=with_step(processing.windows, slicing))

    at = at_length(sliced, profile, 9, given)

    assert at.windowing == processing.windowing.replace(receiver_count=9)
    assert at.windows.first(SliceSegments) == slicing
    assert slicing_choices(at, given) == ()


def test_a_line_of_shots_has_no_segments_to_size(lines: Lines) -> None:
    _, profile, _ = lines["active"]
    processing = preset(ProcessingMode.ACTIVE)

    at = at_length(processing, profile, 9)

    assert at == processing.replace(windowing=processing.windowing.replace(receiver_count=9))
    assert slicing_choices(at) == ()

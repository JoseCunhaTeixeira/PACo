"""A line's windows: its length, every length of the ladder up to half the line imaged and read,
the one read clean at the most xmids kept; each window's own shot range."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from sigpipe.algorithms.measures.traces import snr_reach, trace_snrs
from sigpipe.algorithms.windowing import build_windows
from sigpipe.base.workspace import Folders
from sigpipe.dataio.profile import load_profile
from sigpipe.objects.limits import SignalLimits
from sigpipe.objects.profile import ProcessingMode, Profile
from sigpipe.objects.window import Exclusions, Window, Windowing
from sigpipe.pipelines.line.folder import window_folder
from sigpipe.pipelines.line.manifest import RunError
from sigpipe.pipelines.line.measuring import record_before_muting, record_reports
from sigpipe.pipelines.line.processing import LineProcessing, preset
from sigpipe.pipelines.line.runner import preprocess_records
from sigpipe.pipelines.steps.files import Save
from sigpipe.pipelines.steps.processing import Mute, SliceSegments
from synthlines.lines import Line
from workflow_lines import RECEIVERS, WORKERS, run_folder

from paco.workflow.reading import RidgeReading
from paco.workflow.windows import (
    LADDER,
    at_length,
    ladder,
    line_length,
    own_ranges,
    passive_active_range,
    sized_slicing,
    slicing_choices,
    window_range,
)

Lines = dict[str, tuple[Line, Profile, Folders]]


class _Chosen:
    """A line's run up to its length: its profile, processing, records, length and readings; the
    processing sigpipe's preset for its mode, unless given."""

    def __init__(
        self, lines: Lines, mode: str, tmp_path: Path, processing: LineProcessing | None = None
    ) -> None:
        _, self.profile, folders = lines[mode]
        self.profile_folder = folders.input_dir / self.profile.name
        self.folder = run_folder(tmp_path)
        self.processing = processing or preset(ProcessingMode(mode))
        self.records = preprocess_records(
            self.processing, self.profile, self.profile_folder, self.folder, WORKERS
        )
        self.length, self.readings = line_length(
            self.profile, self.profile_folder, self.processing, self.records, self.folder, WORKERS
        )


@pytest.mark.parametrize("mode", ["active", "passive-active", "passive"])
def test_the_line_takes_the_length_read_clean_most(lines: Lines, mode: str, tmp_path: Path) -> None:
    run = _Chosen(lines, mode, tmp_path)
    chosen = run.length
    assert chosen.length in ladder(LADDER, RECEIVERS)
    assert chosen.choice.setting == "windowing.length" and chosen.choice.value == str(chosen.length)
    assert "read clean" in chosen.choice.why
    assert set(run.readings) == {window.xmid for window in chosen.windows}
    assert all((run.folder / "trials" / f"{n}").is_dir() for n in ladder(LADDER, RECEIVERS))


def test_a_line_no_length_fits_is_refused(lines: Lines, tmp_path: Path) -> None:
    _, profile, folders = lines["active"]
    folder = run_folder(tmp_path)
    processing = preset(ProcessingMode.ACTIVE)
    profile_folder = folders.input_dir / profile.name
    records = preprocess_records(processing, profile, profile_folder, folder, WORKERS)
    with pytest.raises(RunError, match="No window length"):
        line_length(profile, profile_folder, processing, records, folder, WORKERS, lengths=(47,))


def _muted(processing: LineProcessing) -> LineProcessing:
    """`processing` with each record muted of what is faster than 1.5 km/s, after its detrends."""
    steps = processing.records.steps
    at = next(index for index, step in enumerate(steps) if isinstance(step, Save))
    muting = Mute(max_velocity=1_500.0)
    return processing.replace(
        records=processing.records.replace(steps=(*steps[:at], muting, *steps[at:]))
    )


def test_active_windows_take_their_own_shot_ranges(lines: Lines, tmp_path: Path) -> None:
    run = _Chosen(lines, "active", tmp_path, _muted(preset(ProcessingMode.ACTIVE)))
    # The records as sigpipe measured them: each trace's SNR before its muting, the line's reach.
    reports = record_reports(run.folder, run.records)
    snrs = {
        name: (one.trace_distances, one.trace_snrs_db)
        for name, one in reports.items()
        if one.trace_distances is not None and one.trace_snrs_db is not None
    }
    assert set(snrs) == {record.name for record in run.records}
    reach = next(iter(reports.values())).reach
    # As the workflow measured them itself before: on each record before its muting.
    limits = SignalLimits()
    before = []
    for record in run.profile.records:
        found = record_before_muting(run.processing, record, run.profile, run.profile_folder)
        assert found is not None  # the line is muted: each record is made again before its muting
        stream, shot = found
        before.append(
            trace_snrs(
                stream,
                limits.min_group_velocity,
                limits.max_group_velocity,
                limits.window_padding,
                shot,
            )
        )
    span = run.profile.receivers[-1].x - run.profile.receivers[0].x
    measured = [one for one in before if one is not None]
    assert reach == pytest.approx(snr_reach(measured, limits.reach_snr_db, span / 15), abs=0.01)
    ranged, choices = own_ranges(
        run.length.windows, run.profile, ProcessingMode.ACTIVE, run.readings, snrs, reach
    )
    assert [window.xmid for window in ranged] == [window.xmid for window in run.length.windows]
    assert all(window.records for window in ranged)
    for window in ranged:
        made = {choice.setting: choice for choice in choices[window_folder(window.xmid)]}
        assert set(made) == {"windowing.min_distance", "windowing.max_distance"}
        for name, bound in (("min", window.min_distance), ("max", window.max_distance)):
            assert made[f"windowing.{name}_distance"].value == (
                "none" if bound is None else f"{bound:g}"
            )
    assert any(window.min_distance is not None for window in ranged)


def test_passive_active_windows_take_shots_one_to_two_lengths_away(
    lines: Lines, tmp_path: Path
) -> None:
    run = _Chosen(lines, "passive-active", tmp_path)
    ranged, choices = own_ranges(
        run.length.windows, run.profile, ProcessingMode.PASSIVE_ACTIVE, run.readings, {}, None
    )
    for window in ranged:
        why = choices[window_folder(window.xmid)][0].why
        if window.min_distance is None:  # no shot one to two lengths away: the line's bounds
            assert "leaves it no shot" in why
            continue
        x = [run.profile.receivers[i].x for i in window.receiver_indices]
        span = max(x) - min(x)
        assert (window.min_distance, window.max_distance) == pytest.approx((span, 2 * span))
        assert "one to two window lengths" in why
    assert any(window.min_distance is not None for window in ranged)


def test_passive_windows_keep_their_records(lines: Lines, tmp_path: Path) -> None:
    run = _Chosen(lines, "passive", tmp_path)
    ranged, choices = own_ranges(
        run.length.windows, run.profile, ProcessingMode.PASSIVE, run.readings, {}, None
    )
    assert ranged == list(run.length.windows) and choices == {}


def test_a_range_leaving_no_shot_keeps_the_window(lines: Lines) -> None:
    _, profile, _ = lines["active"]
    window = build_windows(profile, preset(ProcessingMode.ACTIVE).windowing)[0]
    # Its longest wavelength 2 km: its nearest shot 1 km away, past the line's end.
    far_off = RidgeReading(
        fs=np.array([5.0, 10.0]),
        vs=np.array([10_000.0, 10_000.0]),
        covered=1.0,
        jumps=0,
        rises=True,
        clean=True,
    )
    ranged, choices = own_ranges(
        [window], profile, ProcessingMode.ACTIVE, {window.xmid: far_off}, {}, None
    )
    assert ranged == [window]
    made = choices[window_folder(window.xmid)]
    assert [choice.value for choice in made] == ["none", "none"]
    assert all("leaves it no shot" in choice.why for choice in made)


# A ridge whose longest wavelength is 60 m (300 m/s at 5 Hz): a nearest shot 30 m from the middle.
READ = RidgeReading(
    fs=np.array([5.0, 10.0]),
    vs=np.array([300.0, 250.0]),
    covered=1.0,
    jumps=0,
    rises=True,
    clean=True,
)


def test_a_line_tries_the_ladders_lengths_up_to_half_its_receivers() -> None:
    # Longer windows lose the lateral detail the line was shot for; a line too short for any
    # takes the shortest that fits it.
    lengths = (5, 7, 9, 11, 13, 15, 17, 21, 25, 33, 41, 47)
    assert ladder(lengths, 96) == lengths
    assert ladder(lengths, 48) == (5, 7, 9, 11, 13, 15, 17, 21)
    assert ladder(lengths, 24) == (5, 7, 9, 11)
    assert ladder(lengths, 8) == (5,)
    assert ladder(lengths, 4) == ()


def _window(demo_input_dir: Path) -> tuple[Profile, Window]:
    profile = load_profile(
        "active_test_profile", Folders(input_dir=demo_input_dir, output_dir=demo_input_dir)
    )
    return profile, build_windows(profile, Windowing(length=11, step=24))[1]


def test_a_window_whose_traces_carry_the_wave_throughout_takes_the_lines_reach(
    demo_input_dir: Path,
) -> None:
    profile, window = _window(demo_input_dir)

    ranged = window_range(window, profile, READ, [], 10.0, 5.0, 80.0)

    assert (ranged.min_distance, ranged.max_distance) == (30.0, 80.0)


def test_a_range_that_would_leave_no_shot_leaves_the_window_as_it_is(
    demo_input_dir: Path,
) -> None:
    # The line's reach 1 m from the middle, inside the window: no shot lies in the range.
    profile, window = _window(demo_input_dir)

    ranged = window_range(window, profile, READ, [], 10.0, 5.0, 1.0)

    assert ranged.records == window.records
    assert (ranged.min_distance, ranged.max_distance) == (window.min_distance, window.max_distance)


def test_a_passive_active_window_takes_its_shots_one_to_two_window_lengths_away(
    demo_input_dir: Path,
) -> None:
    # Its shots imaged through their correlations: those one to two window lengths from its
    # middle, the step-1 library's best range (11 receivers 1.5 m apart: 15 to 30 m).
    profile, window = _window(demo_input_dir)

    ranged = passive_active_range(window, profile)

    assert (ranged.min_distance, ranged.max_distance) == (15.0, 30.0)
    assert ranged.records == ("117.dat", "149.dat")


def test_a_passive_active_range_whose_shots_are_left_out_keeps_the_windows_shots(
    demo_input_dir: Path,
) -> None:
    profile, window = _window(demo_input_dir)
    excluded = Exclusions(records=("117.dat", "149.dat"))

    ranged = passive_active_range(window, profile, exclusions=excluded, geometry="shared")

    assert ranged.records == window.records
    assert (ranged.min_distance, ranged.max_distance) == (window.min_distance, window.max_distance)


def test_the_length_trial_slices_each_length_as_its_window_asks() -> None:
    # 15 receivers 1.5 m apart, 21 m: at 80 m/s ten crossings make 2.62 s; 61 receivers would ask
    # 11.25 s, held to the shortest record's 10 s.
    profile = SimpleNamespace(
        receivers=[SimpleNamespace(x=1.5 * k) for k in range(96)],
        records=[SimpleNamespace(duration=10.0)],
    )

    def sized(length: int) -> SliceSegments:
        return sized_slicing(length, profile, 80.0)  # pyright: ignore[reportArgumentType]

    assert sized(15) == SliceSegments(segment_duration=2.62, segment_step=2.62)
    assert sized(61) == SliceSegments(segment_duration=10.0, segment_step=10.0)


def test_a_passive_lines_segments_are_sized_to_each_length(lines: Lines) -> None:
    _, profile, _ = lines["passive"]
    processing = preset(ProcessingMode.PASSIVE)

    at = at_length(processing, profile, 9)

    sized = sized_slicing(9, profile, SignalLimits().min_group_velocity)
    assert at.windowing == processing.windowing.replace(length=9)
    assert at.windows.first(SliceSegments) == sized
    assert [(choice.setting, choice.value) for choice in slicing_choices(at)] == [
        ("slicing.segment_duration", f"{sized.segment_duration:g}"),
        ("slicing.segment_step", f"{sized.segment_step:g}"),
    ]


def test_a_line_of_shots_has_no_segments_to_size(lines: Lines) -> None:
    _, profile, _ = lines["active"]
    processing = preset(ProcessingMode.ACTIVE)

    at = at_length(processing, profile, 9)

    assert at == processing.replace(windowing=processing.windowing.replace(length=9))
    assert slicing_choices(at) == ()

"""A line's windows as the workflow sets them (paco.qc.windows): the lengths a line tries
(ladder), and each window's own shot range (window_range, an active window's; passive_active_range,
a passive-active one's), the rules the yardstick's code takes too."""

from pathlib import Path

import numpy as np
from sigpipe.algorithms.presets import make_preset, resolve_preset
from sigpipe.algorithms.windowing.building import build_windows
from sigpipe.base.profile import Profile
from sigpipe.base.window import Exclusions, MASWParameters, MASWWindow
from sigpipe.base.workspace import Folders
from sigpipe.dataio.profile import load_profile
from sigpipe.dataio.run import WindowOutcome

from paco.qc.reading import RidgeReading
from paco.qc.rerun import line_windows
from paco.qc.windows import ladder, passive_active_range, window_range, with_shot_range

# A ridge whose longest wavelength is 60 m (300 m/s at 5 Hz): a nearest shot 30 m from the middle.
READ = RidgeReading(np.array([5.0, 10.0]), np.array([300.0, 250.0]), 1.0, 0, True, True)


def test_a_line_tries_the_ladders_lengths_up_to_half_its_receivers() -> None:
    # Longer windows lose the lateral detail the line was shot for; a line too short for any
    # takes the shortest that fits it.
    lengths = (5, 7, 9, 11, 13, 15, 17, 21, 25, 33, 41, 47)
    assert ladder(lengths, 96) == lengths
    assert ladder(lengths, 48) == (5, 7, 9, 11, 13, 15, 17, 21)
    assert ladder(lengths, 24) == (5, 7, 9, 11)
    assert ladder(lengths, 8) == (5,)
    assert ladder(lengths, 4) == ()


def _window(demo_input_dir: Path) -> tuple[Profile, MASWWindow]:
    profile = load_profile(
        "active_test_profile", Folders(input_dir=demo_input_dir, output_dir=demo_input_dir)
    )
    return profile, build_windows(profile, MASWParameters(length=11, step=24))[1]


def test_a_window_whose_traces_carry_the_wave_throughout_takes_the_lines_reach(
    demo_input_dir: Path,
) -> None:
    profile, window = _window(demo_input_dir)

    ranged = window_range(window, profile, READ, [], 10.0, 5.0, 80.0)

    assert (ranged.distance_min, ranged.distance_max) == (30.0, 80.0)


def test_a_range_that_would_leave_no_shot_leaves_the_window_as_it_is(
    demo_input_dir: Path,
) -> None:
    # The line's reach 1 m from the middle, inside the window: no shot lies in the range.
    profile, window = _window(demo_input_dir)

    ranged = window_range(window, profile, READ, [], 10.0, 5.0, 1.0)

    assert ranged.selected_files == window.selected_files
    assert (ranged.distance_min, ranged.distance_max) == (window.distance_min, window.distance_max)


def test_a_passive_active_window_takes_its_shots_one_to_two_window_lengths_away(
    demo_input_dir: Path,
) -> None:
    # Its shots imaged through their correlations: those one to two window lengths from its
    # middle, the step-1 library's best range (11 receivers 1.5 m apart: 15 to 30 m).
    profile, window = _window(demo_input_dir)

    ranged = passive_active_range(window, profile)

    assert (ranged.distance_min, ranged.distance_max) == (15.0, 30.0)
    assert [path.name for path in ranged.selected_files] == ["117.dat", "149.dat"]


def test_a_passive_active_range_whose_shots_are_left_out_keeps_the_windows_shots(
    demo_input_dir: Path,
) -> None:
    profile, window = _window(demo_input_dir)
    excluded = Exclusions(records=("117.dat", "149.dat"))

    ranged = passive_active_range(window, profile, exclusions=excluded, geometry="shared")

    assert ranged.selected_files == window.selected_files
    assert (ranged.distance_min, ranged.distance_max) == (window.distance_min, window.distance_max)


def test_a_window_imaged_again_keeps_its_own_shot_range(
    demo_input_dir: Path, tmp_path: Path
) -> None:
    # The run's windows as the phase shift makes them again (a gate's retry, the line's change):
    # each with the range its outcome in run.json records, the others as the line's settings
    # build them.
    profile, window = _window(demo_input_dir)
    preset = resolve_preset(make_preset("active", {"masw": {"length": 11}}), profile)
    built = build_windows(profile, preset.masw)
    own = with_shot_range(window, profile, 30.0, 80.0)
    outcomes = [
        WindowOutcome(
            xmid=w.xmid, folder=f"xmid_{w.xmid:.2f}", status="succeeded",
            distance_min=30.0 if w.xmid == window.xmid else None,
            distance_max=80.0 if w.xmid == window.xmid else None,
        )
        for w in built
    ]  # fmt: skip

    windows = line_windows(tmp_path, profile, preset, outcomes)

    again = windows[f"xmid_{window.xmid:.2f}"]
    assert again.selected_files == own.selected_files != window.selected_files
    assert (again.distance_min, again.distance_max) == (30.0, 80.0)
    other = next(w for w in built if w.xmid != window.xmid)
    assert windows[f"xmid_{other.xmid:.2f}"].selected_files == other.selected_files

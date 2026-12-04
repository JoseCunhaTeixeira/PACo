"""A window's own shot range as the workflow sets it (paco.qc.windows.window_range), the rule the
yardstick's code takes too."""

from pathlib import Path

import numpy as np
from sigpipe.masw.profiles import Profile, load_profile
from sigpipe.masw.windows.building import build_windows
from sigpipe.masw.windows.models import MASWParameters, MASWWindow
from sigpipe.masw.workspace import Folders

from paco.qc.reading import RidgeReading
from paco.qc.windows import window_range

# A ridge whose longest wavelength is 60 m (300 m/s at 5 Hz): a nearest shot 30 m from the middle.
READ = RidgeReading(np.array([5.0, 10.0]), np.array([300.0, 250.0]), 1.0, 0, True, True)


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

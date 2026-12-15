"""The shot ranges and window lengths step 1's yardstick compares (paco.synthetic.windows): a
window found from its xmid, the lengths up to half the line, a window's own shot range from its
reading and its traces' reach, a passive-active window's shots one to two window lengths away."""

from pathlib import Path

import numpy as np
from sigpipe.algorithms.acquisition.windowing import build_windows
from sigpipe.applications.line.folder import window_folder, xmid_of
from sigpipe.io.profile_folder import read_profile
from sigpipe.objects.acquisition.profile import Profile
from sigpipe.objects.acquisition.window import Exclusions, Window, Windowing

from paco.synthetic.reading import RidgeReading
from paco.synthetic.windows import at_xmid, ladder, passive_active_range, window_range

# A ridge whose longest wavelength is 60 m (300 m/s at 5 Hz): a nearest shot 30 m from the middle.
READ = RidgeReading(
    frequencies_hz=np.array([5.0, 10.0]),
    velocities_m_per_s=np.array([300.0, 250.0]),
    covered=1.0,
    jumps=0,
    rises=True,
    clean=True,
)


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

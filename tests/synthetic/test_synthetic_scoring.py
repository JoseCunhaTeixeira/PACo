"""The synthetic scores (paco.synthetic.scoring): mode 0's error, the window length's ratio, the
band's and grid's shares and the inversion's Vs error, on arrays whose answers are known and on the
truths of described profiles (paco.synthetic.truth)."""

import math
from collections.abc import Callable
from functools import cache

import numpy as np
import pytest
from described_profiles import described
from sigpipe.applications.profile.modeling import (
    ChangingGround,
    ColumnGround,
    Receivers,
    receiver_positions_m,
)
from sigpipe.objects.coordinate import Coordinate
from sigpipe.objects.grounds.ground import LateralChange
from sigpipe.objects.grounds.velocity_model import VelocityModel
from sigpipe.objects.inversion.inversion import ShearVelocitySpread

from paco.synthetic.families import Family, draw_ground, draw_profile_ground
from paco.synthetic.images import WindowImage
from paco.synthetic.scoring import (
    NOT_INVERTED,
    Mode0Score,
    average_velocity_error,
    band_kept,
    grid_kept,
    inversion_score,
    length_ratio,
    mode_0_change,
    mode_0_score,
    on_another_mode,
    ridge_error,
    shear_velocity_error_in_bands,
    shear_velocity_score,
    windows_within_bands,
    windows_within_stds,
)
from paco.synthetic.truth import ProfileTruth, profile_truth

NAN = math.nan

# --- mode 0

FREQUENCIES_HZ = np.linspace(5, 50, 46)
TRUE_M_PER_S = 200 + 1_000 / FREQUENCIES_HZ
# Each point's error bar (its uncertainty, one std): 5 % of the truth.
STDS_M_PER_S = 0.05 * TRUE_M_PER_S


def mode_0_at(
    velocities_m_per_s: np.ndarray,
    true_m_per_s: np.ndarray = TRUE_M_PER_S,
    stds_m_per_s: np.ndarray = STDS_M_PER_S,
) -> Mode0Score:
    """The mode 0 curve `velocities_m_per_s` scored at FREQUENCIES_HZ (mode_0_score)."""
    return mode_0_score(FREQUENCIES_HZ, velocities_m_per_s, stds_m_per_s, true_m_per_s)


def test_mode_0_score_on_a_curve_at_the_edge_of_its_bars() -> None:
    s = mode_0_at(TRUE_M_PER_S * 1.05)
    # 5 % off, its bars 5 % of the truth: one std, within (the floats round 0.05 / 0.05 up).
    assert s.median_error == pytest.approx(0.05) and s.median_error_in_stds == pytest.approx(1.0)
    assert s.within_stds == 1.0


def test_each_point_is_judged_within_its_own_bar() -> None:
    # 10 % off everywhere: within the bars of 20 % under 15 Hz, out of the bars of 2 % above.
    stds_m_per_s = np.where(FREQUENCIES_HZ < 15, 0.2, 0.02) * TRUE_M_PER_S
    s = mode_0_at(TRUE_M_PER_S * 1.1, stds_m_per_s=stds_m_per_s)
    assert s.median_error == pytest.approx(0.1)
    assert s.within_stds == pytest.approx(10 / 46)  # 5 to 14 Hz
    assert s.median_error_in_stds == pytest.approx(5.0)  # 0.1 / 0.02, the points above


def test_mode_0_score_counts_far_off_points_in_the_share_but_not_the_median() -> None:
    off = np.full(FREQUENCIES_HZ.size, 1.01)
    off[:6] = 1.5  # 6 of 46 points far off
    s = mode_0_at(TRUE_M_PER_S * off)
    assert s.median_error == pytest.approx(0.01) and s.median_error_in_stds == pytest.approx(0.2)
    assert s.within_stds == pytest.approx(40 / 46)
    just_over = mode_0_at(TRUE_M_PER_S * 1.0501)
    assert just_over.within_stds == 0.0  # just over its bar is out


def test_mode_0_score_is_the_error_of_the_curve_over_the_truth_whichever_way_it_is_off() -> None:
    too_slow = mode_0_at(TRUE_M_PER_S * 0.9)
    too_fast = mode_0_at(TRUE_M_PER_S / 0.9)
    assert too_slow.median_error == pytest.approx(0.1)
    assert too_slow.median_error_in_stds == pytest.approx(2.0)
    assert too_fast.median_error == pytest.approx(1 / 0.9 - 1)
    exact = Mode0Score(median_error=0.0, median_error_in_stds=0.0, within_stds=1.0, covered=1.0)
    assert mode_0_at(TRUE_M_PER_S) == exact


def test_mode_0_score_leaves_out_the_points_where_the_curve_its_bar_or_the_truth_is_nan() -> None:
    velocities_m_per_s, true_m_per_s = TRUE_M_PER_S * 1.02, TRUE_M_PER_S.copy()
    velocities_m_per_s[:10] = NAN  # where nothing was picked
    true_m_per_s[40:] = NAN  # where the truth has no mode 0
    s = mode_0_at(velocities_m_per_s, true_m_per_s)  # 30 points, all 2 % off
    assert s.median_error == pytest.approx(0.02) and s.within_stds == 1.0
    wrong = velocities_m_per_s.copy()
    wrong[10:30] = TRUE_M_PER_S[10:30] * 2
    assert mode_0_at(wrong, true_m_per_s).within_stds == pytest.approx(10 / 30)
    # A pick with no bar is not judged, though it is picked: it covers the truth.
    no_bars = STDS_M_PER_S.copy()
    no_bars[10:30] = NAN
    unjudged = mode_0_at(wrong, true_m_per_s, no_bars)
    assert unjudged.within_stds == 1.0 and unjudged.covered == pytest.approx(30 / 40)


def test_a_curve_picked_at_3_of_46_points_is_covered_at_3_of_46() -> None:
    # Right where it is picked, and picked almost nowhere: no error to show, so the error alone
    # would score it as a full curve. The share of the truth it covers does not.
    picked = [5, 20, 40]
    velocities_m_per_s = np.full(FREQUENCIES_HZ.size, NAN)
    velocities_m_per_s[picked] = TRUE_M_PER_S[picked]
    s = mode_0_at(velocities_m_per_s)
    assert s.median_error == 0.0 and s.within_stds == 1.0
    assert s.covered == pytest.approx(3 / 46)


def test_a_full_curve_is_covered_at_1_whatever_its_error() -> None:
    assert mode_0_at(TRUE_M_PER_S).covered == 1.0
    # Covering is not being right.
    assert mode_0_at(TRUE_M_PER_S * 1.5).covered == 1.0


def test_an_infinite_pick_is_no_pick_neither_covered_nor_scored() -> None:
    # As a NaN: no velocity at that frequency. It is not counted as a point 100 % off.
    for no_pick in (math.inf, -math.inf, NAN):
        velocities_m_per_s = TRUE_M_PER_S * 1.02
        velocities_m_per_s[3] = no_pick
        s = mode_0_at(velocities_m_per_s)
        assert s.covered == pytest.approx(45 / 46)
        assert s.within_stds == 1.0 and s.median_error == pytest.approx(0.02)


def test_a_nan_in_the_truth_is_not_counted_against_the_curve() -> None:
    true_m_per_s = TRUE_M_PER_S.copy()
    true_m_per_s[40:] = NAN  # no mode 0 on the last 6 of 46 points
    stopping = TRUE_M_PER_S.copy()
    stopping[40:] = NAN  # the curve stops where the truth does
    assert mode_0_at(stopping, true_m_per_s).covered == 1.0
    # Picked where there is no truth: no more.
    assert mode_0_at(TRUE_M_PER_S, true_m_per_s).covered == 1.0
    skipping = stopping.copy()
    skipping[:10] = NAN  # skips 10 of the 40 points the truth has
    assert mode_0_at(skipping, true_m_per_s).covered == pytest.approx(30 / 40)


def test_mode_0_score_with_no_point_left_has_no_error() -> None:
    # A curve that picked nothing: no error to give, and none of the truth covered.
    picked_nothing = mode_0_at(np.full(FREQUENCIES_HZ.size, NAN))
    for error in (
        picked_nothing.median_error,
        picked_nothing.median_error_in_stds,
        picked_nothing.within_stds,
    ):
        assert math.isnan(error)
    assert picked_nothing.covered == 0.0
    # No finite truth: nothing to score, and nothing to cover.
    nothing = FREQUENCIES_HZ[:0]
    for s in (
        mode_0_at(TRUE_M_PER_S, np.full(FREQUENCIES_HZ.size, NAN)),
        mode_0_score(nothing, nothing, nothing, nothing),
    ):
        assert math.isnan(s.median_error) and math.isnan(s.within_stds) and math.isnan(s.covered)


def test_mode_0_score_is_refused_curves_that_are_not_at_the_same_frequencies() -> None:
    for frequencies_hz, velocities_m_per_s, stds_m_per_s, true_m_per_s in (
        (FREQUENCIES_HZ, TRUE_M_PER_S[:-1], STDS_M_PER_S, TRUE_M_PER_S),
        (FREQUENCIES_HZ, TRUE_M_PER_S, STDS_M_PER_S[:-1], TRUE_M_PER_S),
        (FREQUENCIES_HZ, TRUE_M_PER_S, STDS_M_PER_S, TRUE_M_PER_S[:-1]),
        (FREQUENCIES_HZ[:-1], TRUE_M_PER_S, STDS_M_PER_S, TRUE_M_PER_S),
    ):
        with pytest.raises(ValueError, match="must be one shape"):
            mode_0_score(frequencies_hz, velocities_m_per_s, stds_m_per_s, true_m_per_s)


def test_the_share_of_windows_within_their_bars_counts_their_median_errors() -> None:
    scores = [
        mode_0_at(TRUE_M_PER_S * 1.01),
        # At the edge of its bars, as the points are.
        mode_0_at(TRUE_M_PER_S * 1.05),
        mode_0_at(TRUE_M_PER_S * 1.2),
        mode_0_at(TRUE_M_PER_S * 0.7),
    ]
    assert windows_within_stds(scores) == pytest.approx(0.5)


def test_a_window_is_within_its_bars_where_its_median_point_is() -> None:
    # 10 % off everywhere, the first points' bars 20 %, the others' 2 %: with 25 of 46 points
    # within their bars the window is within, with 21 it is not.
    def bars_wide_at(count: int) -> np.ndarray:
        return np.where(np.arange(FREQUENCIES_HZ.size) < count, 0.2, 0.02) * TRUE_M_PER_S

    mostly = mode_0_at(TRUE_M_PER_S * 1.1, stds_m_per_s=bars_wide_at(25))
    mostly_not = mode_0_at(TRUE_M_PER_S * 1.1, stds_m_per_s=bars_wide_at(21))
    assert windows_within_stds([mostly]) == 1.0 and windows_within_stds([mostly_not]) == 0.0


def test_a_window_with_no_median_error_is_not_within_its_bars() -> None:
    # A window nothing was picked in is a miss, not a window left out.
    empty = mode_0_at(np.full(FREQUENCIES_HZ.size, NAN))
    full = mode_0_at(TRUE_M_PER_S)
    assert windows_within_stds([full, empty]) == pytest.approx(0.5)
    assert windows_within_stds([empty]) == 0.0


def test_a_window_is_within_its_bars_by_the_points_its_curve_holds_whatever_it_covers() -> None:
    # Within its bars says nothing of the stretches skipped: a step that must not reward
    # skipping reads each window's `covered` beside the share.
    picked = [5, 20, 40]
    velocities_m_per_s = np.full(FREQUENCIES_HZ.size, NAN)
    velocities_m_per_s[picked] = TRUE_M_PER_S[picked]
    sparse = mode_0_at(velocities_m_per_s)
    assert windows_within_stds([sparse]) == 1.0
    assert sparse.covered == pytest.approx(3 / 46)


def test_the_share_of_no_windows_is_nan() -> None:
    assert math.isnan(windows_within_stds([]))


# A higher mode 1.4 times mode 0, held from 15 Hz (its cutoff).
MODE_1_M_PER_S = np.where(FREQUENCIES_HZ >= 15, 1.4 * TRUE_M_PER_S, NAN)


def test_a_point_on_another_mode_is_one_within_its_bar_of_it_and_not_of_its_own() -> None:
    on_mode_0 = TRUE_M_PER_S.copy()
    stray = on_mode_0.copy()
    stray[30] = MODE_1_M_PER_S[30]  # one point on mode 1
    assert not on_another_mode(on_mode_0, STDS_M_PER_S, TRUE_M_PER_S, [MODE_1_M_PER_S])
    assert on_another_mode(stray, STDS_M_PER_S, TRUE_M_PER_S, [MODE_1_M_PER_S])


def test_a_point_near_two_modes_meeting_is_on_its_own() -> None:
    # Where mode 1 lies within mode 0's bar, a point on both is mode 0's.
    meeting = TRUE_M_PER_S * np.where(FREQUENCIES_HZ >= 15, 1.04, NAN)
    assert not on_another_mode(TRUE_M_PER_S * 1.02, STDS_M_PER_S, TRUE_M_PER_S, [meeting])


def test_points_without_a_bar_another_mode_or_their_own_truth_are_not_judged() -> None:
    on_mode_1 = np.where(np.isfinite(MODE_1_M_PER_S), MODE_1_M_PER_S, TRUE_M_PER_S)
    no_bars = np.full(FREQUENCIES_HZ.size, NAN)
    no_truth = np.full(FREQUENCIES_HZ.size, NAN)
    assert on_another_mode(on_mode_1, STDS_M_PER_S, TRUE_M_PER_S, [MODE_1_M_PER_S])
    assert not on_another_mode(on_mode_1, no_bars, TRUE_M_PER_S, [MODE_1_M_PER_S])
    assert not on_another_mode(on_mode_1, STDS_M_PER_S, no_truth, [MODE_1_M_PER_S])
    # Under 15 Hz mode 1 is not: a point far off mode 0 there is off, not on another mode.
    low = np.where(FREQUENCIES_HZ < 15, 1.4 * TRUE_M_PER_S, TRUE_M_PER_S)
    assert not on_another_mode(low, STDS_M_PER_S, TRUE_M_PER_S, [MODE_1_M_PER_S])


# --- the window length


def test_length_ratio_is_1_for_the_best_length() -> None:
    assert length_ratio({9: 0.04, 13: 0.02, 17: 0.03}, chosen=13) == pytest.approx(1.0)
    assert length_ratio({9: 0.04, 13: 0.02}, chosen=9) == pytest.approx(2.0)


def test_length_ratio_when_the_best_error_is_zero() -> None:
    assert length_ratio({9: 0.0, 13: 0.02}, chosen=9) == 1.0
    assert length_ratio({9: 0.0, 13: 0.02}, chosen=13) == math.inf  # no ratio to an error of 0
    assert length_ratio({9: 0.0, 13: 0.0}, chosen=13) == 1.0  # as good as the best is the best
    assert length_ratio({9: 0.0}, chosen=9) == 1.0


def test_length_ratio_takes_errors_equal_to_float_rounding_as_one() -> None:
    # 0.1 + 0.2 is 0.30000000000000004: as good as the best's 0.3. A best of 0.1 + 0.2 - 0.3
    # (5.6e-17, the floats' rounding) is a best of 0. (Exact: 1 and inf, as the margin makes them.)
    assert length_ratio({9: 0.1 + 0.2, 13: 0.3}, chosen=9) == 1.0
    assert length_ratio({9: 0.1 + 0.2 - 0.3, 13: 0.02}, chosen=13) == math.inf


def test_length_ratio_of_a_length_that_was_not_scored_is_refused_with_the_ones_that_were() -> None:
    with pytest.raises(ValueError, match=r"length 11.*9, 13, 17"):
        length_ratio({17: 0.03, 9: 0.04, 13: 0.02}, chosen=11)
    with pytest.raises(ValueError, match="length 9"):
        length_ratio({}, chosen=9)


def test_length_ratio_leaves_out_the_lengths_with_no_error() -> None:
    assert length_ratio({9: NAN, 13: 0.02, 17: 0.03}, chosen=17) == pytest.approx(1.5)
    assert math.isnan(length_ratio({9: NAN, 13: 0.02}, chosen=9))  # nothing to compare
    assert math.isnan(length_ratio({9: NAN}, chosen=9))


# --- the band and the grid

Kept = Callable[[tuple[float, float], np.ndarray], float]


def test_band_kept_counts_the_true_frequencies_inside() -> None:
    assert band_kept((10.0, 40.0), np.array([5.0, 10.0, 20.0, 40.0, 60.0])) == pytest.approx(0.6)


def test_grid_kept_counts_the_true_velocities_inside() -> None:
    inside = grid_kept((100.0, 400.0), np.array([80.0, 100.0, 250.0, 400.0, 450.0, 900.0]))
    assert inside == pytest.approx(0.5)
    assert grid_kept((100.0, 400.0), np.array([100.0, 250.0])) == 1.0
    assert grid_kept((100.0, 400.0), np.array([50.0, 450.0])) == 0.0


@pytest.mark.parametrize("kept", [band_kept, grid_kept])
def test_what_is_nan_in_the_truth_is_left_out_and_nothing_left_is_nan(kept: Kept) -> None:
    assert kept((10.0, 40.0), np.array([NAN, 20.0, 60.0, NAN])) == pytest.approx(0.5)
    for truth in (np.array([]), np.array([NAN, NAN])):
        assert math.isnan(kept((10.0, 40.0), truth))


@pytest.mark.parametrize("kept", [band_kept, grid_kept])
def test_a_range_must_run_from_low_to_high(kept: Kept) -> None:
    for backwards in ((40.0, 10.0), (NAN, 10.0), (10.0, NAN)):
        with pytest.raises(ValueError, match="low"):
            kept(backwards, np.array([20.0]))
    assert kept((20.0, 20.0), np.array([20.0, 21.0])) == pytest.approx(0.5)  # one value


# --- Vs

# 2 m at 200 m/s, 3 m at 300 m/s, then 500 m/s from 5 m down.
GROUND = VelocityModel(
    thicknesses_m=np.array([2.0, 3.0, 1_000.0]),
    shear_velocities_m_per_s=np.array([200.0, 300.0, 500.0]),
    compressional_velocities_m_per_s=np.array([500.0, 700.0, 1_200.0]),
    densities_kg_per_m3=np.array([1_800.0, 1_900.0, 2_000.0]),
    position=Coordinate(x_m=0.0, y_m=0.0, z_m=0.0),
)
DEPTHS_M = np.arange(0.0, 10.0, 0.1)


def true_shear_velocities_m_per_s(depths_m: np.ndarray) -> np.ndarray:
    """GROUND's Vs at `depths_m`, an interface belonging to the layer below."""
    return np.where(depths_m < 2.0, 200.0, np.where(depths_m < 5.0, 300.0, 500.0))


def test_shear_velocity_score_is_the_median_error_of_the_model_down_to_the_informed_depth() -> None:
    true_m_per_s = true_shear_velocities_m_per_s(DEPTHS_M)
    assert shear_velocity_score(DEPTHS_M, true_m_per_s * 1.1, GROUND, 8.0) == pytest.approx(0.1)
    assert shear_velocity_score(DEPTHS_M, true_m_per_s, GROUND, 8.0) == 0.0
    # |0.5 - 1|
    assert shear_velocity_score(DEPTHS_M, true_m_per_s / 2, GROUND, 8.0) == pytest.approx(0.5)


def test_shear_velocity_score_ignores_what_lies_deeper_than_the_informed_depth() -> None:
    depths_m = np.array([1.0, 3.0, 8.0, 9.0])
    # Twice the truth under 5 m.
    model_m_per_s = true_shear_velocities_m_per_s(depths_m) * np.array([1.0, 1.0, 2.0, 2.0])
    assert shear_velocity_score(depths_m, model_m_per_s, GROUND, 5.0) == 0.0
    # The errors are 0, 0, 1, 1.
    assert shear_velocity_score(depths_m, model_m_per_s, GROUND, 9.0) == pytest.approx(0.5)


def test_shear_velocity_score_counts_the_informed_depth_itself() -> None:
    # At 5 m the truth is 500 m/s, not 1_000.
    depths_m, model_m_per_s = np.array([1.0, 5.0]), np.array([200.0, 1_000.0])
    # 0 and 1: both counted.
    assert shear_velocity_score(depths_m, model_m_per_s, GROUND, 5.0) == pytest.approx(0.5)
    assert shear_velocity_score(depths_m, model_m_per_s, GROUND, 4.99) == 0.0


def test_shear_velocity_score_is_the_median_not_the_mean() -> None:
    depths_m = np.array([1.0, 1.5, 3.0, 4.0, 4.5])
    factors = np.array([1.0, 1.0, 1.0, 1.0, 3.0])  # one depth far off
    model_m_per_s = true_shear_velocities_m_per_s(depths_m) * factors
    assert shear_velocity_score(depths_m, model_m_per_s, GROUND, 5.0) == 0.0


def test_an_interface_belongs_to_the_layer_below() -> None:
    at_2_m, at_5_m = np.array([2.0]), np.array([5.0])
    # Not the 200 m/s above it.
    assert shear_velocity_score(at_2_m, np.array([300.0]), GROUND, 10.0) == 0.0
    assert shear_velocity_score(at_2_m, np.array([200.0]), GROUND, 10.0) == pytest.approx(1 / 3)
    assert shear_velocity_score(at_5_m, np.array([500.0]), GROUND, 10.0) == 0.0  # the half-space's
    assert shear_velocity_score(np.array([4.999]), np.array([300.0]), GROUND, 10.0) == 0.0


def test_shear_velocity_score_reads_the_half_space_at_any_depth_under_the_last_interface() -> None:
    depths_m = np.array([6.0, 50.0, 5_000.0])  # the half-space's thickness is ignored
    assert shear_velocity_score(depths_m, np.array([500.0, 500.0, 500.0]), GROUND, 1e6) == 0.0


def test_shear_velocity_score_leaves_out_a_depth_where_the_model_has_none() -> None:
    depths_m = np.array([1.0, 3.0, 4.0])
    model_m_per_s = np.array([NAN, 330.0, 330.0])
    assert shear_velocity_score(depths_m, model_m_per_s, GROUND, 5.0) == pytest.approx(0.1)


def test_shear_velocity_score_with_no_depth_to_score_is_nan() -> None:
    depths_m, model_m_per_s = np.array([6.0, 7.0]), np.array([500.0, 500.0])
    # All under the informed depth.
    assert math.isnan(shear_velocity_score(depths_m, model_m_per_s, GROUND, 5.0))
    assert math.isnan(shear_velocity_score(depths_m[:0], model_m_per_s[:0], GROUND, 5.0))
    assert math.isnan(shear_velocity_score(depths_m, np.full(2, NAN), GROUND, 10.0))


def test_shear_velocity_score_is_refused_depths_and_a_model_that_do_not_fit_together() -> None:
    with pytest.raises(ValueError, match="one 1D shape"):
        shear_velocity_score(DEPTHS_M, np.ones(DEPTHS_M.size - 1), GROUND, 5.0)
    with pytest.raises(ValueError, match="one 1D shape"):
        shear_velocity_score(DEPTHS_M.reshape(2, -1), np.ones(DEPTHS_M.size), GROUND, 5.0)
    with pytest.raises(ValueError, match="one 1D shape"):  # the same shape, but not 1D
        shear_velocity_score(DEPTHS_M.reshape(2, -1), np.ones((2, DEPTHS_M.size // 2)), GROUND, 5.0)
    for bad in (np.array([-0.1, 1.0]), np.array([NAN, 1.0]), np.array([math.inf, 1.0])):
        with pytest.raises(ValueError, match="depths must be finite and >= 0"):
            shear_velocity_score(bad, np.array([200.0, 200.0]), GROUND, 5.0)


def spread_around(
    depths_m: np.ndarray, median_m_per_s: np.ndarray, half_band_m_per_s: np.ndarray
) -> ShearVelocitySpread:
    """The kept models' Vs at `depths_m`: their median, their band half_band_m_per_s either side."""
    return ShearVelocitySpread(
        depths_m=depths_m,
        low_shear_velocities_m_per_s=median_m_per_s - half_band_m_per_s,
        median_shear_velocities_m_per_s=median_m_per_s,
        high_shear_velocities_m_per_s=median_m_per_s + half_band_m_per_s,
    )


def test_an_inversion_s_error_in_bands_is_each_depth_s_error_in_half_its_band() -> None:
    true_m_per_s = true_shear_velocities_m_per_s(DEPTHS_M)
    on_truth = spread_around(DEPTHS_M, true_m_per_s, 0.1 * true_m_per_s)
    assert shear_velocity_error_in_bands(on_truth, GROUND, 8.0) == 0.0
    # 10 % off, its band 20 % of the truth either side: half its half-band.
    off = spread_around(DEPTHS_M, 1.1 * true_m_per_s, 0.2 * true_m_per_s)
    assert shear_velocity_error_in_bands(off, GROUND, 8.0) == pytest.approx(0.5)


def test_an_inversion_s_error_in_bands_is_judged_down_to_the_depth_informed() -> None:
    true_m_per_s = true_shear_velocities_m_per_s(DEPTHS_M)
    # Twice the truth under 5 m, in a band of 10 %: right above.
    median_m_per_s = np.where(DEPTHS_M < 5.0, true_m_per_s, 2 * true_m_per_s)
    spread = spread_around(DEPTHS_M, median_m_per_s, 0.1 * true_m_per_s)
    assert shear_velocity_error_in_bands(spread, GROUND, 4.9) == 0.0
    assert shear_velocity_error_in_bands(spread, GROUND, 9.9) == pytest.approx(5.0)
    assert math.isnan(shear_velocity_error_in_bands(spread, GROUND, -1.0))


def test_a_band_narrower_than_5_percent_of_the_truth_is_judged_as_5_percent() -> None:
    true_m_per_s = true_shear_velocities_m_per_s(DEPTHS_M)
    # 4 % off in a band of 1 % (none at all): 4 / 5 of the 5 % allowed.
    for half_band_m_per_s in (0.01 * true_m_per_s, np.zeros(DEPTHS_M.size)):
        spread = spread_around(DEPTHS_M, 1.04 * true_m_per_s, half_band_m_per_s)
        assert shear_velocity_error_in_bands(spread, GROUND, 8.0) == pytest.approx(0.8)
    # 10 % off: twice the 5 %.
    off = spread_around(DEPTHS_M, 1.1 * true_m_per_s, 0.01 * true_m_per_s)
    assert shear_velocity_error_in_bands(off, GROUND, 8.0) == pytest.approx(2.0)


def test_windows_within_bands_is_the_share_within_one_half_band_a_window_not_inverted_out() -> None:
    scores = [NOT_INVERTED.replace(median_error_in_bands=error) for error in (0.5, 1.0, 1.5)] + [
        NOT_INVERTED
    ]
    assert windows_within_bands(scores) == 0.5
    assert math.isnan(windows_within_bands([]))


def test_an_inversion_score_reads_the_model_and_its_band_at_the_band_s_depths() -> None:
    depths_m = np.arange(0.05, 10.0, 0.1)
    true_m_per_s = true_shear_velocities_m_per_s(depths_m)
    spread = spread_around(depths_m, 1.1 * true_m_per_s, 0.2 * true_m_per_s)
    faster = GROUND.replace(shear_velocities_m_per_s=GROUND.shear_velocities_m_per_s * 1.1)
    score = inversion_score(faster, spread, GROUND, 8.0)
    assert score.median_error == pytest.approx(0.1)
    assert score.median_error_in_bands == pytest.approx(0.5)
    assert score.average_error == pytest.approx(0.1)


def test_average_velocity_error_compares_the_time_averaged_vs_down_to_the_depth() -> None:
    faster = GROUND.replace(shear_velocities_m_per_s=GROUND.shear_velocities_m_per_s * 1.1)
    assert average_velocity_error(faster, GROUND, 5.0) == pytest.approx(0.1)
    assert average_velocity_error(GROUND, GROUND, 5.0) == pytest.approx(0)
    # The first interface at 2.5 m, not 2 m: 5 m in 2.5 / 200 + 2.5 / 300 s, not in 0.02 s.
    deeper = GROUND.replace(thicknesses_m=np.array([2.5, 2.5, 1_000.0]))
    assert average_velocity_error(deeper, GROUND, 5.0) == pytest.approx(0.04)
    # Above the interface, the same layer.
    assert average_velocity_error(deeper, GROUND, 2.0) == pytest.approx(0)


def test_average_velocity_error_reads_the_half_space_under_the_last_interface() -> None:
    stiffer = GROUND.replace(shear_velocities_m_per_s=np.array([200.0, 300.0, 1_000.0]))
    for depth_m in (20.0, 2_000.0):  # under the half-space's own thickness, 1_000 m, too
        true_s, model_s = 0.02 + (depth_m - 5) / 500, 0.02 + (depth_m - 5) / 1_000
        assert average_velocity_error(stiffer, GROUND, depth_m) == pytest.approx(
            true_s / model_s - 1
        )


def test_average_velocity_error_down_to_no_depth_is_nan_and_refuses_what_is_no_depth() -> None:
    assert math.isnan(average_velocity_error(GROUND, GROUND, 0.0))
    for bad in (-0.1, NAN, math.inf):
        with pytest.raises(ValueError, match="depth_m must be finite and >= 0"):
            average_velocity_error(GROUND, GROUND, bad)


def test_the_truth_s_own_ground_sampled_every_tenth_of_a_metre_scores_zero() -> None:
    column = draw_ground(Family.GRADIENT, np.random.default_rng(2))
    ground = profile_truth(described(ColumnGround(column=column))).column_at(10.0)
    depths_m = np.arange(0.0, 20.0, 0.1)

    def layer_shear_velocity_m_per_s(depth_m: float) -> float:
        top_m = 0.0
        for thickness_m, shear_velocity_m_per_s in zip(
            ground.thicknesses_m[:-1].tolist(),
            ground.shear_velocities_m_per_s[:-1].tolist(),
            strict=True,
        ):
            if depth_m < top_m + thickness_m:
                return shear_velocity_m_per_s
            top_m += thickness_m
        return float(ground.shear_velocities_m_per_s[-1])

    model_m_per_s = np.array(
        [layer_shear_velocity_m_per_s(depth_m) for depth_m in depths_m.tolist()]
    )
    assert len(set(model_m_per_s.tolist())) > 2  # a layered ground
    assert shear_velocity_score(depths_m, model_m_per_s, ground, 15.0) == 0.0
    assert shear_velocity_score(depths_m, model_m_per_s * 1.03, ground, 15.0) == pytest.approx(0.03)


@cache
def truth_as(lateral_change: LateralChange) -> ProfileTruth:
    """The truth of a profile of 24 receivers 2 m apart on a gradient ground changing as
    `lateral_change` says."""
    ground = draw_profile_ground(
        Family.GRADIENT, lateral_change, 46.0, np.random.default_rng(2), lattice_step_m=1.0
    )
    return profile_truth(described(ChangingGround(ground=ground)))


def test_mode_0_change_is_the_spread_of_the_true_mode_0_under_the_windows() -> None:
    x_m = np.array(receiver_positions_m(Receivers(count=24, spacing_m=2.0)))
    assert mode_0_change(truth_as(LateralChange.NONE), x_m, 5) == pytest.approx(1.0, abs=1e-9)
    for lateral_change in (LateralChange.VARYING, LateralChange.FAULT):
        truth = truth_as(lateral_change)
        frequencies_hz = np.array([15.0])
        under = [
            truth.mode_under(0, x_m[i], x_m[i + 4], frequencies_hz)[0] for i in range(x_m.size - 4)
        ]
        change = mode_0_change(truth, x_m, 5)
        assert change == pytest.approx(max(under) / min(under), rel=1e-12)
        assert change >= max(under[0], under[-1]) / min(under[0], under[-1])
    assert math.isnan(mode_0_change(truth_as(LateralChange.NONE), x_m, 25))  # no window fits


# The yardstick's reading of an image (ridge_error), on images built with known ridges.

RIDGE_FREQUENCIES_HZ = np.linspace(10.0, 50.0, 41)
RIDGE_VELOCITIES_M_PER_S = np.linspace(100.0, 500.0, 401)
RIDGE_TRUE_M_PER_S = 300.0 - 3.0 * RIDGE_FREQUENCIES_HZ  # m/s, the true mode 0
RIDGE_TRACE_COUNT = 16  # a noise floor of 2/√16 = 0.5


def _image(*ridges: tuple[np.ndarray, float, np.ndarray | None]) -> WindowImage:
    """An image of `ridges` (each its velocities by frequency, height, and the frequencies it
    holds: None, all), 5 m/s wide, over a level 0.05."""
    values = np.full((RIDGE_FREQUENCIES_HZ.size, RIDGE_VELOCITIES_M_PER_S.size), 0.05)
    for velocity_m_per_s, height, where in ridges:
        held = np.ones(RIDGE_FREQUENCIES_HZ.size, bool) if where is None else where
        bump = height * np.exp(
            -(((RIDGE_VELOCITIES_M_PER_S[None, :] - velocity_m_per_s[:, None]) / 5.0) ** 2)
        )
        values = np.where(held[:, None], np.maximum(values, bump), values)
    return WindowImage(
        frequencies_hz=RIDGE_FREQUENCIES_HZ,
        velocities_m_per_s=RIDGE_VELOCITIES_M_PER_S,
        energies=values,
        trace_count=RIDGE_TRACE_COUNT,
    )


def test_the_yardstick_reads_the_slowest_ridge_above_the_noise() -> None:
    half = RIDGE_FREQUENCIES_HZ < 30.0
    on_truth = (RIDGE_TRUE_M_PER_S, 0.8, None)
    # A ridge on the truth: no error.
    assert ridge_error(_image(on_truth), RIDGE_TRUE_M_PER_S, RIDGE_FREQUENCIES_HZ) == 0.0
    # A slower ridge above the noise floor over half the band: it is read there, an error of 1/2.
    slower = (RIDGE_TRUE_M_PER_S - 60.0, 0.7, half)
    assert ridge_error(
        _image(on_truth, slower), RIDGE_TRUE_M_PER_S, RIDGE_FREQUENCIES_HZ
    ) == pytest.approx(half.mean())
    # The same slower ridge under the floor is not read.
    assert (
        ridge_error(
            _image(on_truth, (RIDGE_TRUE_M_PER_S - 60.0, 0.3, half)),
            RIDGE_TRUE_M_PER_S,
            RIDGE_FREQUENCIES_HZ,
        )
        == 0.0
    )
    # No image: 1; no finite truth: NaN.
    assert ridge_error(None, RIDGE_TRUE_M_PER_S, RIDGE_FREQUENCIES_HZ) == 1.0
    assert math.isnan(
        ridge_error(
            _image(on_truth), np.full(RIDGE_FREQUENCIES_HZ.size, np.nan), RIDGE_FREQUENCIES_HZ
        )
    )


def test_the_yardstick_reads_a_ridge_5_percent_off_as_within_5_percent() -> None:
    true_m_per_s = np.full(RIDGE_FREQUENCIES_HZ.size, 200.0)
    # 210 / 200 - 1 is 0.05000000000000004 in floats: 5 % is within 5 %, as for a curve.
    five_percent_off = (np.full(RIDGE_FREQUENCIES_HZ.size, 210.0), 0.8, None)
    assert ridge_error(_image(five_percent_off), true_m_per_s, RIDGE_FREQUENCIES_HZ) == 0.0
    just_over = (np.full(RIDGE_FREQUENCIES_HZ.size, 211.0), 0.8, None)
    assert ridge_error(_image(just_over), true_m_per_s, RIDGE_FREQUENCIES_HZ) == 1.0


def test_the_yardstick_counts_only_the_frequencies_the_truth_holds() -> None:
    # The truth missing over the first third, the ridge only over the middle third: 1/2 of the
    # frequencies the truth holds are missed.
    first, middle = (
        RIDGE_FREQUENCIES_HZ < 23.0,
        (RIDGE_FREQUENCIES_HZ >= 23.0) & (RIDGE_FREQUENCIES_HZ < 37.0),
    )
    true_m_per_s = np.where(first, np.nan, RIDGE_TRUE_M_PER_S)
    error = ridge_error(
        _image((RIDGE_TRUE_M_PER_S, 0.8, middle)), true_m_per_s, RIDGE_FREQUENCIES_HZ
    )
    held = ~first
    assert error == pytest.approx(1 - (middle & held).sum() / held.sum())

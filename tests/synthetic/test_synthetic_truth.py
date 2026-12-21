"""A synthetic profile's truth (paco.synthetic.truth): the ground's columns at the lattice of its
receivers, each mode's true curves there with Q's effect, and mode 0 under a span; and the stored
profiles' records (tests/profiles), which follow their truths."""

import math
from functools import cache
from pathlib import Path

import numpy as np
import pytest
from described_profiles import described
from layered_grounds import layered, layers_of
from sigpipe.algorithms.dispersion.imaging.phase_shift import phase_shift
from sigpipe.algorithms.forward.dispersion.seismic import mode_velocities
from sigpipe.algorithms.forward.waveform.fullwave.runs import Q_REFERENCE_FREQUENCY_HZ
from sigpipe.applications.profile.modeling import ChangingGround, ColumnGround
from sigpipe.objects.dispersion.dispersion import mode_name
from sigpipe.objects.grounds.ground import LateralChange, ProfileGround

from paco.synthetic.families import GRID_FREQUENCIES_HZ, Family, draw_profile_ground
from paco.synthetic.profiles import read_synthetic_profile
from paco.synthetic.truth import (
    MODES,
    POINT_MARGIN_M,
    TRUTH_FILE,
    ProfileTruth,
    load_truth,
    profile_truth,
)

# The lattice of a profile of 24 receivers 2 m apart (described_profiles): the receivers and the
# middle of each pair of neighbours, every metre from 0 to 46.
LATTICE_M = np.arange(0.0, 46.5, 1.0)
SOIL = layered(
    (3.0, 8.0, 10.0),
    (180.0, 320.0, 700.0),
    (450.0, 800.0, 1_600.0),
    (1_800.0, 1_900.0, 2_100.0),
)
# The same ground with every velocity half as much again: its mode 0 faster at every frequency.
STIFFER_SOIL = layered(
    (3.0, 8.0, 10.0),
    (270.0, 480.0, 1_050.0),
    (675.0, 1_200.0, 2_400.0),
    (1_800.0, 1_900.0, 2_100.0),
)
FAULT_M = 20.0
FAULT = ChangingGround(
    ground=ProfileGround(
        change=LateralChange.FAULT,
        left=SOIL,
        right=STIFFER_SOIL,
        change_start_m=FAULT_M,
        change_end_m=FAULT_M,
    )
)


@cache
def drawn_ground(change: LateralChange, seed: int) -> ChangingGround:
    """A steps ground drawn along 46 m, changing as `change` says."""
    rng = np.random.default_rng(seed)
    return ChangingGround(
        ground=draw_profile_ground(Family.STEPS, change, 46.0, rng, lattice_step_m=1.0)
    )


@cache
def fault_truth() -> ProfileTruth:
    return profile_truth(described(FAULT))


def one_ground() -> ColumnGround:
    return ColumnGround(column=SOIL)


# Mode 0 under a span.


def test_mode_0_under_a_span_is_the_mean_of_1_over_c_along_it() -> None:
    truth = profile_truth(described(drawn_ground(LateralChange.VARYING, 6)))
    section = truth.curves_of(0)
    assert section is not None
    assert all(curve.frequencies_hz.size == GRID_FREQUENCIES_HZ.size for curve in section.curves)
    slownesses_s_per_m = np.array([1.0 / curve.velocities_m_per_s for curve in section.curves])
    positions_m = truth.columns.positions_m
    np.testing.assert_allclose(positions_m, LATTICE_M)
    # The slowness is linear between the lattice's points, the span's ends taken where they stand.
    for start_m, end_m in ((0.0, 46.0), (10.0, 11.0), (3.3, 7.7), (20.5, 38.25)):
        points_m = np.concatenate(
            ([start_m], positions_m[(positions_m > start_m) & (positions_m < end_m)], [end_m])
        )
        along = np.array(
            [np.interp(points_m, positions_m, column) for column in slownesses_s_per_m.T]
        )
        expected = 1.0 / (np.trapezoid(along, points_m, axis=1) / (end_m - start_m))
        np.testing.assert_allclose(
            truth.mode_under(0, start_m, end_m, GRID_FREQUENCIES_HZ), expected, rtol=1e-12
        )


def test_mode_0_under_a_span_across_a_fault_is_the_integral_of_1_over_c_along_it() -> None:
    truth = fault_truth()
    frequencies_hz = np.arange(5.0, 60.0, 2.5)
    on_the_left = truth.mode_under(0, 0.0, 10.0, frequencies_hz)
    on_the_right = truth.mode_under(0, 30.0, 46.0, frequencies_hz)
    across = truth.mode_under(0, 0.0, 46.0, frequencies_hz)
    assert np.all(on_the_left < across) and np.all(across < on_the_right)  # the span holds both
    # The ground is the left's at the lattice's point before the fault (19 m), the right's at the
    # one on it (20 m), and 1/c is linear between them: half and half.
    left_fraction = (FAULT_M - 1 + 0.5) / 46.0
    np.testing.assert_allclose(
        1 / across, left_fraction / on_the_left + (1 - left_fraction) / on_the_right, rtol=1e-12
    )


def test_mode_0_under_a_span_is_the_same_either_way_round_and_at_a_point_its_grounds() -> None:
    truth = fault_truth()
    frequencies_hz = np.arange(3.0, 90.0, 0.5)
    np.testing.assert_array_equal(
        truth.mode_under(0, 5.0, 30.0, frequencies_hz),
        truth.mode_under(0, 30.0, 5.0, frequencies_hz),
    )
    section = truth.curves_of(0)
    assert section is not None
    curve = section.curves[int(np.searchsorted(truth.columns.positions_m, 7.0))]
    np.testing.assert_allclose(
        truth.mode_under(0, 7.0, 7.0, GRID_FREQUENCIES_HZ), curve.velocities_m_per_s, rtol=1e-12
    )


def test_mode_0_under_a_span_of_float_noise_is_its_point() -> None:
    # On the fault's ramp (1/c linear from 19 to 20 m), a span a float step long, as another sum
    # makes a point: the point's mode 0 (exact: both read at the point).
    truth = fault_truth()
    point = truth.mode_under(0, 19.5, 19.5, GRID_FREQUENCIES_HZ)

    np.testing.assert_array_equal(
        truth.mode_under(0, 19.5, math.nextafter(19.5, math.inf), GRID_FREQUENCIES_HZ), point
    )


def test_mode_0_under_is_read_between_the_grids_frequencies_and_is_nan_off_it() -> None:
    truth = fault_truth()
    on_grid = truth.mode_under(0, 0.0, 46.0, np.array([12.0, 12.5, 40.0, 40.5]))
    between = truth.mode_under(0, 0.0, 46.0, np.array([12.25, 40.25]))
    # 1/c is linear in the frequency between two points of the grid.
    np.testing.assert_allclose(
        1.0 / between,
        [(1 / on_grid[0] + 1 / on_grid[1]) / 2, (1 / on_grid[2] + 1 / on_grid[3]) / 2],
    )
    off = truth.mode_under(0, 0.0, 46.0, np.array([0.5, GRID_FREQUENCIES_HZ[-1] + 1.0]))
    assert np.isnan(off).all()


def test_mode_0_under_needs_one_dimensional_frequencies() -> None:
    truth = fault_truth()
    assert np.isfinite(truth.mode_under(0, 0.0, 46.0, GRID_FREQUENCIES_HZ)).all()  # known on GRID
    with pytest.raises(ValueError, match="one-dimensional"):
        truth.mode_under(0, 0.0, 46.0, np.ones((2, 2)))


def test_a_higher_mode_under_a_point_is_its_curve_there_and_nan_below_its_cutoff() -> None:
    truth = fault_truth()
    section = truth.curves_of(1)
    assert section is not None
    curve = section.curves[int(np.searchsorted(truth.columns.positions_m, 7.0))]
    np.testing.assert_allclose(
        truth.mode_under(1, 7.0, 7.0, curve.frequencies_hz), curve.velocities_m_per_s, rtol=1e-12
    )
    below = np.array([curve.frequencies_hz[0] - 0.5])  # on the grid, under mode 1's first point
    assert curve.frequencies_hz[0] - 0.5 >= GRID_FREQUENCIES_HZ[0]
    assert np.isnan(truth.mode_under(1, 7.0, 7.0, below)).all()


# The curves.


def test_a_ground_unchanged_along_the_profile_has_one_curve_under_every_lattice_position() -> None:
    truth = profile_truth(described(one_ground()))
    section = truth.curves_of(0)
    assert section is not None and len(section.curves) == LATTICE_M.size
    first = section.curves[0].velocities_m_per_s
    assert all(np.array_equal(curve.velocities_m_per_s, first) for curve in section.curves)
    np.testing.assert_allclose(
        truth.mode_under(0, 0.0, 11.0, GRID_FREQUENCIES_HZ), first, rtol=1e-12
    )


def test_a_profile_without_attenuation_is_elastic_its_truth_too() -> None:
    truth = profile_truth(described(one_ground(), quality_factor=None))
    elastic_m_per_s = mode_velocities(
        SOIL, GRID_FREQUENCIES_HZ, wave_type="rayleigh", velocity_type="phase", mode_count=3
    )
    # A mode at or above the half-space's Vs is no wave trapped near the surface.
    elastic_m_per_s[elastic_m_per_s >= SOIL.shear_velocities_m_per_s[-1]] = np.nan
    for mode in MODES:
        section = truth.curves_of(mode)
        assert section is not None
        known = np.isfinite(elastic_m_per_s[mode])
        for curve in section.curves:
            assert (curve.wave_type, curve.velocity_type, curve.mode) == ("rayleigh", "phase", mode)
            np.testing.assert_array_equal(curve.frequencies_hz, GRID_FREQUENCIES_HZ[known])
            np.testing.assert_array_equal(curve.velocities_m_per_s, elastic_m_per_s[mode][known])


def test_attenuation_speeds_mode_0_up_above_the_reference_frequency_and_slows_it_below() -> None:
    # Constant Q (Kjartansson): where mode 0 is not dispersive its velocity goes as
    # (f / Q_REFERENCE_FREQUENCY_HZ) ** gamma, gamma = arctan(1 / Q) / pi, and it is the elastic
    # one at the reference frequency.
    elastic_truth = profile_truth(described(one_ground(), quality_factor=None))
    attenuated_truth = profile_truth(described(one_ground(), quality_factor=30.0))
    frequencies_hz = np.array([2.0, Q_REFERENCE_FREQUENCY_HZ, 30.0, 100.0])
    ratios = attenuated_truth.mode_under(0, 0.0, 46.0, frequencies_hz) / elastic_truth.mode_under(
        0, 0.0, 46.0, frequencies_hz
    )
    gamma = math.atan(1 / 30.0) / math.pi
    assert ratios[1] == pytest.approx(1.0, abs=1e-12)
    assert ratios[0] < 1.0 < ratios[2]
    assert ratios[3] == pytest.approx((100.0 / Q_REFERENCE_FREQUENCY_HZ) ** gamma, abs=3e-3)


def test_the_curves_are_each_positions_modes_in_order() -> None:
    truth = profile_truth(described(drawn_ground(LateralChange.VARYING, 6)))
    for mode in MODES:
        section = truth.curves_of(mode)
        assert section is not None and mode_name("rayleigh", mode) in truth.curves
        for curve in section.curves:
            assert (curve.wave_type, curve.velocity_type, curve.mode) == ("rayleigh", "phase", mode)
            # At its column's place under no receivers, as sigpipe models a curve: a point of the
            # lattice.
            assert curve.acquisition is None and curve.position is not None
            assert np.min(np.abs(LATTICE_M - curve.position.x_m)) <= POINT_MARGIN_M
            assert set(curve.frequencies_hz) <= set(GRID_FREQUENCIES_HZ)
            assert np.all(np.isfinite(curve.velocities_m_per_s) & (curve.velocities_m_per_s > 0))
    mode_0, mode_1 = truth.curves_of(0), truth.curves_of(1)
    assert mode_0 is not None and mode_1 is not None
    assert len(mode_0.curves) == LATTICE_M.size  # mode 0 under every position
    # A higher mode is faster at a frequency both hold.
    first_0, first_1 = mode_0.curves[0], mode_1.curves[0]
    common_hz = np.intersect1d(first_0.frequencies_hz, first_1.frequencies_hz)
    assert common_hz.size > 0
    slower = np.interp(common_hz, first_0.frequencies_hz, first_0.velocities_m_per_s)
    faster = np.interp(common_hz, first_1.frequencies_hz, first_1.velocities_m_per_s)
    assert np.all(slower < faster)


def test_a_mode_no_position_has_has_no_curves() -> None:
    half_space = layered((1_000.0,), (300.0,), (600.0,), (1_800.0,))
    truth = profile_truth(described(ColumnGround(column=half_space)))
    assert truth.curves_of(0) is not None  # a half-space has its Rayleigh wave alone
    assert truth.curves_of(1) is None and truth.curves_of(2) is None
    assert set(truth.curves) == {mode_name("rayleigh", 0)}


# The columns.


def test_the_truth_holds_the_ground_at_the_lattice_as_a_velocity_section() -> None:
    ground = drawn_ground(LateralChange.CHANNEL, 4)
    truth = profile_truth(described(ground))
    np.testing.assert_allclose(truth.columns.positions_m, LATTICE_M)
    for position_m, column in zip(LATTICE_M, truth.columns.models, strict=True):
        assert layers_of(column) == layers_of(ground.ground.column(float(position_m)))


def test_column_at_gives_the_ground_under_a_position() -> None:
    truth = fault_truth()
    assert layers_of(truth.column_at(0.0)) == layers_of(SOIL)
    assert layers_of(truth.column_at(FAULT_M - 1)) == layers_of(SOIL)
    assert layers_of(truth.column_at(FAULT_M)) == layers_of(STIFFER_SOIL)
    # Past the ends, the end's.
    assert layers_of(truth.column_at(-30.0)) == layers_of(SOIL)
    assert layers_of(truth.column_at(46.0 + 30.0)) == layers_of(STIFFER_SOIL)


def test_the_truth_reads_back(tmp_path: Path) -> None:
    truth = fault_truth()
    truth.save(tmp_path / TRUTH_FILE)
    assert load_truth(tmp_path) == truth


# The stored profiles (tests/profiles, as `modeled_profiles` copies them with their truths): the
# records that follow the truths.

PROFILES = ("active", "active_clean")


def ridge_errors(
    folder: Path, record: str, receivers: slice, band_hz: tuple[float, float]
) -> np.ndarray:
    """The error |picked / true - 1| at each frequency of `band_hz` of the phase-shift image of
    `record` over the stored profile's `receivers`: the velocity of its highest energy, from 100
    m/s, against the truth's mode 0 under those receivers. Its ground's slowest wave, its top
    layer's Rayleigh wave, travels at about 165 m/s; slower, the image holds mode 0's spatial alias
    alone (52 to 59 m/s from 35 Hz up, the receivers 2 m apart), as high as mode 0 itself."""
    synthetic = read_synthetic_profile(folder)
    x_m = synthetic.receiver_positions_m[receivers]
    shot_m = next(shot.position_m for shot in synthetic.drew.shots if shot.record == record)
    frequencies_hz, velocities_m_per_s, energies = phase_shift(
        synthetic.records[record].amplitudes[receivers],
        synthetic.description.record.sampling_frequency_hz,
        np.abs(x_m - shot_m),
        min_frequency_hz=band_hz[0],
        max_frequency_hz=band_hz[1],
        min_velocity_m_per_s=100.0,
        max_velocity_m_per_s=1_000.0,
        velocity_count=1_801,
    )
    picked_m_per_s = velocities_m_per_s[energies.argmax(axis=1)]
    true_m_per_s = synthetic.truth.mode_under(0, float(x_m[0]), float(x_m[-1]), frequencies_hz)
    return np.abs(picked_m_per_s / true_m_per_s - 1)


@pytest.mark.parametrize("name", PROFILES)
def test_a_records_image_follows_the_true_mode_0(
    name: str, modeled_profiles: dict[str, Path]
) -> None:
    # The records and the truth are one model: a shot's phase-shift image over the whole array has
    # its ridge on the mode 0 the truth gives for the array, from 10 to 40 Hz. Measured on the five
    # shots of both profiles: the median error 0.18 to 0.46 %; the bar, 1 %.
    folder = modeled_profiles[name]
    for record in read_synthetic_profile(folder).records:
        errors = ridge_errors(folder, record, slice(None), (10.0, 40.0))
        assert np.median(errors) < 0.01, record


@pytest.mark.parametrize("name", PROFILES)
def test_the_far_half_of_an_end_shots_array_follows_the_true_mode_0_too(
    name: str, modeled_profiles: dict[str, Path]
) -> None:
    # Receivers 12 to 23 of the shot 44 to 66 m off the profile's start, from 25 to 45 Hz: the
    # median error 0.37 and 0.36 % on the two profiles, every frequency within 5 %; the bars, 1 %
    # and 95 %.
    errors = ridge_errors(modeled_profiles[name], "1.mseed", slice(12, 24), (25.0, 45.0))
    assert np.median(errors) < 0.01 and np.mean(errors <= 0.05) >= 0.95

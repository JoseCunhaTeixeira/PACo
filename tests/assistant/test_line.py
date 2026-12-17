"""The usual rules of a line's windows: the places spread along the whole line, the ladder of
window lengths, the images' band within the records' usable band, the velocity grid an image
asks where its ridge peaks on the grid's edge."""

import math

import numpy as np
from sigpipe.algorithms.dispersion.resolution import plane_wave_columns
from sigpipe.objects.acquisition.acquisition import LinearAcquisition
from sigpipe.objects.coordinate import Coordinate
from sigpipe.objects.dispersion.dispersion import DispersionImage
from sigpipe.objects.measures.report import ImageReport
from sigpipe.pipelines.steps.dispersion import DispersionPhaseShift

from paco.assistant.line import cap_band, grid_asked, ladder, trial_indices

RECEIVER_COUNT = 24
ACQUISITION = LinearAcquisition(
    source=Coordinate(x_m=0.0, y_m=0.0, z_m=0.0),
    receivers=tuple(Coordinate(x_m=2.0 + k, y_m=0.0, z_m=0.0) for k in range(RECEIVER_COUNT)),
)
FREQUENCIES_HZ = np.arange(5.0, 60.5, 0.5)
VELOCITIES_M_PER_S = np.arange(10.0, 1_001.0, 1.0)
MODE_0 = 150 + 250 * np.exp(-FREQUENCIES_HZ / 15)


def test_trial_windows_reach_both_ends_of_the_line() -> None:
    assert trial_indices(100, 27)[0] == 0 and trial_indices(100, 27)[-1] == 99
    assert len(trial_indices(100, 27)) == 27
    assert trial_indices(10, 27) == list(range(10))
    assert trial_indices(0, 27) == []


def test_the_ladder_offers_the_lengths_up_to_half_the_line() -> None:
    # Longer windows lose the lateral detail the line was shot for.
    assert ladder(96) == (5, 7, 9, 11, 13, 15, 17, 21, 25, 33, 41, 47)
    assert ladder(48) == (5, 7, 9, 11, 13, 15, 17, 21)
    assert ladder(24) == (5, 7, 9, 11)
    # A line too short for any: the shortest that fits it, else the whole line.
    assert ladder(8) == (5,)
    assert ladder(4) == (4,)


def _band(min_hz: float, max_hz: float) -> DispersionPhaseShift:
    return DispersionPhaseShift(
        wave_type="rayleigh",
        min_frequency_hz=min_hz,
        max_frequency_hz=max_hz,
        min_velocity_m_per_s=1.0,
        max_velocity_m_per_s=1_000.0,
        velocity_count=1_000,
    )


def test_the_images_band_is_capped_at_the_records_usable_band_never_widened() -> None:
    usable = [(4.0, 35.0), (5.0, 40.0), (6.0, 45.0), None]
    settings, _ = cap_band(_band(0.0, 100.0), usable, nyquist_frequency_hz=500.0)
    assert settings == {
        "DispersionPhaseShift.max_frequency_hz": 40.0,
        "DispersionPhaseShift.min_frequency_hz": 5.0,
    }
    assert cap_band(_band(10.0, 30.0), usable, nyquist_frequency_hz=500.0)[0] == {}
    # A band the user gave stays, said.
    settings, notes = cap_band(
        _band(0.0, 100.0),
        usable,
        nyquist_frequency_hz=500.0,
        given=("DispersionPhaseShift.max_frequency_hz",),
    )
    assert settings == {"DispersionPhaseShift.min_frequency_hz": 5.0}
    assert any("kept as given" in note for note in notes)
    # The band set wholly under the usable band: widened, to its top.
    settings, _ = cap_band(_band(0.0, 3.0), usable, nyquist_frequency_hz=500.0)
    assert settings["DispersionPhaseShift.max_frequency_hz"] == 40.0


def test_a_band_set_wholly_above_the_usable_band_comes_down_to_it() -> None:
    # The choices' lowest over a line's usable top (a passive line's low band): cut, the band
    # would be empty; its bottom comes down to the usable band's, as a band under it goes up.
    usable = [(4.0, 35.0), (5.0, 40.0), (6.0, 45.0), None]
    settings, notes = cap_band(_band(50.0, 100.0), usable, nyquist_frequency_hz=500.0)

    assert settings == {
        "DispersionPhaseShift.max_frequency_hz": 40.0,
        "DispersionPhaseShift.min_frequency_hz": 5.0,
    }
    assert any("lies above" in note for note in notes)


def _image(minimum_m_per_s: float = 10.0) -> DispersionImage:
    """Mode 0 alone, MODE_0, as a perfect plane wave images through ACQUISITION, over the noise
    floor; on a grid from `minimum_m_per_s`."""
    velocities_m_per_s = VELOCITIES_M_PER_S[minimum_m_per_s <= VELOCITIES_M_PER_S]
    grid = DispersionImage(
        energies=np.zeros((FREQUENCIES_HZ.size, velocities_m_per_s.size)),
        frequencies_hz=FREQUENCIES_HZ,
        velocities_m_per_s=velocities_m_per_s,
        wave_type="rayleigh",
        velocity_type="phase",
        acquisition=ACQUISITION,
        position=ACQUISITION.mid_position_m,
    )
    plane_wave = plane_wave_columns(grid, FREQUENCIES_HZ, MODE_0)
    return grid.replace(energies=1 / math.sqrt(RECEIVER_COUNT) + plane_wave)


def _image_report(low: int = 0, high: int = 0) -> ImageReport:
    """An image's report, every column coherent, `low` and `high` of them peaking on the grid's
    lowest and highest velocities."""
    columns = FREQUENCIES_HZ.size
    return ImageReport(
        measures=(),
        coherent_columns=np.ones(columns, dtype=bool),
        coherent_band_hz=(5.0, 60.0),
        low_edge_column_count=low,
        high_edge_column_count=high,
        competing_columns=np.zeros(columns, dtype=bool),
        coherent_band_fraction=1.0,
        usable_band_hz=(5.0, 60.0),
    )


def test_an_image_asks_a_grid_reaching_higher_for_a_ridge_on_its_top() -> None:
    asked = grid_asked(_image(), _image_report(high=FREQUENCIES_HZ.size))

    assert asked == {"DispersionPhaseShift.max_velocity_m_per_s": 1_500.0}


def test_an_image_asks_a_grid_reaching_lower_for_a_ridge_on_its_bottom() -> None:
    asked = grid_asked(_image(60.0), _image_report(low=FREQUENCIES_HZ.size))

    assert asked == {"DispersionPhaseShift.min_velocity_m_per_s": 40.0}


def test_an_image_off_the_grid_s_edges_asks_nothing() -> None:
    assert grid_asked(_image(), _image_report()) == {}

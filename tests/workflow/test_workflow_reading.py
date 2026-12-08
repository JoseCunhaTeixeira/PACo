"""The workflow's reading of an image without the truth (paco.workflow.reading): the slowest ridge
followed from its low-frequency lobe up, clean when continuous, rising into the lobe and free of
big jumps; and the line's window length, the one clean at the most xmids."""

import numpy as np
from sigpipe.algorithms.measures.traces import snr_reach

from paco.workflow.images import WindowImage
from paco.workflow.reading import (
    RidgeReading,
    choose_line_length,
    farthest_shot,
    line_verdicts,
    nearest_shot,
    read_ridge,
)

FS = np.linspace(8.0, 60.0, 53)
VS = np.linspace(80.0, 800.0, 721)
MODE_0 = 180.0 + 2_400.0 / FS  # m/s: rising into its lobe at the low frequencies
TRACES = 16  # a noise floor of 0.5


def image(*ridges: tuple[np.ndarray, float, np.ndarray | None]) -> WindowImage:
    """An image of `ridges` (velocities by frequency, height, the frequencies held: None, all),
    6 m/s wide, over a level of 0.05."""
    values = np.full((FS.size, VS.size), 0.05)
    for velocity, height, where in ridges:
        held = np.ones(FS.size, bool) if where is None else where
        bump = height * np.exp(-(((VS[None, :] - velocity[:, None]) / 6.0) ** 2))
        values = np.where(held[:, None], np.maximum(values, bump), values)
    return WindowImage(frequencies=FS, velocities=VS, energies=values, trace_count=TRACES)


def test_a_continuous_ridge_rising_into_its_lobe_is_clean() -> None:
    reading = read_ridge(image((MODE_0, 0.8, None)))
    assert reading.clean and reading.rises and reading.jumps == 0 and reading.covered == 1.0
    np.testing.assert_allclose(reading.vs, MODE_0, atol=1.0)


def test_a_ridge_that_leaps_onto_a_brighter_blob_and_back_is_not_clean() -> None:
    gap = (FS > 30.0) & (FS < 36.0)
    reading = read_ridge(image((MODE_0, 0.8, ~gap), (MODE_0 * 1.6, 0.9, gap)))
    assert reading.jumps >= 1 and not reading.clean


def test_a_small_smooth_bump_stays_clean() -> None:
    bump = 1 + 0.05 * np.exp(-(((FS - 35.0) / 4.0) ** 2))
    assert read_ridge(image((MODE_0 * bump, 0.8, None))).clean


def test_the_slowest_ridge_is_read_not_the_brightest() -> None:
    reading = read_ridge(image((MODE_0, 0.6, None), (MODE_0 * 1.7, 0.95, None)))
    np.testing.assert_allclose(reading.vs, MODE_0, atol=1.0)


def test_an_image_without_energy_reads_no_ridge() -> None:
    quiet = read_ridge(image((MODE_0, 0.3, None)))  # under the floor
    assert not quiet.clean and quiet.covered == 0.0 and np.isnan(quiet.vs).all()
    nothing = read_ridge(None)
    assert not nothing.clean and nothing.covered == 0.0


def test_a_lone_peak_does_not_start_the_ridge() -> None:
    # A slower peak at the lowest frequency alone, with no neighbour at the next ones.
    first = np.arange(FS.size) == 0
    reading = read_ridge(image((MODE_0, 0.8, None), (0.6 * MODE_0, 0.8, first)))
    assert reading.clean and reading.jumps == 0
    np.testing.assert_allclose(reading.vs, MODE_0, atol=1.0)


# A window of 24 receivers 2 m apart, imaged as PAC images it (velocities from 5 m/s, the band
# from 2 Hz): it resolves wavelengths from twice its spacing (4 m) to its span (46 m).
SPACING, SPAN, WIDE_TRACES = 2.0, 46.0, 24
WIDE_FS = np.arange(2.0, 60.5, 1.0)
WIDE_VS = np.arange(5.0, 1_000.5, 1.0)


def wide_image(*ridges: tuple[np.ndarray, float]) -> np.ndarray:
    """`ridges` (velocities by frequency, height) on the wide grid, 6 m/s wide, over 0.05."""
    values = np.full((WIDE_FS.size, WIDE_VS.size), 0.05)
    for velocity, height in ridges:
        bump = height * np.exp(-(((WIDE_VS[None, :] - velocity[:, None]) / 6.0) ** 2))
        values = np.maximum(values, bump)
    return values


def test_aliased_and_unresolved_peaks_are_not_read() -> None:
    mode_0 = 180.0 + 2_400.0 / WIDE_FS
    # The aliases of the energy arriving at once (wavelengths of one spacing), brighter than mode 0,
    # and, under 8 Hz, the unresolved stripes: rows bright and rippled at the wavelengths longer
    # than the window.
    values = wide_image((mode_0, 0.8), (WIDE_FS * SPACING, 0.95))
    unresolved = (WIDE_FS[:, None] < 8.0) & (WIDE_VS[None, :] > WIDE_FS[:, None] * SPAN)
    ripples = 0.85 + 0.1 * np.sin(WIDE_VS[None, :] / 7.0) * np.ones((WIDE_FS.size, 1))
    values = np.where(unresolved, ripples, values)

    reading = read_ridge(
        WindowImage(
            frequencies=WIDE_FS,
            velocities=WIDE_VS,
            energies=values,
            trace_count=WIDE_TRACES,
            spacing_m=SPACING,
            span_m=SPAN,
        )
    )

    resolved = (mode_0 / WIDE_FS <= SPAN) & (mode_0 / WIDE_FS >= 2 * SPACING)  # 10 to 55 Hz
    np.testing.assert_allclose(reading.vs[resolved], mode_0[resolved], atol=1.0)
    assert np.isnan(reading.vs[~resolved]).all()
    assert reading.clean and reading.jumps == 0


def test_the_band_past_where_mode_0_aliases_is_not_held_against_it() -> None:
    # Slow enough to alias past about 27 Hz on receivers 2 m apart, a faster mode readable over
    # the whole band: mode 0 read to where it aliases, not continued onto the faster one, and all of
    # the band it can be read in.
    mode_0 = 100.0 + 400.0 / WIDE_FS
    values = wide_image((mode_0, 0.8), (3.0 * mode_0, 0.8))

    reading = read_ridge(
        WindowImage(
            frequencies=WIDE_FS,
            velocities=WIDE_VS,
            energies=values,
            trace_count=WIDE_TRACES,
            spacing_m=SPACING,
            span_m=SPAN,
        )
    )

    readable = (mode_0 / WIDE_FS >= 2 * SPACING) & (mode_0 / WIDE_FS <= SPAN)
    np.testing.assert_allclose(reading.vs[readable], mode_0[readable], atol=1.0)
    assert np.isnan(reading.vs[~readable]).all()
    assert reading.jumps == 0 and reading.covered == 1.0 and reading.clean


def test_isolated_peaks_past_the_ridges_end_are_not_followed() -> None:
    # Mode 0 up to 40 Hz, then peaks above the floor at single frequencies, scattered: noise.
    ends = FS <= 40.0
    noise = [
        (np.isclose(FS, f), v)
        for f, v in ((44.0, 300.0), (47.0, 150.0), (51.0, 420.0), (55.0, 200.0))
    ]
    reading = read_ridge(
        image((MODE_0, 0.8, ends), *((np.full(FS.size, v), 0.8, at) for at, v in noise))
    )
    assert np.isnan(reading.vs[~ends]).all() and reading.jumps == 0
    assert reading.covered == 1.0 and reading.clean


def test_a_length_missing_the_low_end_another_reads_is_not_clean_there() -> None:
    # At one position, the longer window reads mode 0 from 8 Hz, the shorter from 30 Hz only (its
    # span resolves no longer wavelengths): each image clean on its own, the shorter not beside it.
    low = FS < 30.0
    long_reading = read_ridge(image((MODE_0, 0.8, None)))
    short_reading = read_ridge(image((MODE_0, 0.8, ~low)))
    assert long_reading.clean and short_reading.clean
    assert line_verdicts({9: [short_reading], 24: [long_reading]}) == {9: [False], 24: [True]}
    assert choose_line_length({9: [short_reading], 24: [long_reading]}) == 24


def _reading(velocity: np.ndarray, clean: bool) -> RidgeReading:
    return RidgeReading(fs=FS, vs=velocity, covered=1.0, jumps=0, rises=True, clean=clean)


def test_the_length_clean_at_most_xmids_is_chosen() -> None:
    readings = {
        5: [_reading(MODE_0, True), _reading(MODE_0, True), _reading(MODE_0, False)],
        9: [_reading(MODE_0, True), _reading(MODE_0, True), _reading(MODE_0, True)],
        13: [_reading(MODE_0, False), _reading(MODE_0, True), _reading(MODE_0, True)],
    }
    assert choose_line_length(readings) == 9


def test_a_tie_goes_to_the_most_consistent_length() -> None:
    readings = {
        5: [_reading(MODE_0, True), _reading(MODE_0 * 1.3, True)],
        9: [_reading(MODE_0, True), _reading(MODE_0 * 1.02, True)],
        13: [_reading(MODE_0, True), _reading(MODE_0 * 1.02, True)],
    }
    assert choose_line_length(readings) == 9  # as consistent as 13, and shorter


# The shot range per xmid.


def test_the_nearest_shot_is_half_the_longest_wavelength_read() -> None:
    reading = RidgeReading(
        fs=np.array([10.0, 20.0, 40.0]),
        vs=np.array([400.0, 300.0, 250.0]),
        covered=1.0,
        jumps=0,
        rises=True,
        clean=True,
    )
    assert nearest_shot(reading) == 20.0  # 400 m/s at 10 Hz: 40 m


def test_without_a_ridge_no_nearest_shot_is_asked() -> None:
    assert (
        nearest_shot(
            RidgeReading(
                fs=FS, vs=np.full(FS.size, np.nan), covered=0.0, jumps=0, rises=False, clean=False
            )
        )
        is None
    )
    assert nearest_shot(read_ridge(None)) is None


def test_the_farthest_shot_is_where_the_signal_falls_under_the_threshold() -> None:
    # Two records' traces, their SNR falling from 20 dB at the shot by 0.4 dB a metre: under
    # 2 dB past 45 m.
    offsets = np.arange(1.0, 100.0, 1.0)
    measured = [(offsets, 20.0 - 0.4 * offsets), (offsets + 0.5, 20.0 - 0.4 * (offsets + 0.5))]
    reach = farthest_shot(measured, 2.0, 5.0)
    assert reach == snr_reach(measured, 2.0, 5.0)
    assert reach is not None and 40.0 <= reach <= 50.0

"""The workflow's reading of an image without the truth (paco.synthetic.reading): the slowest ridge
followed from its low-frequency lobe up, clean when continuous, rising into the lobe and free of
big jumps; and the profile's window length, the one clean at the most xmids."""

import numpy as np
from sigpipe.algorithms.measures.traces import snr_reach

from paco.synthetic.images import WindowImage
from paco.synthetic.reading import (
    RidgeReading,
    choose_profile_length,
    farthest_shot,
    lies_on_mode_0,
    nearest_shot,
    profile_verdicts,
    read_ridge,
)

FREQUENCIES_HZ = np.linspace(8.0, 60.0, 53)
VELOCITIES_M_PER_S = np.linspace(80.0, 800.0, 721)
# Mode 0, rising into its lobe at the low frequencies.
MODE_0_M_PER_S = 180.0 + 2_400.0 / FREQUENCIES_HZ
TRACE_COUNT = 16  # a noise floor of 0.5


def image(*ridges: tuple[np.ndarray, float, np.ndarray | None]) -> WindowImage:
    """An image of `ridges` (velocities by frequency, height, the frequencies held: None, all),
    6 m/s wide, over a level of 0.05."""
    values = np.full((FREQUENCIES_HZ.size, VELOCITIES_M_PER_S.size), 0.05)
    for velocity_m_per_s, height, where in ridges:
        held = np.ones(FREQUENCIES_HZ.size, bool) if where is None else where
        bump = height * np.exp(
            -(((VELOCITIES_M_PER_S[None, :] - velocity_m_per_s[:, None]) / 6.0) ** 2)
        )
        values = np.where(held[:, None], np.maximum(values, bump), values)
    return WindowImage(
        frequencies_hz=FREQUENCIES_HZ,
        velocities_m_per_s=VELOCITIES_M_PER_S,
        energies=values,
        trace_count=TRACE_COUNT,
    )


def test_a_continuous_ridge_rising_into_its_lobe_is_clean() -> None:
    reading = read_ridge(image((MODE_0_M_PER_S, 0.8, None)))
    assert reading.clean and reading.rises and reading.jumps == 0 and reading.covered == 1.0
    np.testing.assert_allclose(reading.velocities_m_per_s, MODE_0_M_PER_S, atol=1.0)


def test_a_ridge_that_leaps_onto_a_brighter_blob_and_back_is_not_clean() -> None:
    gap = (FREQUENCIES_HZ > 30.0) & (FREQUENCIES_HZ < 36.0)
    reading = read_ridge(image((MODE_0_M_PER_S, 0.8, ~gap), (MODE_0_M_PER_S * 1.6, 0.9, gap)))
    assert reading.jumps >= 1 and not reading.clean


def test_a_small_smooth_bump_stays_clean() -> None:
    bump = 1 + 0.05 * np.exp(-(((FREQUENCIES_HZ - 35.0) / 4.0) ** 2))
    assert read_ridge(image((MODE_0_M_PER_S * bump, 0.8, None))).clean


# Past 40 Hz, where mode 0 fades, a fast event (650 m/s, 2.7 times mode 0 there) holds the only
# ridge.
FADES = FREQUENCIES_HZ >= 40.0
FAST_EVENT_M_PER_S = np.full(FREQUENCIES_HZ.size, 650.0)


def test_a_ridge_leaping_for_good_onto_one_twice_as_fast_ends_there() -> None:
    reading = read_ridge(image((MODE_0_M_PER_S, 0.8, ~FADES), (FAST_EVENT_M_PER_S, 0.9, FADES)))
    np.testing.assert_allclose(reading.velocities_m_per_s[~FADES], MODE_0_M_PER_S[~FADES], atol=1.0)
    assert np.isnan(reading.velocities_m_per_s[FADES]).all()
    assert reading.clean and reading.jumps == 0 and reading.covered == 1.0


def test_a_leap_onto_a_much_faster_ridge_and_back_stays_a_break() -> None:
    gap = (FREQUENCIES_HZ > 30.0) & (FREQUENCIES_HZ < 36.0)
    reading = read_ridge(image((MODE_0_M_PER_S, 0.8, ~gap), (FAST_EVENT_M_PER_S, 0.9, gap)))
    assert reading.jumps >= 1 and not reading.clean


def test_a_leap_for_good_onto_a_ridge_under_twice_as_fast_stays_a_break() -> None:
    # Past 40 Hz the only ridge 1.6 times as fast as mode 0, as mode 1 can be: not a fast event.
    reading = read_ridge(image((MODE_0_M_PER_S, 0.8, ~FADES), (MODE_0_M_PER_S * 1.6, 0.9, FADES)))
    assert reading.jumps >= 1 and not reading.clean


def test_a_curve_wholly_twice_as_fast_as_the_slowest_ridge_is_not_mode_0() -> None:
    reading = read_ridge(image((MODE_0_M_PER_S, 0.8, None)))  # 480 m/s at its fastest (8 Hz)
    fast_event = np.array([1_000.0, 1_100.0, 1_250.0])
    assert not lies_on_mode_0(fast_event, reading)
    assert lies_on_mode_0(MODE_0_M_PER_S[10:30], reading)
    # Its slowest pick under twice the ridge's fastest: it may be mode 0's lobe, as labelled.
    assert lies_on_mode_0(np.array([700.0, 900.0]), reading)
    # No ridge read: as labelled.
    assert lies_on_mode_0(fast_event, read_ridge(None))


def test_a_leap_off_the_ridge_leaves_mode_0_measured_by_its_lobe() -> None:
    # One frequency where mode 0's ridge holds no peak: the reading leaps onto a fast event there
    # and comes back (no break: its two steps share each other). A curve wholly on the event is
    # still not mode 0: mode 0 is measured by its lobe, where the reading starts (480 m/s at 8 Hz).
    velocities_m_per_s = MODE_0_M_PER_S.copy()
    velocities_m_per_s[37] = 2_500.0
    reading = RidgeReading(
        frequencies_hz=FREQUENCIES_HZ,
        velocities_m_per_s=velocities_m_per_s,
        covered=1.0,
        jumps=0,
        rises=True,
        clean=True,
    )
    assert not lies_on_mode_0(np.array([1_700.0, 2_200.0, 2_900.0]), reading)
    assert lies_on_mode_0(MODE_0_M_PER_S[10:30], reading)


def test_the_slowest_ridge_is_read_not_the_brightest() -> None:
    reading = read_ridge(image((MODE_0_M_PER_S, 0.6, None), (MODE_0_M_PER_S * 1.7, 0.95, None)))
    np.testing.assert_allclose(reading.velocities_m_per_s, MODE_0_M_PER_S, atol=1.0)


def test_an_image_without_energy_reads_no_ridge() -> None:
    quiet = read_ridge(image((MODE_0_M_PER_S, 0.3, None)))  # under the floor
    assert not quiet.clean and quiet.covered == 0.0 and np.isnan(quiet.velocities_m_per_s).all()
    nothing = read_ridge(None)
    assert not nothing.clean and nothing.covered == 0.0


def test_a_lone_peak_does_not_start_the_ridge() -> None:
    # A slower peak at the lowest frequency alone, with no neighbour at the next ones.
    first = np.arange(FREQUENCIES_HZ.size) == 0
    reading = read_ridge(image((MODE_0_M_PER_S, 0.8, None), (0.6 * MODE_0_M_PER_S, 0.8, first)))
    assert reading.clean and reading.jumps == 0
    np.testing.assert_allclose(reading.velocities_m_per_s, MODE_0_M_PER_S, atol=1.0)


# A window of 24 receivers 2 m apart, imaged as PAC images it (velocities from 5 m/s, the band
# from 2 Hz): it resolves wavelengths from twice its spacing (4 m) to its span (46 m).
SPACING_M, SPAN_M, WIDE_TRACE_COUNT = 2.0, 46.0, 24
WIDE_FREQUENCIES_HZ = np.arange(2.0, 60.5, 1.0)
WIDE_VELOCITIES_M_PER_S = np.arange(5.0, 1_000.5, 1.0)


def wide_image(*ridges: tuple[np.ndarray, float]) -> np.ndarray:
    """`ridges` (velocities by frequency, height) on the wide grid, 6 m/s wide, over 0.05."""
    values = np.full((WIDE_FREQUENCIES_HZ.size, WIDE_VELOCITIES_M_PER_S.size), 0.05)
    for velocity_m_per_s, height in ridges:
        bump = height * np.exp(
            -(((WIDE_VELOCITIES_M_PER_S[None, :] - velocity_m_per_s[:, None]) / 6.0) ** 2)
        )
        values = np.maximum(values, bump)
    return values


def test_aliased_and_unresolved_peaks_are_not_read() -> None:
    mode_0_m_per_s = 180.0 + 2_400.0 / WIDE_FREQUENCIES_HZ
    # The aliases of the energy arriving at once (wavelengths of one spacing), brighter than mode 0,
    # and, under 8 Hz, the unresolved stripes: rows bright and rippled at the wavelengths longer
    # than the window.
    values = wide_image((mode_0_m_per_s, 0.8), (WIDE_FREQUENCIES_HZ * SPACING_M, 0.95))
    unresolved = (WIDE_FREQUENCIES_HZ[:, None] < 8.0) & (
        WIDE_VELOCITIES_M_PER_S[None, :] > WIDE_FREQUENCIES_HZ[:, None] * SPAN_M
    )
    ripples = 0.85 + 0.1 * np.sin(WIDE_VELOCITIES_M_PER_S[None, :] / 7.0) * np.ones(
        (WIDE_FREQUENCIES_HZ.size, 1)
    )
    values = np.where(unresolved, ripples, values)

    reading = read_ridge(
        WindowImage(
            frequencies_hz=WIDE_FREQUENCIES_HZ,
            velocities_m_per_s=WIDE_VELOCITIES_M_PER_S,
            energies=values,
            trace_count=WIDE_TRACE_COUNT,
            spacing_m=SPACING_M,
            span_m=SPAN_M,
        )
    )

    resolved = (mode_0_m_per_s / WIDE_FREQUENCIES_HZ <= SPAN_M) & (
        mode_0_m_per_s / WIDE_FREQUENCIES_HZ >= 2 * SPACING_M
    )  # 10 to 55 Hz
    np.testing.assert_allclose(
        reading.velocities_m_per_s[resolved], mode_0_m_per_s[resolved], atol=1.0
    )
    assert np.isnan(reading.velocities_m_per_s[~resolved]).all()
    assert reading.clean and reading.jumps == 0


def test_the_band_past_where_mode_0_aliases_is_not_held_against_it() -> None:
    # Slow enough to alias past about 27 Hz on receivers 2 m apart, a faster mode readable over
    # the whole band: mode 0 read to where it aliases, not continued onto the faster one, and all of
    # the band it can be read in.
    mode_0_m_per_s = 100.0 + 400.0 / WIDE_FREQUENCIES_HZ
    values = wide_image((mode_0_m_per_s, 0.8), (3.0 * mode_0_m_per_s, 0.8))

    reading = read_ridge(
        WindowImage(
            frequencies_hz=WIDE_FREQUENCIES_HZ,
            velocities_m_per_s=WIDE_VELOCITIES_M_PER_S,
            energies=values,
            trace_count=WIDE_TRACE_COUNT,
            spacing_m=SPACING_M,
            span_m=SPAN_M,
        )
    )

    readable = (mode_0_m_per_s / WIDE_FREQUENCIES_HZ >= 2 * SPACING_M) & (
        mode_0_m_per_s / WIDE_FREQUENCIES_HZ <= SPAN_M
    )
    np.testing.assert_allclose(
        reading.velocities_m_per_s[readable], mode_0_m_per_s[readable], atol=1.0
    )
    assert np.isnan(reading.velocities_m_per_s[~readable]).all()
    assert reading.jumps == 0 and reading.covered == 1.0 and reading.clean


def test_isolated_peaks_past_the_ridges_end_are_not_followed() -> None:
    # Mode 0 up to 40 Hz, then peaks above the floor at single frequencies, scattered: noise.
    ridge = FREQUENCIES_HZ <= 40.0
    noise = [
        (np.isclose(FREQUENCIES_HZ, frequency_hz), velocity_m_per_s)
        for frequency_hz, velocity_m_per_s in (
            (44.0, 300.0),
            (47.0, 150.0),
            (51.0, 420.0),
            (55.0, 200.0),
        )
    ]
    scattered = (
        (np.full(FREQUENCIES_HZ.size, velocity_m_per_s), 0.8, at) for at, velocity_m_per_s in noise
    )
    reading = read_ridge(image((MODE_0_M_PER_S, 0.8, ridge), *scattered))
    assert np.isnan(reading.velocities_m_per_s[~ridge]).all() and reading.jumps == 0
    assert reading.covered == 1.0 and reading.clean


def test_a_length_missing_the_low_end_another_reads_is_not_clean_there() -> None:
    # At one position, the longer window reads mode 0 from 8 Hz, the shorter from 30 Hz only (its
    # span resolves no longer wavelengths): each image clean on its own, the shorter not beside it.
    low = FREQUENCIES_HZ < 30.0
    long_reading = read_ridge(image((MODE_0_M_PER_S, 0.8, None)))
    short_reading = read_ridge(image((MODE_0_M_PER_S, 0.8, ~low)))
    assert long_reading.clean and short_reading.clean
    assert profile_verdicts({9: [short_reading], 24: [long_reading]}) == {9: [False], 24: [True]}
    assert choose_profile_length({9: [short_reading], 24: [long_reading]}) == 24


def test_a_length_missing_the_low_end_another_reads_on_its_own_frequencies_is_not_clean() -> None:
    # As on a passive profile, whose lengths' segments last their own times, each length's images
    # have their own frequency step: the longer window reads mode 0 from 8 Hz every 0.5 Hz, the
    # shorter from 44 Hz only every 1.3 Hz; each clean on its own, the shorter not beside it.
    long_hz, short_hz = np.arange(8.0, 60.0, 0.5), np.arange(8.0, 60.0, 1.3)
    long_reading, short_reading = (
        RidgeReading(
            frequencies_hz=frequencies_hz,
            velocities_m_per_s=np.where(
                frequencies_hz >= low_hz, 180.0 + 2_400.0 / frequencies_hz, np.nan
            ),
            covered=1.0,
            jumps=0,
            rises=True,
            clean=True,
        )
        for frequencies_hz, low_hz in ((long_hz, 8.0), (short_hz, 44.0))
    )
    assert profile_verdicts({9: [short_reading], 24: [long_reading]}) == {9: [False], 24: [True]}


def _reading(velocity_m_per_s: np.ndarray, clean: bool) -> RidgeReading:
    return RidgeReading(
        frequencies_hz=FREQUENCIES_HZ,
        velocities_m_per_s=velocity_m_per_s,
        covered=1.0,
        jumps=0,
        rises=True,
        clean=clean,
    )


def test_the_length_clean_at_most_xmids_is_chosen() -> None:
    readings = {
        5: [
            _reading(MODE_0_M_PER_S, True),
            _reading(MODE_0_M_PER_S, True),
            _reading(MODE_0_M_PER_S, False),
        ],
        9: [
            _reading(MODE_0_M_PER_S, True),
            _reading(MODE_0_M_PER_S, True),
            _reading(MODE_0_M_PER_S, True),
        ],
        13: [
            _reading(MODE_0_M_PER_S, False),
            _reading(MODE_0_M_PER_S, True),
            _reading(MODE_0_M_PER_S, True),
        ],
    }
    assert choose_profile_length(readings) == 9


def test_a_tie_goes_to_the_most_consistent_length() -> None:
    readings = {
        5: [_reading(MODE_0_M_PER_S, True), _reading(MODE_0_M_PER_S * 1.3, True)],
        9: [_reading(MODE_0_M_PER_S, True), _reading(MODE_0_M_PER_S * 1.02, True)],
        13: [_reading(MODE_0_M_PER_S, True), _reading(MODE_0_M_PER_S * 1.02, True)],
    }
    assert choose_profile_length(readings) == 9  # as consistent as 13, and shorter


# The shot range per xmid.


def test_the_nearest_shot_is_half_the_longest_wavelength_read() -> None:
    reading = RidgeReading(
        frequencies_hz=np.array([10.0, 20.0, 40.0]),
        velocities_m_per_s=np.array([400.0, 300.0, 250.0]),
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
                frequencies_hz=FREQUENCIES_HZ,
                velocities_m_per_s=np.full(FREQUENCIES_HZ.size, np.nan),
                covered=0.0,
                jumps=0,
                rises=False,
                clean=False,
            )
        )
        is None
    )
    assert nearest_shot(read_ridge(None)) is None


def test_the_farthest_shot_is_where_the_signal_falls_under_the_threshold() -> None:
    # Two records' traces, their SNR falling from 20 dB at the shot by 0.4 dB a metre: under
    # 2 dB past 45 m.
    offsets_m = np.arange(1.0, 100.0, 1.0)
    measured = [
        (offsets_m, 20.0 - 0.4 * offsets_m),
        (offsets_m + 0.5, 20.0 - 0.4 * (offsets_m + 0.5)),
    ]
    reach_m = farthest_shot(measured, 2.0, 5.0)
    assert reach_m == snr_reach(measured, 2.0, 5.0)
    assert reach_m is not None and 40.0 <= reach_m <= 50.0

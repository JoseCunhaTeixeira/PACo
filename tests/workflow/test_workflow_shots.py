"""Each shot's trigger and mute (paco.workflow.shots): its file's trigger unless its first breaks
put the shot farther from it than sigpipe's limit, a shot they do not measure following its line;
the least mute keeping most of its energy over noise in its usable band, tapered over a period of
the band's low edge."""

import numpy as np
import pytest
from sigpipe.objects.acquisition.acquisition import LinearAcquisition
from sigpipe.objects.coordinate import Coordinate
from sigpipe.objects.measures.limits import SignalLimits
from sigpipe.objects.measures.report import SignalReport
from sigpipe.objects.records.stream import Stream

from paco.workflow.shots import mute, trigger

SAMPLING_FREQUENCY_HZ = 500.0
VELOCITY_M_PER_S = 200.0  # the wave's


@pytest.mark.parametrize(
    ("file_s", "error_s", "line_error_s", "expected_s", "why"),
    [
        # Its file's trigger, unless its breaks put the shot beyond the limit from it.
        (0.02, 0.003, 0.003, 0.02, "its file's: its first breaks put the shot +3 ms off, within"),
        (0.02, 0.015, 0.015, 0.035, "moved from its file's: its first breaks put the shot +15"),
        (0.02, -0.025, -0.025, 0.0, "moved from its file's"),  # never before the record's start
        # Not measured: as its line's shots, their median.
        (0.02, None, 0.015, 0.035, "moved from its file's: the line's first breaks (median) put"),
        (0.02, None, 0.005, 0.02, "its file's: the line's first breaks (median) put the shot +5"),
        (0.02, None, None, 0.02, "its file's: no first breaks measured on the line"),
        # Its file giving none: where its breaks put the shot, or its line's.
        (None, 0.003, 0.003, 0.003, "where its first breaks put the shot, its file giving none"),
        (None, -0.015, -0.015, 0.0, "where its first breaks put the shot"),
        (None, None, 0.015, 0.015, "where the line's first breaks put its shots (median): none"),
        (None, None, None, 0.0, "0 s: none in its file, no first breaks measured on the line"),
    ],
)
def test_a_trigger_is_its_files_unless_its_breaks_put_the_shot_beyond_the_limit(
    file_s: float | None,
    error_s: float | None,
    line_error_s: float | None,
    expected_s: float,
    why: str,
) -> None:
    trigger_s, said = trigger(file_s, error_s, line_error_s, SignalLimits())

    assert trigger_s == pytest.approx(expected_s)
    assert said.startswith(why)


def _shot(noise: float) -> Stream:
    """24 receivers 1 m apart from 1 m off the shot, 2 s long: a 20 Hz causal wavelet moving out
    at VELOCITY_M_PER_S, white noise of RMS `noise` after it."""
    rng = np.random.default_rng(0)
    times_s = np.arange(int(2 * SAMPLING_FREQUENCY_HZ)) / SAMPLING_FREQUENCY_HZ
    receivers = tuple(Coordinate(x_m=1.0 + i, y_m=0.0, z_m=0.0) for i in range(24))
    acquisition = LinearAcquisition(
        source=Coordinate(x_m=0.0, y_m=0.0, z_m=0.0), receivers=receivers
    )
    amplitudes = noise * rng.standard_normal((24, times_s.size))
    for i, offset_m in enumerate(acquisition.offsets_m):
        tau = times_s - offset_m / VELOCITY_M_PER_S
        wavelet = np.where(tau >= 0, tau * np.exp(-40 * tau) * np.cos(40 * np.pi * tau), 0.0)
        amplitudes[i] += 40 * wavelet / np.sqrt(offset_m)
    return Stream(
        amplitudes=amplitudes.astype(np.float32),
        times_s=times_s,
        sampling_frequency_hz=SAMPLING_FREQUENCY_HZ,
        acquisition=acquisition,
    )


def test_a_shot_is_muted_after_its_wave_tapered_over_a_period_of_its_bands_low_edge() -> None:
    # Its usable band from 5 Hz: the taper 100 samples. From 0 Hz, five octaves under its 64 Hz
    # high edge at most: from 2 Hz, the taper 250 samples.
    stream = _shot(noise=3e-4)

    muting, choices = mute(stream, SignalReport(measures=(), usable_band_hz=(5.0, 60.0)))
    lowest, _ = mute(stream, SignalReport(measures=(), usable_band_hz=(0.0, 64.0)))

    assert muting is not None and muting.min_velocity_m_per_s is not None
    assert muting.pulse_duration_s is not None
    offsets_m = np.arange(1.0, 25.0)
    back_s = offsets_m / muting.min_velocity_m_per_s + muting.pulse_duration_s
    assert np.all(back_s >= offsets_m / VELOCITY_M_PER_S + 0.1)  # the wave kept
    assert np.all(back_s <= 1.0)  # the noise after it cut
    assert muting.taper_sample_count == 100
    assert lowest is not None and lowest.taper_sample_count == 250
    settings = [choice.setting for choice in choices]
    assert settings[-3:] == [
        "muting.min_velocity_m_per_s",
        "muting.pulse_duration_s",
        "muting.taper_sample_count",
    ]


def test_a_shot_without_a_usable_band_or_energy_over_its_noise_is_not_muted() -> None:
    no_band, why_no_band = mute(_shot(noise=3e-4), SignalReport(measures=()))
    band = SignalReport(measures=(), usable_band_hz=(5.0, 60.0))
    silent, why_silent = mute(_shot(noise=0.0).replace(amplitudes=np.zeros((24, 1_000))), band)

    assert no_band is None and [(c.setting, c.value) for c in why_no_band] == [("muting", "none")]
    assert why_no_band[0].why == "the record has no usable band"
    assert silent is None
    assert why_silent[0].why == "keeping 99.9% of its energy above noise leaves nothing to mute"

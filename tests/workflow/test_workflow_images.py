"""A window's dispersion image at given settings, from records in memory (paco.workflow.images),
and a window's own shot range (paco.workflow.windows.with_shot_range)."""

from pathlib import Path

import numpy as np
import pytest
from sigpipe.algorithms.acquisition.windowing import build_windows
from sigpipe.algorithms.dispersion.imaging.phase_shift import phase_shift
from sigpipe.algorithms.forward.families import Family
from sigpipe.applications.line.processing import window_records
from sigpipe.io.profile_folder import read_profile
from sigpipe.objects.acquisition.acquisition import LinearAcquisition
from sigpipe.objects.acquisition.window import Window, Windowing
from sigpipe.objects.coordinate import Coordinate
from sigpipe.objects.forward.modeling import PassiveField, ShotContent
from sigpipe.objects.forward.wavelet import BandWavelet
from sigpipe.pipelines.pipeline import Pipeline
from sigpipe.pipelines.steps.records import (
    ApodizeHanning,
    CorrelateActiveShot,
    StackLinear,
    StackPhaseWeighted,
)
from synthlines.config import DrawnGround, LineFile, Noise, Receivers, Record, Shots, Source
from synthlines.dataio.run import write_run
from synthlines.lines import Line, make_line

from paco.workflow.images import from_dispersion_image, window_image
from paco.workflow.windows import with_shot_range

# A quiet line shot at every receiver, mode 0 alone.
SHOTS = LineFile(
    ground=DrawnGround(family=Family.GRADIENT),
    receivers=Receivers(count=24, spacing=2.0),
    shots=Shots(every=1),
    record=Record(duration=1.0, sampling_frequency=500.0),
    source=Source(
        wavelet=BandWavelet(min_frequency_hz=4.0, max_frequency_hz=80.0), content=ShotContent()
    ),
    noise=Noise(snr_db=200.0),
    seed=3,
    mode="active",
)
SAMPLING_FREQUENCY_HZ = SHOTS.record.sampling_frequency
# A field along the line's axis (40 degrees about it), as most of the library's: an isotropic one
# images poorly without the segments' selection of PAC's passive pipeline (step 4).
PASSIVE = SHOTS.replace(
    mode="passive",
    shots=Shots(),
    record=Record(duration=60.0, sampling_frequency=SAMPLING_FREQUENCY_HZ),
    field=PassiveField(azimuth_spread_degrees=40.0),
)


def line_and_windows(
    file: LineFile, folder: Path, window_receiver_count: int
) -> tuple[Line, list[Window]]:
    line = make_line(file)
    write_run(line, folder / "input" / "line")
    profile = read_profile(folder / "input" / "line")
    return line, build_windows(profile, Windowing(receiver_count=window_receiver_count))


def traces(line: Line) -> dict[str, np.ndarray]:
    """Each record's traces, as window_image reads them."""
    return {name: stream.amplitudes for name, stream in line.records.items()}


def test_a_window_keeps_the_shots_in_its_own_range(tmp_path: Path) -> None:
    line = make_line(SHOTS)
    write_run(line, tmp_path / "input" / "line")
    profile = read_profile(tmp_path / "input" / "line")
    window = build_windows(profile, Windowing(receiver_count=5))[8]

    ranged = with_shot_range(window, profile, 4.0, 12.0)

    assert (ranged.min_distance_m, ranged.max_distance_m) == (4.0, 12.0)
    assert ranged.records and all(
        4.0 < abs(a.source.x_m - window.xmid_m) < 12.0 for a in ranged.acquisitions
    )
    bounded = build_windows(
        profile, Windowing(receiver_count=5, min_distance_m=4.0, max_distance_m=12.0)
    )[8]
    assert ranged.records == bounded.records
    assert ranged.receiver_indices == window.receiver_indices


def _plane_wave(
    offsets_m: np.ndarray, velocity_m_per_s: float, sampling_frequency_hz: float, sample_count: int
) -> np.ndarray:
    """A Ricker wavelet of 30 Hz arriving at `offsets_m` at `velocity_m_per_s` after 0.1 s."""
    times_s = np.arange(sample_count) / sampling_frequency_hz
    arg = (np.pi * 30.0 * (times_s[None, :] - 0.1 - offsets_m[:, None] / velocity_m_per_s)) ** 2
    return (1 - 2 * arg) * np.exp(-arg)


@pytest.mark.parametrize("stacking", ["linear", "root"])
def test_the_image_of_one_mode_peaks_on_its_velocity(stacking: str) -> None:
    x_m = 10.0 + 2.0 * np.arange(12)
    receivers = tuple(Coordinate(x_m=float(v), y_m=0.0, z_m=0.0) for v in x_m)
    source_x_m = (0.0, 42.0)
    window = Window(
        xmid_m=float(x_m.mean()),
        records=("a.mseed", "b.mseed"),
        receiver_indices=tuple(range(12)),
        acquisitions=tuple(
            LinearAcquisition(source=Coordinate(x_m=s, y_m=0.0, z_m=0.0), receivers=receivers)
            for s in source_x_m
        ),
    )
    records = {
        name: _plane_wave(np.abs(x_m - s), 200.0, 1_000.0, 1_000)
        for name, s in zip(("a.mseed", "b.mseed"), source_x_m, strict=True)
    }

    image = window_image(records, x_m, window, 1_000.0, (15.0, 50.0), (100.0, 400.0, 301), stacking)  # pyright: ignore[reportArgumentType]

    assert image is not None and image.trace_count == 12
    assert (image.spacing_m, image.span_m) == (2.0, 22.0)  # the wavelengths it resolves
    peaks_m_per_s = image.velocities_m_per_s[np.argmax(image.energies, axis=1)]
    assert np.all(np.abs(peaks_m_per_s - 200.0) <= 1.0), peaks_m_per_s
    assert image.noise_floor == pytest.approx(2 / np.sqrt(12))


def test_a_window_with_no_shot_has_no_image() -> None:
    x_m = 10.0 + 2.0 * np.arange(5)
    receivers = tuple(Coordinate(x_m=float(v), y_m=0.0, z_m=0.0) for v in x_m)
    window = Window(xmid_m=14.0, records=(), receiver_indices=tuple(range(5)), acquisitions=())
    assert window_image({}, x_m, window, 1_000.0, (15.0, 50.0), (100.0, 400.0, 31)) is None
    assert receivers  # the window's receivers stand, only its shots are gone


@pytest.mark.parametrize("stacking", ["phase_weighted", "linear"])
def test_a_passive_window_is_imaged_from_its_virtual_shot(tmp_path: Path, stacking: str) -> None:
    line, windows = line_and_windows(PASSIVE, tmp_path, 12)
    window = windows[6]
    x_m = line.receiver_positions[np.array(window.receiver_indices)]
    true_m_per_s = line.truth.mode_0_under(float(x_m[0]), float(x_m[-1]), np.array([20.0]))[0]

    image = window_image(
        traces(line), line.receiver_positions, window, SAMPLING_FREQUENCY_HZ, (8.0, 40.0),
        (80.0, 800.0, 361), stacking, passive=True,  # pyright: ignore[reportArgumentType]
    )  # fmt: skip

    assert image is not None and np.isfinite(image.energies).all()
    at_20 = int(np.argmin(np.abs(image.frequencies_hz - 20.0)))
    assert abs(image.velocities_m_per_s[np.argmax(image.energies[at_20])] / true_m_per_s - 1) < 0.15


# The same shots, processed as PAC processes a passive-active line: their correlations.
PASSIVE_ACTIVE = SHOTS.replace(mode="passive-active")


@pytest.mark.parametrize("stacking", ["phase_weighted", "linear"])
def test_a_passive_active_window_is_imaged_from_its_shots_correlations(
    tmp_path: Path, stacking: str
) -> None:
    line, windows = line_and_windows(PASSIVE_ACTIVE, tmp_path, 12)
    window = windows[6]

    image = window_image(
        traces(line), line.receiver_positions, window, SAMPLING_FREQUENCY_HZ, (8.0, 40.0),
        (80.0, 800.0, 361), stacking, passive_active=True,  # pyright: ignore[reportArgumentType]
    )  # fmt: skip

    # PAC's pipeline: each shot's gather correlated with the receiver nearest its shot, the
    # correlations stacked (PAC's step, or linearly), then the phase shift from the first.
    stack = StackPhaseWeighted(coherence_power=2) if stacking == "phase_weighted" else StackLinear()
    correlating = Pipeline(steps=(ApodizeHanning(taper_fraction=0.1), CorrelateActiveShot(), stack))
    # The line's records are the streams of its shots, their sources and receivers known.
    (stacked,) = correlating.run(window_records(window, line.records))
    x_m = line.receiver_positions[np.array(window.receiver_indices)]
    _, _, expected = phase_shift(
        stacked.amplitudes[1:],
        SAMPLING_FREQUENCY_HZ,
        np.abs(x_m - x_m[0])[1:],
        min_frequency_hz=8.0,
        max_frequency_hz=40.0,
        min_velocity_m_per_s=80.0,
        max_velocity_m_per_s=800.0,
        velocity_count=361,
    )
    assert image is not None and image.trace_count == x_m.size - 1
    np.testing.assert_allclose(image.energies, expected, rtol=1e-6, atol=1e-9)


def test_a_saved_image_reads_as_the_window_image_it_is() -> None:
    from sigpipe.objects.acquisition.acquisition import UNKNOWN_ACQUISITION
    from sigpipe.objects.dispersion.dispersion import DispersionImage

    frequencies_hz = np.linspace(5.0, 50.0, 10)
    velocities_m_per_s = np.linspace(100.0, 500.0, 41)
    values = (
        np.random.default_rng(0)
        .random((frequencies_hz.size, velocities_m_per_s.size))
        .astype(np.float32)
    )
    saved = DispersionImage(
        energies=values,
        frequencies_hz=frequencies_hz,
        velocities_m_per_s=velocities_m_per_s,
        wave_type="rayleigh",
        velocity_type="phase",
        acquisition=UNKNOWN_ACQUISITION,
    )

    image = from_dispersion_image(saved, 12, 1.5, 16.5)

    np.testing.assert_array_equal(image.energies, values)
    assert image.energies.shape == (frequencies_hz.size, velocities_m_per_s.size)
    assert image.trace_count == 12
    assert (image.spacing_m, image.span_m) == (1.5, 16.5)

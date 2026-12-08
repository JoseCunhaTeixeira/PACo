"""A window's dispersion image at given settings, from records in memory (paco.workflow.images),
and a window's own shot range (paco.workflow.windows.with_shot_range)."""

from pathlib import Path

import numpy as np
import pytest
from sigpipe.algorithms.forward.families import Family
from sigpipe.algorithms.imaging.phase_shift import phase_shift
from sigpipe.algorithms.windowing.building import build_windows
from sigpipe.base.workspace import Folders
from sigpipe.dataio.profile import load_profile
from sigpipe.objects.acquisition import LinearAcquisition
from sigpipe.objects.coordinate import Coordinate
from sigpipe.objects.modeling import PassiveField, ShotContent
from sigpipe.objects.wavelet import BandWavelet
from sigpipe.objects.window import Window, Windowing
from sigpipe.pipelines.line.processing import window_records
from sigpipe.pipelines.pipeline import Pipeline
from sigpipe.pipelines.steps.processing import (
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
        wavelet=BandWavelet(min_frequency=4.0, max_frequency=80.0), content=ShotContent()
    ),
    noise=Noise(snr_db=200.0),
    seed=3,
    mode="active",
)
SAMPLING_FREQUENCY = SHOTS.record.sampling_frequency
# A field along the line's axis (40 degrees about it), as most of the library's: an isotropic one
# images poorly without the segments' selection of PAC's passive pipeline (step 4).
PASSIVE = SHOTS.replace(
    mode="passive",
    shots=Shots(),
    record=Record(duration=60.0, sampling_frequency=SAMPLING_FREQUENCY),
    field=PassiveField(azimuth_spread_degrees=40.0),
)


def line_and_windows(file: LineFile, folder: Path, length: int) -> tuple[Line, list[Window]]:
    line = make_line(file)
    write_run(line, folder / "input" / "line")
    folders = Folders(input_dir=folder / "input", output_dir=folder / "output", workers=1)
    profile = load_profile("line", folders)
    return line, build_windows(profile, Windowing(length=length))


def traces(line: Line) -> dict[str, np.ndarray]:
    """Each record's traces, as window_image reads them."""
    return {name: stream.amplitudes for name, stream in line.records.items()}


def test_a_window_keeps_the_shots_in_its_own_range(tmp_path: Path) -> None:
    line = make_line(SHOTS)
    write_run(line, tmp_path / "input" / "line")
    profile = load_profile(
        "line", Folders(input_dir=tmp_path / "input", output_dir=tmp_path / "output", workers=1)
    )
    window = build_windows(profile, Windowing(length=5))[8]

    ranged = with_shot_range(window, profile, 4.0, 12.0)

    assert (ranged.min_distance, ranged.max_distance) == (4.0, 12.0)
    assert ranged.records and all(
        4.0 < abs(a.source.x - window.xmid) < 12.0 for a in ranged.acquisitions
    )
    bounded = build_windows(profile, Windowing(length=5, min_distance=4.0, max_distance=12.0))[8]
    assert ranged.records == bounded.records
    assert ranged.receiver_indices == window.receiver_indices


def _plane_wave(
    offsets: np.ndarray, velocity: float, sampling_hz: float, samples: int
) -> np.ndarray:
    """A Ricker wavelet of 30 Hz arriving at `offsets` (m) at `velocity` (m/s) after 0.1 s."""
    t = np.arange(samples) / sampling_hz
    arg = (np.pi * 30.0 * (t[None, :] - 0.1 - offsets[:, None] / velocity)) ** 2
    return (1 - 2 * arg) * np.exp(-arg)


@pytest.mark.parametrize("stacking", ["linear", "root"])
def test_the_image_of_one_mode_peaks_on_its_velocity(stacking: str) -> None:
    x = 10.0 + 2.0 * np.arange(12)
    receivers = tuple(Coordinate(x=float(v), y=0.0, z=0.0) for v in x)
    sources = (0.0, 42.0)
    window = Window(
        xmid=float(x.mean()),
        records=("a.mseed", "b.mseed"),
        receiver_indices=tuple(range(12)),
        acquisitions=tuple(
            LinearAcquisition(source=Coordinate(x=s, y=0.0, z=0.0), receivers=receivers)
            for s in sources
        ),
    )
    records = {
        name: _plane_wave(np.abs(x - s), 200.0, 1_000.0, 1_000)
        for name, s in zip(("a.mseed", "b.mseed"), sources, strict=True)
    }

    image = window_image(records, x, window, 1_000.0, (15.0, 50.0), (100.0, 400.0, 301), stacking)  # pyright: ignore[reportArgumentType]

    assert image is not None and image.trace_count == 12
    assert (image.spacing_m, image.span_m) == (2.0, 22.0)  # the wavelengths it resolves
    peaks = image.velocities[np.argmax(image.energies, axis=1)]
    assert np.all(np.abs(peaks - 200.0) <= 1.0), peaks
    assert image.noise_floor == pytest.approx(2 / np.sqrt(12))


def test_a_window_with_no_shot_has_no_image() -> None:
    x = 10.0 + 2.0 * np.arange(5)
    receivers = tuple(Coordinate(x=float(v), y=0.0, z=0.0) for v in x)
    window = Window(xmid=14.0, records=(), receiver_indices=tuple(range(5)), acquisitions=())
    assert window_image({}, x, window, 1_000.0, (15.0, 50.0), (100.0, 400.0, 31)) is None
    assert receivers  # the window's receivers stand, only its shots are gone


@pytest.mark.parametrize("stacking", ["phase_weighted", "linear"])
def test_a_passive_window_is_imaged_from_its_virtual_shot(tmp_path: Path, stacking: str) -> None:
    line, windows = line_and_windows(PASSIVE, tmp_path, 12)
    window = windows[6]
    x = line.receiver_positions[np.array(window.receiver_indices)]
    true = line.truth.mode_0_under(float(x[0]), float(x[-1]), np.array([20.0]))[0]

    image = window_image(
        traces(line), line.receiver_positions, window, SAMPLING_FREQUENCY, (8.0, 40.0),
        (80.0, 800.0, 361), stacking, passive=True,  # pyright: ignore[reportArgumentType]
    )  # fmt: skip

    assert image is not None and np.isfinite(image.energies).all()
    at_20 = int(np.argmin(np.abs(image.frequencies - 20.0)))
    assert abs(image.velocities[np.argmax(image.energies[at_20])] / true - 1) < 0.15


# The same shots, processed as PAC processes a passive-active line: their correlations.
PASSIVE_ACTIVE = SHOTS.replace(mode="passive-active")


@pytest.mark.parametrize("stacking", ["phase_weighted", "linear"])
def test_a_passive_active_window_is_imaged_from_its_shots_correlations(
    tmp_path: Path, stacking: str
) -> None:
    line, windows = line_and_windows(PASSIVE_ACTIVE, tmp_path, 12)
    window = windows[6]

    image = window_image(
        traces(line), line.receiver_positions, window, SAMPLING_FREQUENCY, (8.0, 40.0),
        (80.0, 800.0, 361), stacking, passive_active=True,  # pyright: ignore[reportArgumentType]
    )  # fmt: skip

    # PAC's pipeline: each shot's gather correlated with the receiver nearest its shot, the
    # correlations stacked (PAC's step, or linearly), then the phase shift from the first.
    stack = StackPhaseWeighted(coherence_power=2) if stacking == "phase_weighted" else StackLinear()
    correlating = Pipeline(steps=(ApodizeHanning(taper_fraction=0.1), CorrelateActiveShot(), stack))
    # The line's records are the streams of its shots, their sources and receivers known.
    (stacked,) = correlating.run(window_records(window, line.records))
    x = line.receiver_positions[np.array(window.receiver_indices)]
    _, _, expected = phase_shift(
        stacked.amplitudes[1:],
        SAMPLING_FREQUENCY,
        np.abs(x - x[0])[1:],
        min_frequency=8.0,
        max_frequency=40.0,
        min_velocity=80.0,
        max_velocity=800.0,
        velocity_count=361,
    )
    assert image is not None and image.trace_count == x.size - 1
    np.testing.assert_allclose(image.energies, expected, rtol=1e-6, atol=1e-9)


def test_a_saved_image_reads_as_the_window_image_it_is() -> None:
    from sigpipe.objects.acquisition import UNKNOWN_ACQUISITION
    from sigpipe.objects.dispersion import DispersionImage

    frequencies, velocities = np.linspace(5.0, 50.0, 10), np.linspace(100.0, 500.0, 41)
    values = np.random.default_rng(0).random((frequencies.size, velocities.size)).astype(np.float32)
    saved = DispersionImage(
        energies=values,
        frequencies=frequencies,
        velocities=velocities,
        wave_type="rayleigh",
        velocity_type="phase",
        acquisition=UNKNOWN_ACQUISITION,
    )

    image = from_dispersion_image(saved, 12, 1.5, 16.5)

    np.testing.assert_array_equal(image.energies, values)
    assert image.energies.shape == (frequencies.size, velocities.size) and image.trace_count == 12
    assert (image.spacing_m, image.span_m) == (1.5, 16.5)

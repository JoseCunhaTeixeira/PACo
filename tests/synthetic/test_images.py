"""A window's dispersion image at given settings, from records in memory (paco.synthetic.images),
and a window's own shot range (paco.synthetic.windows.with_shot_range)."""

from pathlib import Path

import numpy as np
import pytest
from sigpipe.algorithms.acquisition.windowing import build_windows
from sigpipe.algorithms.dispersion.imaging.phase_shift import phase_shift
from sigpipe.applications.profile.processing import ProcessingMode, read_record, window_records
from sigpipe.io.profile_folder import read_profile
from sigpipe.objects.acquisition.acquisition import LinearAcquisition
from sigpipe.objects.acquisition.profile import Profile
from sigpipe.objects.acquisition.window import Window, Windowing
from sigpipe.objects.coordinate import Coordinate
from sigpipe.objects.records.stream import Stream
from sigpipe.pipelines.pipeline import Pipeline
from sigpipe.pipelines.steps.records import (
    ApodizeHanning,
    CorrelateActiveShot,
    StackLinear,
    StackPhaseWeighted,
)
from stored_profiles import ACTIVE

from paco.presets import preset
from paco.synthetic.images import from_dispersion_image, window_image
from paco.synthetic.windows import at_xmid, with_shot_range


def _real_profile(folder: Path) -> tuple[Profile, dict[str, Stream]]:
    """The profile `folder` holds and its records' streams, by file name."""
    profile = read_profile(folder)
    return profile, {
        record.name: read_record(folder, profile, record) for record in profile.records
    }


def test_a_window_keeps_the_shots_in_its_own_range() -> None:
    profile = read_profile(ACTIVE)
    window = build_windows(profile, Windowing(receiver_count=5))[8]

    ranged = with_shot_range(window, profile, 4.0, 12.0)

    assert (ranged.min_distance_m, ranged.max_distance_m) == (4.0, 12.0)
    assert ranged.records and all(
        4.0 < abs(a.source.x_m - window.xmid_m) < 12.0 for a in ranged.acquisitions
    )
    # Windows of the profile's few shots are dropped where none lies in the range: this one is kept.
    built = build_windows(
        profile, Windowing(receiver_count=5, min_distance_m=4.0, max_distance_m=12.0)
    )
    bounded = at_xmid({w.xmid_m: w for w in built}, window.xmid_m)
    assert bounded is not None and ranged.records == bounded.records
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
def test_a_passive_active_window_is_imaged_from_its_shots_correlations(
    test_records_dir: Path, stacking: str
) -> None:
    profile, streams = _real_profile(test_records_dir / "test_active_profile")
    window = build_windows(profile, Windowing(receiver_count=12))[6]
    traces = {name: stream.amplitudes for name, stream in streams.items()}
    x_m = np.array([receiver.x_m for receiver in profile.receivers])
    sampling_frequency_hz = next(iter(streams.values())).sampling_frequency_hz

    image = window_image(
        traces, x_m, window, sampling_frequency_hz, (8.0, 40.0), (80.0, 800.0, 361), stacking,  # pyright: ignore[reportArgumentType]
        passive_active=True,
    )  # fmt: skip

    # PAC's pipeline: each shot's gather tapered as the preset tapers it and correlated with the
    # receiver nearest its shot, the correlations stacked (PAC's step, or linearly), then the
    # phase shift from the first.
    stack = StackPhaseWeighted(coherence_power=2) if stacking == "phase_weighted" else StackLinear()
    taper = preset(ProcessingMode.PASSIVE_ACTIVE).windows.first(ApodizeHanning)
    assert taper is not None
    correlating = Pipeline(steps=(taper, CorrelateActiveShot(), stack))
    (stacked,) = correlating.run(window_records(window, streams))
    window_x_m = x_m[np.array(window.receiver_indices)]
    _, _, expected = phase_shift(
        stacked.amplitudes[1:],
        sampling_frequency_hz,
        np.abs(window_x_m - window_x_m[0])[1:],
        min_frequency_hz=8.0,
        max_frequency_hz=40.0,
        min_velocity_m_per_s=80.0,
        max_velocity_m_per_s=800.0,
        velocity_count=361,
    )
    assert image is not None and image.trace_count == window_x_m.size - 1
    np.testing.assert_allclose(image.energies, expected, rtol=1e-6, atol=1e-9)


@pytest.mark.parametrize("stacking", ["phase_weighted", "linear"])
def test_a_passive_window_is_imaged_from_its_virtual_shot(
    test_records_dir: Path, stacking: str
) -> None:
    profile, streams = _real_profile(test_records_dir / "test_passive_profile")
    window = build_windows(profile, Windowing(receiver_count=12))[6]
    traces = {name: stream.amplitudes for name, stream in streams.items()}
    x_m = np.array([receiver.x_m for receiver in profile.receivers])
    sampling_frequency_hz = next(iter(streams.values())).sampling_frequency_hz

    image = window_image(
        traces, x_m, window, sampling_frequency_hz, (8.0, 40.0), (80.0, 800.0, 361), stacking,  # pyright: ignore[reportArgumentType]
        passive=True,
    )  # fmt: skip

    # Ambient noise knows no true curve: the image is the window's (its receivers but the first,
    # the virtual shot's), finite, one shape.
    assert image is not None and image.trace_count == len(window.receiver_indices) - 1
    assert image.energies.shape == (image.frequencies_hz.size, 361)
    assert np.isfinite(image.energies).all()


def test_a_saved_image_reads_as_the_window_image_it_is() -> None:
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
        acquisition=None,  # neither its receivers nor its place known
        position=None,
    )

    image = from_dispersion_image(saved, 12, 1.5, 16.5)

    np.testing.assert_array_equal(image.energies, values)
    assert image.energies.shape == (frequencies_hz.size, velocities_m_per_s.size)
    assert image.trace_count == 12
    assert (image.spacing_m, image.span_m) == (1.5, 16.5)
    # Its window's geometry not given: not known, None (0 would be receivers 0 m apart).
    unplaced = from_dispersion_image(saved, 12)
    assert (unplaced.spacing_m, unplaced.span_m) == (None, None)

"""A window's dispersion image at given settings, from records in memory (paco.qc.images),
and a window's own shot range (paco.qc.windows.with_shot_range)."""

import dataclasses
from functools import cache
from pathlib import Path

import numpy as np
import pytest
from sigpipe.algorithms.dispersion.phase_shift import phase_shift
from sigpipe.algorithms.presets import make_preset
from sigpipe.algorithms.windowing.building import build_windows
from sigpipe.base.acquisition import LinearAcquisition
from sigpipe.base.coordinate import Coordinate
from sigpipe.base.stream import Stream
from sigpipe.base.window import MASWParameters, MASWWindow
from sigpipe.base.workspace import Folders
from sigpipe.dataio.profile import load_profile
from sigpipe.transformers.composites import window_correlations

from paco.qc.images import from_dispersion_image, window_image
from paco.qc.windows import with_shot_range
from paco.synthetic.grounds import Family, Lateral
from paco.synthetic.lines import LineSpec, SyntheticLine, make_line, write_profile
from paco.synthetic.passive import NoiseField
from paco.synthetic.shots import ShotContent, Wavelet

M0_ONLY = ShotContent(((0, 1.0, 1.0, 120.0),), 0.0, 0.0, 0.0, 0.0, 30.0)
# A quiet line shot at every receiver, M0 alone.
SHOTS = LineSpec(
    mode="active",
    family=Family.GRADIENT,
    lateral=Lateral.NONE,
    water_table_m=None,
    receivers=24,
    spacing_m=2.0,
    sampling_hz=500.0,
    duration_s=1.0,
    shots_every=1,
    content=M0_ONLY,
    wavelet=Wavelet(4.0, 80.0),
    noise_snr_db=200.0,
    bursts=0,
    spikes=0,
    moving_source=0.0,
    bad_traces=(),
    trigger_error_s=(0.0, 0.0),
    field=None,
    seed=3,
)
# A field along the line's axis (40 degrees about it), as most of the library's: an isotropic one
# images poorly without the segments' selection of PAC's passive pipeline (step 4).
PASSIVE = dataclasses.replace(
    SHOTS,
    mode="passive",
    shots_every=None,
    duration_s=60.0,
    field=NoiseField(
        sources=30, distance_m=(80.0, 150.0), azimuth_spread_deg=40.0, azimuth_deg=0.0,
        band=(5.0, 50.0),
    ),
)  # fmt: skip


@cache
def line_and_windows(
    spec: LineSpec, folder: Path, length: int
) -> tuple[SyntheticLine, list[MASWWindow]]:
    line = make_line(spec)
    write_profile(line, folder / "input" / "line")
    folders = Folders(input_dir=folder / "input", output_dir=folder / "output", workers=1)
    profile = load_profile("line", folders)
    return line, build_windows(profile, MASWParameters(length=length))


def test_a_window_keeps_the_shots_in_its_own_range(tmp_path: Path) -> None:
    line = make_line(SHOTS)
    write_profile(line, tmp_path / "input" / "line")
    profile = load_profile(
        "line", Folders(input_dir=tmp_path / "input", output_dir=tmp_path / "output", workers=1)
    )
    window = build_windows(profile, MASWParameters(length=5))[8]

    ranged = with_shot_range(window, profile, 4.0, 12.0)

    assert (ranged.distance_min, ranged.distance_max) == (4.0, 12.0)
    assert ranged.selected_files and all(
        4.0 < abs(a.source.x - window.xmid) < 12.0 for a in ranged.acquisitions
    )
    bounded = build_windows(profile, MASWParameters(length=5, distance_min=4.0, distance_max=12.0))[
        8
    ]
    assert ranged.selected_files == bounded.selected_files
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
    window = MASWWindow(
        xmid=float(x.mean()),
        selected_files=[Path("a.mseed"), Path("b.mseed")],
        receiver_indices=list(range(12)),
        acquisitions=[
            LinearAcquisition(source=Coordinate(x=s, y=0.0, z=0.0), receivers=receivers)
            for s in sources
        ],
    )
    records = {
        name: _plane_wave(np.abs(x - s), 200.0, 1_000.0, 1_000)
        for name, s in zip(("a.mseed", "b.mseed"), sources, strict=True)
    }

    image = window_image(records, x, window, 1_000.0, (15.0, 50.0), (100.0, 400.0, 301), stacking)  # pyright: ignore[reportArgumentType]

    assert image is not None and image.traces == 12
    assert (image.spacing_m, image.span_m) == (2.0, 22.0)  # the wavelengths it resolves
    peaks = image.vs[np.argmax(image.values, axis=1)]
    assert np.all(np.abs(peaks - 200.0) <= 1.0), peaks
    assert image.noise_floor == pytest.approx(2 / np.sqrt(12))


def test_a_window_with_no_shot_has_no_image() -> None:
    x = 10.0 + 2.0 * np.arange(5)
    receivers = tuple(Coordinate(x=float(v), y=0.0, z=0.0) for v in x)
    window = MASWWindow(
        xmid=14.0, selected_files=[], receiver_indices=list(range(5)), acquisitions=[]
    )
    assert window_image({}, x, window, 1_000.0, (15.0, 50.0), (100.0, 400.0, 31)) is None
    assert receivers  # the window's receivers stand, only its shots are gone


@pytest.mark.parametrize("stacking", ["phase_weighted", "linear"])
def test_a_passive_window_is_imaged_from_its_virtual_shot(tmp_path: Path, stacking: str) -> None:
    line, windows = line_and_windows(PASSIVE, tmp_path, 12)
    window = windows[6]
    x = line.receiver_x[np.array(window.receiver_indices)]
    true = line.truth.m0_under(float(x[0]), float(x[-1]), np.array([20.0]))[0]

    image = window_image(
        line.records, line.receiver_x, window, PASSIVE.sampling_hz, (8.0, 40.0), (80.0, 800.0, 361),
        stacking, passive=True,  # pyright: ignore[reportArgumentType]
    )  # fmt: skip

    assert image is not None and np.isfinite(image.values).all()
    at_20 = int(np.argmin(np.abs(image.fs - 20.0)))
    assert abs(image.vs[np.argmax(image.values[at_20])] / true - 1) < 0.15


# The same shots, processed as PAC processes a passive-active line: their correlations.
PASSIVE_ACTIVE = dataclasses.replace(SHOTS, mode="passive-active")


@pytest.mark.parametrize("stacking", ["phase_weighted", "linear"])
def test_a_passive_active_window_is_imaged_from_its_shots_correlations(
    tmp_path: Path, stacking: str
) -> None:
    line, windows = line_and_windows(PASSIVE_ACTIVE, tmp_path, 12)
    window = windows[6]

    image = window_image(
        line.records, line.receiver_x, window, SHOTS.sampling_hz, (8.0, 40.0), (80.0, 800.0, 361),
        stacking, passive_active=True,  # pyright: ignore[reportArgumentType]
    )  # fmt: skip

    # PAC's pipeline: each shot's gather correlated with the receiver nearest its shot, the
    # correlations stacked (PAC's stage, or linearly), then the phase shift from the first.
    stage = (
        {"method": "phase_weighted", "nu": 2}
        if stacking == "phase_weighted"
        else {"method": "linear"}
    )
    preset = make_preset("passive-active", {"stacking": stage})
    ts = np.arange(next(iter(line.records.values())).shape[1]) / SHOTS.sampling_hz
    receivers = tuple(Coordinate(x=float(v), y=0.0, z=0.0) for v in line.receiver_x)

    def shot(name: str) -> LinearAcquisition:
        source = Coordinate(x=float(line.sources[name]), y=0.0, z=0.0)
        return LinearAcquisition(source=source, receivers=receivers)

    streams = {
        name: Stream(xt=xt, ts=ts, sampling_freq=SHOTS.sampling_hz, acquisition=shot(name))
        for name, xt in line.records.items()
    }
    stacked = window_correlations(preset, window, streams)  # pyright: ignore[reportArgumentType]
    x = line.receiver_x[np.array(window.receiver_indices)]
    _, _, expected = phase_shift(
        stacked.xt[1:], SHOTS.sampling_hz, np.abs(x - x[0])[1:], fmin=8.0, fmax=40.0, vmin=80.0,
        vmax=800.0, nv=361,
    )  # fmt: skip
    assert image is not None and image.traces == x.size - 1
    np.testing.assert_allclose(image.values, expected, rtol=1e-6, atol=1e-9)


def test_a_saved_image_reads_as_the_window_image_it_is() -> None:
    from sigpipe.base.acquisition import UNKNOWN_ACQUISITION
    from sigpipe.base.dispersion_curve import VelocityType
    from sigpipe.base.dispersion_image import DispersionImage

    fs, vs = np.linspace(5.0, 50.0, 10), np.linspace(100.0, 500.0, 41)
    values = np.random.default_rng(0).random((fs.size, vs.size)).astype(np.float32)
    saved = DispersionImage(
        fv_map=values, fs=fs, vs=vs, type=VelocityType.PHASE, acquisition=UNKNOWN_ACQUISITION
    )

    image = from_dispersion_image(saved, 12, 1.5, 16.5)

    np.testing.assert_array_equal(image.values, values)
    assert image.values.shape == (fs.size, vs.size) and image.traces == 12
    assert (image.spacing_m, image.span_m) == (1.5, 16.5)

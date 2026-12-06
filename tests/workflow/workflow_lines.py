"""The workflow's test lines (conftest's `lines` makes them once): one small synthetic line of
each mode (synthlines), as sigpipe loads it; and what the tests share."""

from pathlib import Path

from synthlines.algorithms.passive import NoiseField
from synthlines.algorithms.wavelets import BandWavelet
from synthlines.config import LineFile, Receivers, Record, Shots, Source
from synthlines.grounds.kinds import Layers

LAYERS = Layers(
    thicknesses=(4.0, 1_000.0),
    shear_velocities=(180.0, 400.0),
    compressional_velocities=(360.0, 800.0),
    densities=(1_800.0, 2_000.0),
)
ACTIVE = LineFile(
    ground=LAYERS,
    receivers=Receivers(count=24, spacing_m=2.0),
    shots=Shots(every=6),
    record=Record(duration_s=1.5, sampling_hz=500.0),
    source=Source(wavelet=BandWavelet(fmin=5.0, fmax=50.0)),
    seed=1,
    mode="active",
)
FILES = {
    "active": ACTIVE,
    "passive-active": ACTIVE.replace(mode="passive-active"),
    "passive": ACTIVE.replace(
        mode="passive",
        record=Record(duration_s=20.0, sampling_hz=250.0),
        field=NoiseField(sources=20),
    ),
}
# The receivers' count of the test lines, the cores the tests' runs take.
RECEIVERS, WORKERS = 24, 2


def run_folder(tmp_path: Path) -> Path:
    """A run's folder in `tmp_path`, made."""
    folder = tmp_path / "run"
    folder.mkdir()
    return folder

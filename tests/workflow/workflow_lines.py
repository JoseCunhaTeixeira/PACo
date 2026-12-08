"""The workflow's test lines (conftest's `lines` makes them once): one small synthetic line of
each mode (synthlines), as sigpipe loads it; and what the tests share."""

from pathlib import Path

import numpy as np
from sigpipe.objects.coordinate import Coordinate
from sigpipe.objects.forward.modeling import PassiveField
from sigpipe.objects.forward.wavelet import BandWavelet
from sigpipe.objects.grounds.velocity_model import VelocityModel
from synthlines.config import ColumnGround, LineFile, Receivers, Record, Shots, Source

COLUMN = ColumnGround(
    column=VelocityModel(
        thicknesses=np.array([4.0, 1_000.0]),
        shear_velocities=np.array([180.0, 400.0]),
        compressional_velocities=np.array([360.0, 800.0]),
        densities=np.array([1_800.0, 2_000.0]),
        shear_velocity_stds=np.zeros(2),
        position=Coordinate(x=0.0, y=0.0, z=0.0),
    )
)
ACTIVE = LineFile(
    ground=COLUMN,
    receivers=Receivers(count=24, spacing=2.0),
    shots=Shots(every=6),
    record=Record(duration=1.5, sampling_frequency=500.0),
    source=Source(wavelet=BandWavelet(min_frequency=5.0, max_frequency=50.0)),
    seed=1,
    mode="active",
)
FILES = {
    "active": ACTIVE,
    "passive-active": ACTIVE.replace(mode="passive-active"),
    "passive": ACTIVE.replace(
        mode="passive",
        record=Record(duration=20.0, sampling_frequency=250.0),
        field=PassiveField(source_count=20),
    ),
}
# The receivers' count of the test lines, the cores the tests' runs take.
RECEIVERS, WORKERS = 24, 2


def run_folder(tmp_path: Path) -> Path:
    """A run's folder in `tmp_path`, made."""
    folder = tmp_path / "run"
    folder.mkdir()
    return folder

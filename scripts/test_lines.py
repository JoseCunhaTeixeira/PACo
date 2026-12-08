"""The workflow's stored test lines (tests/lines): one small active line and its clean twin, each
a profile folder sigpipe reads (read_profile) with its description and what it drew (line.yaml,
drawn.json): sigpipe's files alone, no truth (the tests make it from the description: `made_lines`,
tests/conftest.py). SPECFEM2D takes minutes to model a line, so the tests read them stored and
model nothing; this makes them again, only where the description or the physics changes:

    uv run --no-sync python scripts/test_lines.py [--workers W]

The line's ground is one column, run axisymmetric: one SPECFEM2D run for every shot. The clean
twin reads the same run. A folder that exists is left as it is (remove it to make its line
again)."""

import argparse
import os
import time
from pathlib import Path

import numpy as np
from sigpipe.applications.line.modelling import (
    ColumnGround,
    LineDescription,
    LineNoise,
    Receivers,
    Recording,
    Shots,
    ShotSource,
    model_line,
    write_line,
)
from sigpipe.objects.coordinate import Coordinate
from sigpipe.objects.forward.modeling import Specfem2D
from sigpipe.objects.forward.wavelet import BandWavelet
from sigpipe.objects.grounds.velocity_model import VelocityModel

from paco.synthetic.lines import clean_twin

LINES = Path(__file__).resolve().parents[1] / "tests" / "lines"
# A soft 4 m layer over a stiffer half-space: 24 receivers 2 m apart, a shot at each end and at
# every sixth receiver, 20 dB of white noise, the ground's Q 30.
ACTIVE = LineDescription(
    ground=ColumnGround(
        column=VelocityModel(
            thicknesses_m=np.array([4.0, 1_000.0]),
            shear_velocities_m_per_s=np.array([180.0, 400.0]),
            compressional_velocities_m_per_s=np.array([360.0, 800.0]),
            densities_kg_per_m3=np.array([1_800.0, 2_000.0]),
            shear_velocity_stds_m_per_s=np.zeros(2),
            position=Coordinate(x_m=0.0, y_m=0.0, z_m=0.0),
        )
    ),
    quality_factor=30.0,
    receivers=Receivers(count=24, spacing_m=2.0),
    shots=Shots(every=6),
    record=Recording(duration_s=1.5, sampling_frequency_hz=500.0, quantity="displacement"),
    source=ShotSource(wavelet=BandWavelet(min_frequency_hz=5.0, max_frequency_hz=50.0)),
    noise=LineNoise(snr_db=20.0),
    specfem2d=Specfem2D(geometry="axisymmetric", source_type="vertical"),
    seed=1,
)
# Each stored line by the name of its folder.
STORED = {"active": ACTIVE, "active_clean": clean_twin(ACTIVE)}


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--workers", type=int, default=os.process_cpu_count() or 1)
    args = parser.parse_args()
    for name, description in STORED.items():
        folder = LINES / name
        if folder.exists():
            print(f"{name}: {folder} exists, left as it is", flush=True)
            continue
        started_s = time.perf_counter()
        model = model_line(description, args.workers, lambda done, total: print(f"{done}/{total}"))
        write_line(model, folder)
        print(f"{name}: made in {time.perf_counter() - started_s:.0f} s", flush=True)


if __name__ == "__main__":
    main()

"""The workflow's stored test profiles (tests/profiles): one small active profile and its clean
twin, each a profile folder sigpipe reads (read_profile) with its description and what it drew
(profile.yaml, drawn.json): sigpipe's files alone, no truth (the tests make it from the description:
`modeled_profiles`, tests/conftest.py) and no meshes (no test reads them). SPECFEM2D takes minutes
to model a profile, so the tests read them stored and model nothing; this models them again, only
where the description or the physics changes:

    uv run --no-sync python scripts/test_profiles.py [--workers W]

The profile's ground is one column: one SPECFEM2D run (under C-PML) for every shot. The clean twin
reads the same run. A folder that exists is left as it is (remove it to model its profile
again)."""

import argparse
import os
import time
from pathlib import Path

import numpy as np
from sigpipe.applications.profile.modeling import (
    ColumnGround,
    ProfileDescription,
    ProfileNoise,
    Receivers,
    Recording,
    Shots,
    ShotSource,
    model_profile,
    write_modeled_profile,
)
from sigpipe.objects.coordinate import Coordinate
from sigpipe.objects.forward.modeling import Specfem2D
from sigpipe.objects.forward.wavelet import BandWavelet
from sigpipe.objects.grounds.velocity_model import VelocityModel

from paco.synthetic.profiles import clean_twin

PROFILES = Path(__file__).resolve().parents[1] / "tests" / "profiles"
# A soft 4 m layer over a stiffer half-space: 24 receivers 2 m apart, a shot at each end and at
# every sixth receiver, 20 dB of white noise, the ground's Q 30.
ACTIVE = ProfileDescription(
    ground=ColumnGround(
        column=VelocityModel(
            thicknesses_m=np.array([4.0, 1_000.0]),
            shear_velocities_m_per_s=np.array([180.0, 400.0]),
            compressional_velocities_m_per_s=np.array([360.0, 800.0]),
            densities_kg_per_m3=np.array([1_800.0, 2_000.0]),
            position=Coordinate(x_m=0.0, y_m=0.0, z_m=0.0),
        )
    ),
    quality_factor=30.0,
    receivers=Receivers(count=24, spacing_m=2.0),
    shots=Shots(every=6),
    record=Recording(duration_s=1.5, sampling_frequency_hz=500.0, quantity="displacement"),
    source=ShotSource(wavelet=BandWavelet(min_frequency_hz=5.0, max_frequency_hz=50.0)),
    noise=ProfileNoise(snr_db=20.0),
    specfem2d=Specfem2D(geometry="plane_strain", source_type="vertical"),
    seed=1,
)
# Each stored profile by the name of its folder.
STORED = {"active": ACTIVE, "active_clean": clean_twin(ACTIVE)}


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--workers", type=int, default=os.process_cpu_count() or 1)
    args = parser.parse_args()
    for name, description in STORED.items():
        folder = PROFILES / name
        if folder.exists():
            print(f"{name}: {folder} exists, left as it is", flush=True)
            continue
        started_s = time.perf_counter()
        model = model_profile(
            description, args.workers, lambda done, total: print(f"{done}/{total}")
        )
        write_modeled_profile(model.replace(meshes=()), folder)
        print(f"{name}: modeled in {time.perf_counter() - started_s:.0f} s", flush=True)


if __name__ == "__main__":
    main()

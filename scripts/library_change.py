"""How much the true mode 0 changes along the library's profiles, against a field profile's picked
mode 0: each profile's `mode_0_change` at 15 Hz under the sheets' windows
(sheet_window_receiver_count receivers, one apart), from the truth of its description (no record is
modeled), and, given a run folder (`--field RUN`), the same ratio of its picked mode 0 at 15 Hz
along its profile, read only.

    uv run --no-sync python scripts/library_change.py OUT [--field RUN] [--workers N]

writes OUT/library_change.json (each profile's change, by lateral change, the quartiles and the
fractions past 1.5 and 2 times, the field profile's ratio, null without one) and prints the summary.
"""

import argparse
import json
import math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from sigpipe.applications.profile.folder import held_windows
from sigpipe.applications.profile.modeling import receiver_positions_m
from sigpipe.applications.profile.picking import load_curves

from paco.synthetic.library import ProfileSpec, describe, library, sheet_window_receiver_count
from paco.synthetic.scoring import mode_0_change
from paco.synthetic.truth import profile_truth

FREQUENCY_HZ = 15.0


def profile_change(spec: ProfileSpec) -> float:
    """`mode_0_change` at FREQUENCY_HZ of the profile `spec` describes, from the truth of its
    description (its ground drawn, no record modeled)."""
    description = describe(spec)
    receiver_x_m = np.array(receiver_positions_m(description.receivers))
    return mode_0_change(
        profile_truth(description),
        receiver_x_m,
        sheet_window_receiver_count(spec.receiver_count),
        FREQUENCY_HZ,
    )


def field_change(run: Path) -> float:
    """The largest over the smallest of run folder `run`'s picked mode 0 at FREQUENCY_HZ, over its
    windows that picked it there; NaN when none did."""
    picked_m_per_s: list[float] = []
    for name in held_windows(run):
        for curve in load_curves(run / name):
            order = np.argsort(curve.frequencies_hz)
            frequencies_hz = np.asarray(curve.frequencies_hz[order], dtype=float)
            velocities_m_per_s = np.asarray(curve.velocities_m_per_s[order], dtype=float)
            if curve.mode == 0 and frequencies_hz[0] <= FREQUENCY_HZ <= frequencies_hz[-1]:
                picked_m_per_s.append(
                    float(np.interp(FREQUENCY_HZ, frequencies_hz, velocities_m_per_s))
                )
    return max(picked_m_per_s) / min(picked_m_per_s) if picked_m_per_s else math.nan


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("out", type=Path)
    parser.add_argument("--field", type=Path, help="a run folder of a field profile, read only")
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    if args.field is not None and not args.field.is_dir():
        parser.error(f"--field: no run folder at {args.field}")
    specs = library()
    with ProcessPoolExecutor(args.workers) as pool:
        changes = list(pool.map(profile_change, specs, chunksize=4))
    finite = np.array([c for c in changes if math.isfinite(c)])
    by_lateral_change: dict[str, list[float]] = {}
    for spec, change in zip(specs, changes, strict=True):
        by_lateral_change.setdefault(spec.change.value, []).append(change)
    summary = {
        "frequency_hz": FREQUENCY_HZ,
        "profiles": len(specs),
        "quartiles": np.quantile(finite, [0.0, 0.25, 0.5, 0.75, 1.0]).round(3).tolist(),
        "fraction_past_1_5": float(np.mean(finite > 1.5)),
        "fraction_past_2": float(np.mean(finite > 2.0)),
        "median_by_lateral_change": {
            k: float(np.nanmedian(v)) for k, v in sorted(by_lateral_change.items())
        },
        "field": None if args.field is None else field_change(args.field),
    }
    args.out.mkdir(parents=True, exist_ok=True)
    report = {"summary": summary, "profiles": [[i, c] for i, c in enumerate(changes)]}
    (args.out / "library_change.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()

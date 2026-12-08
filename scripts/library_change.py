"""How much the true mode 0 changes along the library's lines, against P2's picked mode 0: each
line's `mode_0_change` at 15 Hz under the sheets' windows (W receivers, one apart;
scripts/synthetic_sheet.py), from its ground as make_line draws it first (no record is made), and
the same ratio of P2's picked mode 0 at 15 Hz along its run, read only.

    uv run --no-sync python scripts/library_change.py OUT [--p2 RUN] [--workers N]

writes OUT/library_change.json (each line's change, by mode and lateral change, the quartiles and
the shares past 1.5 and 2 times) and prints the summary.
"""

import argparse
import importlib.util
import json
import math
from concurrent.futures import ProcessPoolExecutor
from functools import cache
from pathlib import Path
from types import ModuleType

import numpy as np
from sigpipe.objects.dispersion.dispersion import DispersionCurves
from synthlines.config import LineFile
from synthlines.lines import LineTruth, lattice_step, line_ground

from paco.synthetic.library import drawn, library
from paco.synthetic.scoring import mode_0_change

SCRIPT = Path(__file__).resolve()
P2_RUN = SCRIPT.parents[2] / "PAC" / "data" / "output" / "active_p2" / "20261201-123632-f14a"
FREQUENCY_HZ = 15.0


@cache
def _sheet_script() -> ModuleType:
    """scripts/synthetic_sheet.py, loaded once a process."""
    found = importlib.util.spec_from_file_location(
        "synthetic_sheet", SCRIPT.parent / "synthetic_sheet.py"
    )
    assert found is not None and found.loader is not None
    module = importlib.util.module_from_spec(found)
    found.loader.exec_module(module)
    return module


def _sheet_window_receiver_count(file: LineFile) -> int:
    """The receivers of the sheets' windows for `file` (scripts/synthetic_sheet.py's
    sheet_window_receiver_count)."""
    return _sheet_script().sheet_window_receiver_count(file)


def line_change(file: LineFile) -> float:
    """`mode_0_change` at FREQUENCY_HZ of the line `file` makes, from its ground alone (drawn as
    make_line draws it first), then a truth with no shot."""
    receiver_x_m = np.arange(file.receivers.count) * file.receivers.spacing
    path_step_m = lattice_step(file.receivers.spacing, file.shots.between)
    ground = line_ground(file, float(receiver_x_m[-1]), path_step_m)
    truth = LineTruth(
        receiver_positions=tuple(receiver_x_m.tolist()),
        ground=ground,
        quality_factor=file.quality_factor,
        path_step=path_step_m,
    )
    return mode_0_change(truth, receiver_x_m, _sheet_window_receiver_count(file), FREQUENCY_HZ)


def p2_change(run: Path) -> float:
    """The largest over the smallest of the run's picked mode 0 at FREQUENCY_HZ, over its xmids that
    picked it there."""
    picked_m_per_s: list[float] = []
    for path in sorted(run.glob("xmid_*/DispersionCurves_0000.json")):
        for curve in DispersionCurves.load(path).curves:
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
    parser.add_argument("--p2", type=Path, default=P2_RUN)
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    files = library()
    with ProcessPoolExecutor(args.workers) as pool:
        changes = list(pool.map(line_change, files, chunksize=4))
    finite = np.array([c for c in changes if math.isfinite(c)])
    by_lateral_change: dict[str, list[float]] = {}
    for file, change in zip(files, changes, strict=True):
        key = f"{file.mode}/{drawn(file).change.value}"
        by_lateral_change.setdefault(key, []).append(change)
    summary = {
        "frequency_hz": FREQUENCY_HZ,
        "lines": len(files),
        "quartiles": np.quantile(finite, [0.0, 0.25, 0.5, 0.75, 1.0]).round(3).tolist(),
        "share_past_1_5": float(np.mean(finite > 1.5)),
        "share_past_2": float(np.mean(finite > 2.0)),
        "median_by_lateral_change": {
            k: float(np.nanmedian(v)) for k, v in sorted(by_lateral_change.items())
        },
        "p2": p2_change(args.p2) if args.p2.exists() else math.nan,
    }
    args.out.mkdir(parents=True, exist_ok=True)
    report = {"summary": summary, "lines": [[i, c] for i, c in enumerate(changes)]}
    (args.out / "library_change.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()

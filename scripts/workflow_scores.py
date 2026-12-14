"""The workflow's mode 0 scores on the library's sample (paco.synthetic.library.smoke: 12 lines that
cover every family and lateral change) and their clean twins: the mode 0 bar's measures.

    uv run --no-sync python scripts/workflow_scores.py OUT [--lines 0,5] [--all] [--workers W]
    [--resume]

writes OUT/lines/<index>.json (the line's and its twin's scores, workflow_scores.LineScores;
<index> its place in the library) and OUT/summary.json: on the lines and on their twins, the windows' share
whose mode 0 is within its error bars and the share holding no point on another mode (the bars: 95 %), the
median of their median errors, the median share of the source's band they cover, the windows without mode 0
and the mean share of the picks' span outside the band. The lines run one after the other, each modeled (SPECFEM2D: minutes) and run on
W cores, in scratch folders under OUT, each removed when its line is done.
"""

import argparse
import json
import math
import os
import shutil
import statistics
from pathlib import Path
from typing import Any

from paco.synthetic.library import describe, library, smoke
from paco.synthetic.lines import clean_twin, make_line
from paco.synthetic.scoring import windows_within_stds
from paco.synthetic.workflow_scores import LineScores, score_line


def _measures(lines: list[LineScores]) -> dict[str, float]:
    """The bar's measures over the windows of `lines` (their scores, pooled)."""
    scores = [score for line in lines for score in line.scores]
    errors = [score.median_error for score in scores if not math.isnan(score.median_error)]
    outside = [share for line in lines for share in line.outside if not math.isnan(share)]
    others = [other for line in lines for other in line.on_another_mode]
    return {
        "windows": len(scores),
        "within_stds": windows_within_stds(scores),
        "off_other_modes": 1 - sum(others) / len(others) if others else math.nan,
        "median_error": statistics.median(errors) if errors else math.nan,
        "covered": statistics.median(score.covered for score in scores),
        "without_mode_0": len(scores) - len(errors),
        "outside": statistics.fmean(outside) if outside else math.nan,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("out", type=Path)
    parser.add_argument("--lines", type=lambda s: [int(i) for i in s.split(",")], default=None)
    parser.add_argument("--all", action="store_true", help="every line of the library")
    parser.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    parser.add_argument("--resume", action="store_true", help="keep the lines OUT holds")
    args = parser.parse_args()
    specs = library()
    chosen = (
        args.lines
        if args.lines is not None
        else list(range(len(specs)))
        if args.all
        else [specs.index(spec) for spec in smoke()]
    )
    (args.out / "lines").mkdir(parents=True, exist_ok=True)
    shutil.rmtree(args.out / "scratch", ignore_errors=True)  # an interrupted run's lines
    for index in chosen:
        path = args.out / "lines" / f"{index}.json"
        if args.resume and path.exists():
            continue
        spec = specs[index]
        description = describe(spec)
        scored: dict[str, LineScores] = {}
        for name, line in (("line", description), ("twin", clean_twin(description))):
            scratch = args.out / "scratch" / f"{index}-{name}"
            make_line(line, scratch / "records", args.workers)
            scored[name] = score_line(scratch / "records", scratch / "processing", args.workers)
            shutil.rmtree(scratch, ignore_errors=True)
        found: dict[str, Any] = {
            "index": index, "family": spec.family.value, "change": spec.change.value,
            "receivers": spec.receiver_count,
            **{name: scores.model_dump(mode="json") for name, scores in scored.items()},
        }  # fmt: skip
        path.write_text(json.dumps(found))
        print(
            f"line {index:3d} ({spec.receiver_count} receivers): within its bars "
            f"{scored['line'].within_stds:.2f}, twin {scored['twin'].within_stds:.2f}; off the "
            f"other modes {scored['line'].off_other_modes:.2f}, twin "
            f"{scored['twin'].off_other_modes:.2f}; "
            f"{scored['line'].duration_s + scored['twin'].duration_s:.0f} s",
            flush=True,
        )
    results = [json.loads((args.out / "lines" / f"{i}.json").read_text()) for i in chosen]
    report: dict[str, Any] = {"lines": len(results)}
    for name in ("line", "twin"):
        report[name] = _measures([LineScores.model_validate(r[name]) for r in results])
    (args.out / "summary.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()

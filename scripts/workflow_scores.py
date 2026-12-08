"""The workflow's mode 0 scores on the library's sample (paco.synthetic.library.smoke: 12 lines that
cover every family, lateral change and mode) and their clean twins: the mode 0 bar's measures.

    uv run --no-sync python scripts/workflow_scores.py OUT [--lines 0,5] [--all] [--workers W]
    [--resume]

writes OUT/lines/<index>.json (the line's and its twin's scores, window by window; <index> its
place in the library) and OUT/summary.json: on the lines and on their twins, by mode and over
all, the windows' share whose mode 0 is within 5 % (the bar: 95 %), the median of their median
errors, the median share of the source's band they cover, the windows without mode 0 and the mean
share of the picks' span outside the band. The lines run one after the other, each on W cores,
in scratch folders under OUT, each removed when its line is done.
"""

import argparse
import json
import math
import os
import shutil
import statistics
from pathlib import Path
from typing import Any

from synthlines.config import clean_twin

from paco.synthetic.library import drawn, library, smoke
from paco.synthetic.scoring import WITHIN_5
from paco.synthetic.workflow_scores import LineScores, score_line


def _scores(scores: LineScores) -> dict[str, Any]:
    return {
        "window_receiver_count": scores.window_receiver_count,
        "within_5": scores.within_5,
        "duration_s": round(scores.duration_s, 1),
        "windows": [
            {
                "xmid_m": xmid_m,
                "median_error": score.median_error,
                "within_5": score.within_5,
                "covered": score.covered,
                "outside": outside,
            }
            for xmid_m, score, outside in zip(
                scores.xmids_m, scores.scores, scores.outside, strict=True
            )
        ],
    }


def _measures(windows: list[dict[str, Any]]) -> dict[str, float]:
    """The bar's measures over `windows` (each window's scores, pooled over lines)."""
    errors = [w["median_error"] for w in windows if not math.isnan(w["median_error"])]
    outside = [w["outside"] for w in windows if not math.isnan(w["outside"])]
    return {
        "windows": len(windows),
        "within_5": sum(w["median_error"] <= WITHIN_5 for w in windows) / len(windows),
        "median_error": statistics.median(errors) if errors else math.nan,
        "covered": statistics.median(w["covered"] for w in windows),
        "without_mode_0": len(windows) - len(errors),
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
    files = library()
    chosen = (
        args.lines
        if args.lines is not None
        else list(range(len(files)))
        if args.all
        else [files.index(file) for file in smoke()]
    )
    (args.out / "lines").mkdir(parents=True, exist_ok=True)
    shutil.rmtree(args.out / "scratch", ignore_errors=True)  # an interrupted run's lines
    for index in chosen:
        path = args.out / "lines" / f"{index}.json"
        if args.resume and path.exists():
            continue
        file = files[index]
        ground = drawn(file)
        found: dict[str, Any] = {
            "index": index, "mode": file.mode, "family": ground.family.value,
            "change": ground.change.value, "receivers": file.receivers.count,
        }  # fmt: skip
        for name, line_file in (("line", file), ("twin", clean_twin(file))):
            scratch = args.out / "scratch" / f"{index}-{name}"
            found[name] = _scores(score_line(line_file, scratch, args.workers))
            shutil.rmtree(scratch, ignore_errors=True)
        path.write_text(json.dumps(found))
        print(
            f"line {index:3d} ({file.mode}, {file.receivers.count} receivers): within 5 % "
            f"{found['line']['within_5']:.2f}, twin {found['twin']['within_5']:.2f}, "
            f"{found['line']['duration_s'] + found['twin']['duration_s']:.0f} s",
            flush=True,
        )
    results = [json.loads((args.out / "lines" / f"{i}.json").read_text()) for i in chosen]
    report: dict[str, Any] = {"lines": len(results)}
    for name in ("line", "twin"):
        by_mode = {
            mode: [w for r in results if r["mode"] == mode for w in r[name]["windows"]]
            for mode in sorted({r["mode"] for r in results})
        }
        every = [w for r in results for w in r[name]["windows"]]
        report[name] = {
            **{mode: _measures(windows) for mode, windows in by_mode.items()},
            "all": _measures(every),
        }
    (args.out / "summary.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()

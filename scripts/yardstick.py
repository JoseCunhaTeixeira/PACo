"""The yardstick on the library: each line and its clean twin (paco.synthetic.yardstick),
code's choices scored against them, and the bars' summary.

    uv run --no-sync python scripts/yardstick.py OUT [--lines 0,5,12] [--sample N] [--workers W]
        [--resume]

writes OUT/lines/<index>.json (the line's yardstick, its readings left out, and code's score, its
twin's beside) and OUT/summary.json: the shares of lines whose length, and of xmids whose shot
range, meet the bars (1.2 times the best's error; and the same or within 2 points), on the lines
and on their twins, on the draw the choices were made on and on the line's other noise draw
(heldout), with the luck: how much the best's and code's errors move from one draw to the other.
The lines are modeled (SPECFEM2D: minutes a line, on one core) in scratch folders under OUT, each
removed when its line is done; a line's other noise draw is modeled beside it, its twin standing for
its own (a clean line draws no noise).
"""

import argparse
import json
import math
import shutil
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

from paco.synthetic.library import LineSpec, describe, library
from paco.synthetic.lines import clean_twin, make_line
from paco.synthetic.yardstick import CodeScore, code_score, summary, yardstick

POINTS = 0.02  # the bar's other form: within 2 points of the best's error
# What a line's file leaves out of its yardstick: its scratch folder, removed with the line, and
# its readings, most of it, which no bar reads.
LEFT_OUT = {"folder", "readings", "code_readings"}


def scored_line(index: int, spec: LineSpec, out: Path, sample: int) -> dict[str, Any]:
    """The yardstick and code's score of the library's line `index` and of its twin."""
    started_s = time.perf_counter()
    scratch = out / "scratch" / str(index)
    description = describe(spec)
    lines = {
        "line": description,
        "other": description.replace(noise=description.noise.replace(draw=1)),
        "twin": clean_twin(description),
    }
    for name, line in lines.items():
        make_line(line, scratch / name, workers=1)
    found: dict[str, Any] = {"index": index, "family": spec.family.value,
                             "change": spec.change.value, "receivers": spec.receiver_count}  # fmt: skip
    for name, held_out in (("line", "other"), ("twin", "twin")):
        stick = yardstick(scratch / name, sample)
        found[name] = {
            "yardstick": stick.model_dump(mode="json", exclude=LEFT_OUT),
            "code": code_score(scratch / name, stick, scratch / held_out).model_dump(mode="json"),
        }
    shutil.rmtree(scratch, ignore_errors=True)
    found["duration_s"] = round(time.perf_counter() - started_s, 1)
    (out / "lines" / f"{index}.json").write_text(json.dumps(found))
    return found


def _scores(results: list[dict[str, Any]], name: str) -> list[CodeScore]:
    return [CodeScore.model_validate(result[name]["code"]) for result in results]


def _luck(scores: list[CodeScore]) -> dict[str, float]:
    """How much the errors move from the draw the choices were made on to the other, means over
    lines (the lengths) and xmids (the ranges): the best's, its luck where positive, and code's."""

    def mean(values: list[float]) -> float:
        return sum(values) / len(values) if values else math.nan

    pairs = [
        (one, other)
        for s in scores
        for one, other in zip(s.range_errors, s.heldout_range_errors, strict=True)
    ]
    return {
        "length_best": mean([s.heldout_length_errors[1] - s.length_errors[1] for s in scores]),
        "length_code": mean([s.heldout_length_errors[0] - s.length_errors[0] for s in scores]),
        "range_best": mean([other[1] - one[1] for one, other in pairs]),
        "range_code": mean([other[0] - one[0] for one, other in pairs]),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("out", type=Path)
    parser.add_argument("--lines", type=lambda s: [int(i) for i in s.split(",")], default=None)
    parser.add_argument("--sample", type=int, default=1)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument(
        "--resume", action="store_true", help="keep the lines OUT/lines already holds, run the rest"
    )
    args = parser.parse_args()
    specs = library()
    chosen = args.lines if args.lines is not None else list(range(len(specs)))
    (args.out / "lines").mkdir(parents=True, exist_ok=True)
    results: list[dict[str, Any]] = []
    if args.resume:
        done = [i for i in chosen if (args.out / "lines" / f"{i}.json").exists()]
        results = [json.loads((args.out / "lines" / f"{i}.json").read_text()) for i in done]
        chosen = [i for i in chosen if i not in set(done)]
        shutil.rmtree(args.out / "scratch", ignore_errors=True)  # an interrupted run's lines
        print(f"{len(done)} lines kept, {len(chosen)} to run", flush=True)
    with ProcessPoolExecutor(args.workers) as pool:
        futures = [pool.submit(scored_line, i, specs[i], args.out, args.sample) for i in chosen]
        for future in futures:
            result = future.result()
            results.append(result)
            print(f"line {result['index']:3d} ({result['receivers']} receivers): "
                  f"{result['duration_s']} s", flush=True)  # fmt: skip
    report = {
        "lines": len(results),
        "sample": args.sample,
        "duration_s": {
            "sum": sum(r["duration_s"] for r in results),
            "max": max(r["duration_s"] for r in results),
        },
    }
    for name in ("line", "twin"):
        scores = _scores(results, name)
        report[name] = {
            "ratio": summary(scores),
            "ratio_or_points": summary(scores, points=POINTS),
            "heldout": {
                "ratio": summary(scores, heldout=True),
                "ratio_or_points": summary(scores, points=POINTS, heldout=True),
            },
            "luck": _luck(scores),
        }
    (args.out / "summary.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()

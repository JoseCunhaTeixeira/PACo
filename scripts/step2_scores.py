"""Step 2's scores: each shot's trigger and mute as the workflow chooses them (its scratch pass,
paco.workflow.shots.with_shots) on lines PAC's Modeling page made, against their truth: each
trigger's error, and mode 0's error on the images (paco.synthetic.yardstick.records_error, active
or passive-active: its shots imaged through their correlations) without step 2 (the preset's
records), with it, and with its mutes on the true triggers.

    uv run --no-sync python scripts/step2_scores.py OUT LINE... [--mode M] [--workers W]

LINE a line's records folder (data/modeling/<line>/records); M active (the default) or
passive-active; writes OUT/<line>.json and prints a row a line, W lines at a time (8 by default).
"""

import argparse
import json
import shutil
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

from sigpipe.applications.line.processing import ProcessingMode
from sigpipe.objects.measures.limits import SignalLimits
from sigpipe.pipelines.pipeline import Pipeline
from sigpipe.pipelines.steps.records import Shift

from paco.presets import preset
from paco.synthetic.lines import read_line
from paco.synthetic.yardstick import records_error
from paco.workflow.shots import with_shots


def _on_trigger(steps: Pipeline, trigger_s: float) -> Pipeline:
    """`steps` with their Shift moved to `trigger_s`."""
    return steps.replace(
        steps=tuple(
            Shift(trigger_time_s=trigger_s) if isinstance(step, Shift) else step
            for step in steps.steps
        )
    )


def score(folder: Path, out: Path, mode: ProcessingMode) -> dict[str, Any]:
    """The line of records folder `folder` scored in `mode`, its row written to
    `out`/<line>.json."""
    name = folder.parent.name
    made = read_line(folder)
    processing = preset(mode)
    passive_active = mode == ProcessingMode.PASSIVE_ACTIVE
    scratch = out / "scratch" / name
    shutil.rmtree(scratch, ignore_errors=True)
    scratch.mkdir(parents=True)
    chosen, choices = with_shots(processing, made.profile, folder, scratch, 1)
    shutil.rmtree(scratch, ignore_errors=True)
    true_s = {shot.record: shot.time_s for shot in made.drew.shots}
    found_s = {
        record: float(next(c.value for c in choices[record] if c.setting == "shift.trigger_time_s"))
        for record in true_s
    }
    row = {
        "line": name,
        "none": records_error(
            folder, lambda _record: processing.records, passive_active=passive_active
        ),
        "step2": records_error(folder, chosen.steps_of, passive_active=passive_active),
        "step2_true_trigger": records_error(
            folder,
            lambda record: _on_trigger(chosen.steps_of(record), true_s[record]),
            passive_active=passive_active,
        ),
        "triggers": {record: [true_s[record], found_s[record]] for record in true_s},
        "choices": {
            record: {choice.setting: choice.value for choice in made_choices}
            for record, made_choices in choices.items()
        },
    }
    (out / f"{name}.json").write_text(json.dumps(row, indent=1))
    return row


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("out", type=Path)
    parser.add_argument("lines", type=Path, nargs="+")
    parser.add_argument("--mode", type=ProcessingMode, default=ProcessingMode.ACTIVE)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    limit_ms = SignalLimits().max_trigger_error_s * 1_000
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [
            pool.submit(score, folder.resolve(), args.out.resolve(), args.mode)
            for folder in args.lines
        ]
        for future in futures:
            row = future.result()
            errors_ms = [(found - true) * 1_000 for true, found in row["triggers"].values()]
            within = sum(abs(error_ms) <= limit_ms for error_ms in errors_ms)
            print(
                f"{row['line']:<22} none {row['none']:.3f} step2 {row['step2']:.3f} "
                f"({row['step2'] - row['none']:+.3f}; true trigger {row['step2_true_trigger']:.3f}) "
                f"| triggers within {limit_ms:g} ms {within}/{len(errors_ms)}, "
                f"worst {max(errors_ms, key=abs):+.1f} ms",
                flush=True,
            )
    shutil.rmtree(args.out / "scratch", ignore_errors=True)


if __name__ == "__main__":
    main()

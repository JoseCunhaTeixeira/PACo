"""The workflow's scores on synthetic lines: a line made (synthlines), run by the workflow
(paco.workflow.run) and each window's mode 0 scored against the line's truth, for the mode 0 bar
(within 5 % in 95 % of windows)."""

import math
import time
from pathlib import Path

import numpy as np
from sigpipe.base.workspace import Folders
from sigpipe.dataio.dispersion.picks import load_curves
from sigpipe.objects.model import Model
from sigpipe.objects.modeling import PassiveField
from sigpipe.objects.profile import ProcessingMode
from sigpipe.pipelines.line.folder import xmid_of
from sigpipe.pipelines.line.processing import preset
from synthlines.config import LineFile
from synthlines.dataio.run import write_run
from synthlines.lines import Line, make_line

from paco.synthetic.scoring import Mode0Score, mode_0_score, windows_within_5
from paco.workflow.run import run_line

# The frequencies a window's mode 0 is scored at: so many, evenly over the line's source band.
PROBES = 50


class LineScores(Model):
    """A line's run scored: its window `length` (receivers), its windows' `xmids`, their mode 0's
    `scores` (mode_0_score over the line's source band: a window without mode 0 scores NaN, covering
    none of it) and the share of each mode 0's frequency span `outside` that band (where the
    records hold no energy: NaN, no mode 0), and the run's `seconds`."""

    length: int
    xmids: tuple[float, ...]
    scores: tuple[Mode0Score, ...]
    outside: tuple[float, ...]
    seconds: float

    @property
    def within_5(self) -> float:
        """The share of its windows whose mode 0's median error is within 5 % (windows_within_5)."""
        return windows_within_5(self.scores)


def score_line(file: LineFile, scratch: Path, workers: int = 1) -> LineScores:
    """`file`'s line made in `scratch` (input/, output/; left there), run by the workflow on
    `workers` cores, each window's mode 0 (its picks) scored against the line's truth under the
    window's receivers at PROBES frequencies over the source's band (its wavelet's; a passive
    line's noise field's), the curve read between its points."""
    line = make_line(file)
    write_run(line, scratch / "input" / "line")
    workspace = Folders(input_dir=scratch / "input", output_dir=scratch / "output", workers=workers)
    started = time.perf_counter()
    run = run_line("line", preset(ProcessingMode(file.mode)), workspace)
    seconds = time.perf_counter() - started
    length = int(next(choice.value for choice in run.line if choice.setting == "windowing.length"))
    if file.mode == "passive":
        field = file.field or PassiveField()
        low, high = field.min_frequency, field.max_frequency
    else:
        low, high = file.source.wavelet.min_frequency, file.source.wavelet.max_frequency
    probes = np.linspace(low, high, PROBES)
    half = (length - 1) / 2 * file.receivers.spacing
    run_folder = workspace.output_dir / "line" / run.run_id
    folders = sorted(run.windows, key=xmid_of)
    scored = [_scored(line, run_folder / folder, half, probes) for folder in folders]
    return LineScores(
        length=length,
        xmids=tuple(xmid_of(folder) for folder in folders),
        scores=tuple(score for score, _ in scored),
        outside=tuple(share for _, share in scored),
        seconds=seconds,
    )


def _scored(line: Line, folder: Path, half: float, probes: np.ndarray) -> tuple[Mode0Score, float]:
    """The mode 0 picked in window `folder` against the truth under its receivers (`half` its span
    either side of its middle), at `probes` (the source's band), the curve read between its
    points; and the share of its frequency span outside the band."""
    xmid = xmid_of(folder.name)
    truth = line.truth.mode_0_under(xmid - half, xmid + half, probes)
    curves = load_curves(folder)
    mode_0 = next((curve for curve in curves if curve.mode == 0), None) if curves else None
    if mode_0 is None:
        return mode_0_score(probes, np.full(probes.size, np.nan), truth), math.nan
    order = np.argsort(mode_0.frequencies)
    frequencies = mode_0.frequencies[order]
    velocities = mode_0.velocities[order]
    score = mode_0_score(
        probes, np.interp(probes, frequencies, velocities, left=np.nan, right=np.nan), truth
    )
    span = frequencies[-1] - frequencies[0]
    beyond = max(0.0, probes[0] - frequencies[0]) + max(0.0, frequencies[-1] - probes[-1])
    return score, min(1.0, beyond / span) if span > 0 else 0.0

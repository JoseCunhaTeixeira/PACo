"""The workflow's scores on synthetic lines: a line made (paco.synthetic.lines.make_line), run by
the workflow (paco.workflow.run) and each window's mode 0 scored against the line's truth, for the
mode 0 bar (within 5 % in 95 % of windows)."""

import math
import time
from pathlib import Path

import numpy as np
from sigpipe.applications.line.folder import xmid_of
from sigpipe.applications.line.modelling import read_line_files, receiver_spacing_m
from sigpipe.applications.line.picking import load_curves
from sigpipe.objects.acquisition.profile import ProcessingMode
from sigpipe.objects.model import Model

from paco.presets import preset
from paco.synthetic.lines import source_band_hz
from paco.synthetic.scoring import Mode0Score, mode_0_score, windows_within_5
from paco.synthetic.truth import LineTruth, load_truth
from paco.workflow.run import run_line

# How many frequencies a window's mode 0 is scored at, evenly over the line's source band.
PROBE_COUNT = 50


class LineScores(Model):
    """A line's run scored: its window length in receivers, `window_receiver_count`, its windows'
    `xmids_m`, their mode 0's `scores` (mode_0_score over the line's source band: a window without
    mode 0 scores NaN, covering none of it) and the share of each mode 0's frequency span `outside`
    that band (where the records hold no energy: NaN, no mode 0), and the run's `duration_s`."""

    window_receiver_count: int
    xmids_m: tuple[float, ...]
    scores: tuple[Mode0Score, ...]
    outside: tuple[float, ...]
    duration_s: float

    @property
    def within_5(self) -> float:
        """The share of its windows whose mode 0's median error is within 5 % (windows_within_5)."""
        return windows_within_5(self.scores)


def score_line(folder: Path, runs_folder: Path, workers: int = 1) -> LineScores:
    """The line made in `folder` (make_line) run by the workflow into `runs_folder` (left there) on
    `workers` cores, each window's mode 0 (its picks) scored against the line's truth under the
    window's receivers at PROBE_COUNT frequencies over the source's band (its wavelet's), the
    curve read between its points."""
    description, _ = read_line_files(folder)
    truth = load_truth(folder)
    started_s = time.perf_counter()
    run = run_line(preset(ProcessingMode.ACTIVE), folder, runs_folder, workers=workers)
    duration_s = time.perf_counter() - started_s
    window_receiver_count = int(
        next(choice.value for choice in run.line if choice.setting == "windowing.receiver_count")
    )
    probe_frequencies_hz = np.linspace(*source_band_hz(description), PROBE_COUNT)
    half_span_m = (window_receiver_count - 1) / 2 * receiver_spacing_m(description.receivers)
    run_folder = runs_folder / run.run_id
    folders = sorted(run.windows, key=xmid_of)
    scored = [
        _scored(truth, run_folder / folder_name, half_span_m, probe_frequencies_hz)
        for folder_name in folders
    ]
    return LineScores(
        window_receiver_count=window_receiver_count,
        xmids_m=tuple(xmid_of(folder_name) for folder_name in folders),
        scores=tuple(score for score, _ in scored),
        outside=tuple(fraction for _, fraction in scored),
        duration_s=duration_s,
    )


def _scored(
    truth: LineTruth, folder: Path, half_span_m: float, probe_frequencies_hz: np.ndarray
) -> tuple[Mode0Score, float]:
    """The mode 0 picked in window `folder` against the truth under its receivers (`half_span_m`
    its span either side of its middle), at `probe_frequencies_hz` (the source's band), the curve
    read between its points; and the share of its frequency span outside the band."""
    xmid_m = xmid_of(folder.name)
    true_velocities_m_per_s = truth.mode_0_under(
        xmid_m - half_span_m, xmid_m + half_span_m, probe_frequencies_hz
    )
    curves = load_curves(folder)
    mode_0 = next((curve for curve in curves if curve.mode == 0), None) if curves else None
    if mode_0 is None:
        return mode_0_score(
            probe_frequencies_hz,
            np.full(probe_frequencies_hz.size, np.nan),
            true_velocities_m_per_s,
        ), math.nan
    order = np.argsort(mode_0.frequencies_hz)
    frequencies_hz = mode_0.frequencies_hz[order]
    velocities_m_per_s = mode_0.velocities_m_per_s[order]
    score = mode_0_score(
        probe_frequencies_hz,
        np.interp(
            probe_frequencies_hz, frequencies_hz, velocities_m_per_s, left=np.nan, right=np.nan
        ),
        true_velocities_m_per_s,
    )
    span_hz = frequencies_hz[-1] - frequencies_hz[0]
    beyond_hz = max(0.0, probe_frequencies_hz[0] - frequencies_hz[0]) + max(
        0.0, frequencies_hz[-1] - probe_frequencies_hz[-1]
    )
    return score, min(1.0, beyond_hz / span_hz) if span_hz > 0 else 0.0

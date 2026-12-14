"""The workflow's scores on synthetic lines: a line made (paco.synthetic.lines.make_line), run by
the workflow (paco.workflow.run) and each window's mode 0 and inversion scored against the line's
truth: for the mode 0 bars, within its error bars in 95 % of windows, no point on another mode in
95 %; for the inversion, its Vs against the true column at the window's middle down to the depth
informed (scoring.inversion_score: within the kept models' band, each depth's error and the
time-averaged Vs's)."""

import math
import time
from pathlib import Path

import numpy as np
from sigpipe.algorithms.grounds.sections.velocity import DEFAULT_MODEL
from sigpipe.algorithms.measures.model import informed_depth_or_bottom
from sigpipe.applications.line.folder import WINDOW_FILE, xmid_of
from sigpipe.applications.line.inversion import load_model_report, load_result
from sigpipe.applications.line.modeling import read_line_files, receiver_positions_m
from sigpipe.applications.line.picking import load_curves
from sigpipe.applications.line.processing import ProcessingMode
from sigpipe.io.profile_folder import read_profile
from sigpipe.objects.acquisition.window import Window
from sigpipe.objects.grounds.velocity_model import VelocityModel
from sigpipe.objects.model import Model

from paco.presets import preset
from paco.synthetic.lines import source_band_hz
from paco.synthetic.scoring import (
    NOT_INVERTED,
    InversionScore,
    Mode0Score,
    inversion_score,
    mode_0_score,
    on_another_mode,
    windows_within_bands,
    windows_within_stds,
)
from paco.synthetic.truth import MODES, LineTruth, load_truth
from paco.workflow.run import run_line

# How many frequencies a window's mode 0 is scored at, evenly over the line's source band.
PROBE_COUNT = 50


class LineScores(Model):
    """A line's run scored: its window length in receivers, `window_receiver_count`, its windows'
    `xmids_m`, their mode 0's `scores` (mode_0_score over the line's source band: a window without
    mode 0 scores NaN, covering none of it), the share of each mode 0's frequency span `outside`
    that band (where the records hold no energy: NaN, no mode 0), whether each holds a point
    `on_another_mode` (scoring.on_another_mode), each one's `inversions` (inversion_errors: NaN in
    each where it was not inverted), and the run's `duration_s`."""

    window_receiver_count: int
    xmids_m: tuple[float, ...]
    scores: tuple[Mode0Score, ...]
    outside: tuple[float, ...]
    on_another_mode: tuple[bool, ...]
    inversions: tuple[InversionScore, ...]
    duration_s: float

    @property
    def within_stds(self) -> float:
        """The share of its windows whose mode 0 is within its error bars (windows_within_stds)."""
        return windows_within_stds(self.scores)

    @property
    def off_other_modes(self) -> float:
        """The share of its windows whose mode 0 holds no point on another mode (NaN without
        windows)."""
        if not self.on_another_mode:
            return math.nan
        return 1 - sum(self.on_another_mode) / len(self.on_another_mode)

    @property
    def within_bands(self) -> float:
        """The share of its windows holding mode 0 whose inversion is within the kept models'
        bands (windows_within_bands: one whose inversion failed a miss)."""
        return windows_within_bands(
            [
                inverted
                for inverted, mode_0 in zip(self.inversions, self.scores, strict=True)
                if not math.isnan(mode_0.median_error)
            ]
        )


def score_line(folder: Path, runs_folder: Path, workers: int = 1) -> LineScores:
    """The line made in `folder` (make_line) run by the workflow into `runs_folder` (left there) on
    `workers` cores, each window's mode 0 (its picks) scored against the line's truth under the
    window's receivers at PROBE_COUNT frequencies over the source's band (its wavelet's), the
    curve and its uncertainties read between its points, and its inversion against the true
    column at its middle (inversion_errors)."""
    description, _ = read_line_files(folder)
    truth = load_truth(folder)
    started_s = time.perf_counter()
    profile = read_profile(folder)
    run = run_line(preset(ProcessingMode.ACTIVE), profile, folder, runs_folder, workers=workers)
    duration_s = time.perf_counter() - started_s
    window_receiver_count = int(
        next(choice.value for choice in run.line if choice.setting == "windowing.receiver_count")
    )
    probe_frequencies_hz = np.linspace(*source_band_hz(description), PROBE_COUNT)
    receiver_x_m = np.array(receiver_positions_m(description.receivers))
    run_folder = runs_folder / run.run_id
    folders = [run_folder / name for name in sorted(run.windows, key=xmid_of)]
    windows = [Window.load(folder / WINDOW_FILE) for folder in folders]
    scored = [
        window_score(truth, folder, window, receiver_x_m, probe_frequencies_hz)
        for folder, window in zip(folders, windows, strict=True)
    ]
    inversions = tuple(
        inversion_errors(folder, truth.column_at(window.xmid_m))
        for folder, window in zip(folders, windows, strict=True)
    )
    return LineScores(
        window_receiver_count=window_receiver_count,
        xmids_m=tuple(window.xmid_m for window in windows),
        scores=tuple(score for score, _, _ in scored),
        outside=tuple(fraction for _, fraction, _ in scored),
        on_another_mode=tuple(other for _, _, other in scored),
        inversions=inversions,
        duration_s=duration_s,
    )


def inversion_errors(folder: Path, true_column: VelocityModel) -> InversionScore:
    """The inversion of the window in `folder` against `true_column` (scoring.inversion_score):
    its model PAC shows first (sigpipe's DEFAULT_MODEL, the kept models' median Vs at each depth)
    and its kept models' band, down to its depth informed (its report's, the models' bottom where
    the whole column is informed); NOT_INVERTED where it was not inverted, or its inversion not
    measured (no depth informed known)."""
    result, report = load_result(folder), load_model_report(folder)
    if result is None or report is None:
        return NOT_INVERTED
    return inversion_score(
        result.models[DEFAULT_MODEL],
        result.shear_velocity_spread,
        true_column,
        informed_depth_or_bottom(report.inversion),
    )


def window_score(
    truth: LineTruth,
    folder: Path,
    window: Window,
    receiver_x_m: np.ndarray,
    probe_frequencies_hz: np.ndarray,
) -> tuple[Mode0Score, float, bool]:
    """The mode 0 picked in the folder `folder` of `window` against the truth under the window's
    receivers (the line's at `receiver_x_m`), at `probe_frequencies_hz` (the source's band), the
    curve and its uncertainties read between its points (none known: NaN, not judged); the share
    of its frequency span outside the band; and whether one of its points lies on another true
    mode (scoring.on_another_mode, at its own frequencies)."""
    start_m, end_m = (
        float(receiver_x_m[window.receiver_indices[0]]),
        float(receiver_x_m[window.receiver_indices[-1]]),
    )
    true_velocities_m_per_s = truth.mode_under(0, start_m, end_m, probe_frequencies_hz)
    curves = load_curves(folder)
    mode_0 = next((curve for curve in curves if curve.mode == 0), None) if curves else None
    if mode_0 is None:
        nothing = np.full(probe_frequencies_hz.size, np.nan)
        return (
            mode_0_score(probe_frequencies_hz, nothing, nothing, true_velocities_m_per_s),
            math.nan,
            False,
        )
    order = np.argsort(mode_0.frequencies_hz)
    frequencies_hz = mode_0.frequencies_hz[order]
    velocities_m_per_s = mode_0.velocities_m_per_s[order]
    stds_m_per_s = (
        np.full(frequencies_hz.size, np.nan)
        if mode_0.velocity_stds_m_per_s is None
        else mode_0.velocity_stds_m_per_s[order]
    )
    read_m_per_s, read_stds_m_per_s = (
        np.interp(probe_frequencies_hz, frequencies_hz, values, left=np.nan, right=np.nan)
        for values in (velocities_m_per_s, stds_m_per_s)
    )
    score = mode_0_score(
        probe_frequencies_hz, read_m_per_s, read_stds_m_per_s, true_velocities_m_per_s
    )
    span_hz = frequencies_hz[-1] - frequencies_hz[0]
    beyond_hz = max(0.0, probe_frequencies_hz[0] - frequencies_hz[0]) + max(
        0.0, frequencies_hz[-1] - probe_frequencies_hz[-1]
    )
    other = on_another_mode(
        velocities_m_per_s,
        stds_m_per_s,
        truth.mode_under(0, start_m, end_m, frequencies_hz),
        [truth.mode_under(mode, start_m, end_m, frequencies_hz) for mode in MODES if mode != 0],
    )
    return score, min(1.0, beyond_hz / span_hz) if span_hz > 0 else 0.0, other

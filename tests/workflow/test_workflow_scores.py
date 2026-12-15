"""The workflow's scores on a synthetic line: its run's mode 0 at each window against the truth."""

import math
from pathlib import Path

import numpy as np
import pytest
from sigpipe.applications.line.folder import window_folder
from sigpipe.objects.acquisition.acquisition import LinearAcquisition
from sigpipe.objects.acquisition.window import Window
from sigpipe.objects.coordinate import Coordinate

from paco.synthetic.workflow_scores import score_line, window_score

# Two positions this close are one: far under a millimetre, far over the floats' rounding.
POSITION_MARGIN_M = 1e-9


def test_a_clean_lines_scores_are_finite_shares(
    made_lines: dict[str, Path], tmp_path: Path
) -> None:
    scores = score_line(made_lines["active_clean"], tmp_path / "runs", workers=2)
    assert scores.window_receiver_count >= 5 and len(scores.xmids_m) == len(scores.scores) > 0
    picked = [score for score in scores.scores if not math.isnan(score.median_error)]
    assert picked
    for score in picked:
        assert score.median_error >= 0
        assert 0 <= score.within_stds <= 1 and 0 < score.covered <= 1
    # The stored clean line's windows of 5 receivers (every length passing its trials, the
    # shortest kept, as the original keeps it): 3 in 4 within their error bars.
    assert 0.7 <= scores.within_stds <= 1
    assert all(0 <= fraction <= 1 for fraction in scores.outside if not math.isnan(fraction))
    # Its mode 0 off the higher modes at every window.
    assert len(scores.on_another_mode) == len(scores.xmids_m) and scores.off_other_modes == 1.0
    # Each window picked inverted, its Vs scored down to its depth informed (the tests' short
    # chains: far from the truth, but errors).
    assert len(scores.inversions) == len(scores.xmids_m)
    for inverted, mode_0 in zip(scores.inversions, scores.scores, strict=True):
        errors = (inverted.median_error, inverted.median_error_in_bands, inverted.average_error)
        assert all(math.isnan(error) == math.isnan(mode_0.median_error) for error in errors)
        assert all(error >= 0 for error in errors if not math.isnan(error))
    assert 0 <= scores.within_bands <= 1
    assert scores.duration_s > 0


class SpansAsked:
    """A line's truth that keeps each mode and span it is read under; every mode 300 m/s
    everywhere."""

    def __init__(self) -> None:
        self.asked: list[tuple[int, float, float]] = []

    def mode_under(
        self, mode: int, low_m: float, high_m: float, frequencies_hz: np.ndarray
    ) -> np.ndarray:
        self.asked.append((mode, low_m, high_m))
        return np.full(np.asarray(frequencies_hz).size, 300.0)


def test_a_windows_truth_is_read_under_its_own_receivers(tmp_path: Path) -> None:
    # Receivers 0.75 m apart from 7.5 m; a window of the 3rd to the 6th, its middle 10.125 m and
    # its folder named to the centimetre (xmid_10.12): the truth is read under its receivers, not
    # around its folder's name.
    receiver_x_m = 7.5 + 0.75 * np.arange(8)
    receivers = tuple(Coordinate(x_m=float(x), y_m=0.0, z_m=0.0) for x in receiver_x_m[2:6])
    shot = Coordinate(x_m=0.0, y_m=0.0, z_m=0.0)
    window = Window(
        xmid_m=10.125,
        records=("1.mseed",),
        receiver_indices=(2, 3, 4, 5),
        acquisitions=(LinearAcquisition(source=shot, receivers=receivers),),
    )
    folder = tmp_path / window_folder(window.xmid_m)
    folder.mkdir()
    truth = SpansAsked()

    window_score(truth, folder, window, receiver_x_m, np.linspace(10.0, 40.0, 5))  # pyright: ignore[reportArgumentType]

    assert folder.name == "xmid_10.12"
    ((mode, low_m, high_m),) = truth.asked  # no curve: mode 0 alone read
    assert mode == 0
    assert low_m == pytest.approx(9.0, abs=POSITION_MARGIN_M)
    assert high_m == pytest.approx(11.25, abs=POSITION_MARGIN_M)

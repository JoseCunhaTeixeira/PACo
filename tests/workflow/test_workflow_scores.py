"""The workflow's scores on a synthetic line: its run's mode 0 at each window against the truth."""

import math
from pathlib import Path

from paco.synthetic.workflow_scores import score_line


def test_a_clean_lines_scores_are_finite_shares(
    made_lines: dict[str, Path], tmp_path: Path
) -> None:
    scores = score_line(made_lines["active_clean"], tmp_path / "runs", workers=2)
    assert scores.window_receiver_count >= 5 and len(scores.xmids_m) == len(scores.scores) > 0
    picked = [score for score in scores.scores if not math.isnan(score.median_error)]
    assert picked
    for score in picked:
        assert score.median_error >= 0
        assert 0 <= score.within_5 <= 1 and 0 < score.covered <= 1
    # The stored clean line's 18 windows of 7 receivers: all within 5 % (medians 0.4 to 2 %).
    assert 0.8 <= scores.within_5 <= 1
    assert all(0 <= fraction <= 1 for fraction in scores.outside if not math.isnan(fraction))
    assert scores.duration_s > 0

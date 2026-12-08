"""The workflow's scores on a synthetic line: its run's mode 0 at each window against the truth."""

import math
from pathlib import Path

from workflow_lines import ACTIVE

from paco.synthetic.workflow_scores import score_line


def test_a_clean_lines_scores_are_finite_shares(tmp_path: Path) -> None:
    scores = score_line(ACTIVE, tmp_path, workers=2)
    assert scores.window_receiver_count >= 5 and len(scores.xmids_m) == len(scores.scores) > 0
    picked = [score for score in scores.scores if not math.isnan(score.median_error)]
    assert picked
    for score in picked:
        assert score.median_error >= 0
        assert 0 <= score.within_5 <= 1 and 0 < score.covered <= 1
    assert 0.8 <= scores.within_5 <= 1
    assert all(0 <= share <= 1 for share in scores.outside if not math.isnan(share))
    assert scores.duration_s > 0

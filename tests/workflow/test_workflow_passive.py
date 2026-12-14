"""A passive window's f-k selection: the strictest threshold of the workflow's that still keeps
enough of its segments, from their ratios."""

from sigpipe.applications.line.processing import ProcessingMode
from sigpipe.objects.records.selection import Selection
from sigpipe.pipelines.steps.records import SelectionFK

from paco.presets import preset
from paco.workflow.passive import MIN_SEGMENTS, SELECTION_THRESHOLDS, window_selection


def _scores(ratios: list[float]) -> Selection:
    """A window's segments with these f-k ratios, as its selection at 0.2 saved them."""
    return Selection(
        threshold=0.2,
        flip_negatives=True,
        ratios=tuple(ratios),
        kept=tuple(abs(ratio) > 0.2 for ratio in ratios),
    )


def _selection() -> SelectionFK:
    selection = preset(ProcessingMode.PASSIVE).windows.first(SelectionFK)
    assert selection is not None
    return selection


def test_a_window_takes_the_strictest_threshold_keeping_enough_segments() -> None:
    # 20 segments over 0.3, of either sign, and 5 over 0.35: 0.3 keeps enough, 0.35 does not.
    ratios = [0.32] * 10 + [-0.31] * 5 + [0.4] * 5 + [0.1] * 40

    own, (choice,) = window_selection(_selection(), _scores(ratios))

    assert own == _selection().replace(threshold=0.3)
    assert (choice.setting, choice.value) == ("SelectionFK.threshold", "0.3")
    assert (
        choice.why
        == "the strictest of 0.2 to 0.35 keeping at least 20 of its 60 segments (20 kept)"
    )


def test_a_window_too_few_of_whose_segments_run_one_way_takes_the_least_strict() -> None:
    ratios = [0.5] * (MIN_SEGMENTS - 1) + [0.05] * 30

    own, (choice,) = window_selection(_selection(), _scores(ratios))

    assert own.threshold == SELECTION_THRESHOLDS[0]
    assert choice.why == (
        f"the least strict: none of 0.2 to 0.35 keeps {MIN_SEGMENTS} of its 49 segments (19 kept)"
    )


def test_a_window_whose_ratios_are_not_known_keeps_the_presets() -> None:
    own, (choice,) = window_selection(_selection(), None)

    assert own == _selection()
    assert choice.value == f"{_selection().threshold:g}"

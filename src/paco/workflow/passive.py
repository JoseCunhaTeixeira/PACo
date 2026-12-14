"""A passive window's segment selection (step 4's design): its f-k selection's threshold, the
strictest of SELECTION_THRESHOLDS that still keeps MIN_SEGMENTS of its segments, from their f-k
ratios as its image at the line's length measured them (the selection sigpipe saved there). Its
segments are the line's (windows.sized_slicing: every window is the line's length)."""

from sigpipe.objects.records.selection import Selection
from sigpipe.pipelines.steps.records import SelectionFK

from paco.workflow.record import Choice

# The thresholds a passive window's f-k selection may take, the least strict first, and the
# segments it keeps at least. On ge_passive_p1's tuning recordings, at 7 to 13 receivers, the
# strictest keeping 20 read clean at as many xmids as 0.3 everywhere (0.38 against 0.37); on its
# check recordings, whose segments run one way less often, at more (0.37 against 0.33, 0.32 at
# 0.25) with the halves agreeing more (0.90 against 0.79 and 0.87): fewer segments than that
# leave their stack noisy (step 4's probes).
SELECTION_THRESHOLDS = (0.2, 0.25, 0.3, 0.35)
MIN_SEGMENTS = 20


def window_selection(
    selection: SelectionFK, scores: Selection | None
) -> tuple[SelectionFK, tuple[Choice, ...]]:
    """`selection` at a window's own threshold, and the choice made: the strictest of
    SELECTION_THRESHOLDS keeping at least MIN_SEGMENTS of its segments, their f-k ratios `scores`
    (as its image at the line's length measured them), else the least strict; as it is where they
    are not known."""
    if scores is None:
        why = "the preset's, as its segments' f-k ratios are not known"
        return selection, (
            Choice(setting="SelectionFK.threshold", value=f"{selection.threshold:g}", why=why),
        )
    sizes = [abs(ratio) for ratio in scores.ratios]

    def kept(threshold: float) -> int:
        return sum(size > threshold for size in sizes)

    enough = [one for one in SELECTION_THRESHOLDS if kept(one) >= MIN_SEGMENTS]
    threshold = enough[-1] if enough else SELECTION_THRESHOLDS[0]
    low, high = SELECTION_THRESHOLDS[0], SELECTION_THRESHOLDS[-1]
    why = (
        f"the strictest of {low:g} to {high:g} keeping at least {MIN_SEGMENTS} of its "
        f"{len(sizes)} segments ({kept(threshold)} kept)"
        if enough
        else f"the least strict: none of {low:g} to {high:g} keeps {MIN_SEGMENTS} of its "
        f"{len(sizes)} segments ({kept(threshold)} kept)"
    )
    return selection.replace(threshold=threshold), (
        Choice(setting="SelectionFK.threshold", value=f"{threshold:g}", why=why),
    )

"""G4, the check of the curves over the whole line: each curve G3 did not reject against its
neighbours on either side (velocity by wavelength), an isolated outlier (off neighbours that agree
with each other, fitting no side) told from a change shared with one side (geology), and the
coverage. The comparisons are sigpipe's (algorithms.measures.line); G4 judges them."""

from collections.abc import Sequence

import numpy as np
from pydantic import Field
from scipy.stats import rankdata
from sigpipe.algorithms.measures.line import Series, neighbourhoods, spread
from sigpipe.objects.measures.report import Measure
from sigpipe.objects.model import Model

from paco.workflow.gates import LINE, Flag, GateResult, Keep, Kept, line_step, stretches

GATE = "G4"


class ProfileThresholds(Model):
    """G4's limits."""

    neighbour_count: int = Field(
        default=4, ge=2, description="Curves compared with: half of them on each side of the xmid."
    )
    max_misfit: float = Field(
        default=0.15,
        gt=0,
        description="Median relative misfit to a side's median curve, over the shared "
        "wavelengths, at most: beyond it the curve is off that side. The side's own curves must "
        "agree within half of it to count.",
    )
    min_shared_point_count: int = Field(
        default=3, ge=1, description="Wavelengths shared with a side's median, to compare at all."
    )
    max_gap_in_line_steps: float = Field(
        default=3.0,
        gt=0,
        description="Neighbours are the windows within this many of the line's steps: windows "
        "far apart, across a gap, are not neighbours.",
    )
    max_depth_spread: float = Field(
        default=0.5,
        gt=0,
        description="MAD over median of the curves' longest wavelength along the line, at most: "
        "beyond it the depths of investigation are not comparable.",
    )


def judge_profile(
    curves: Sequence[Series],
    thresholds: ProfileThresholds,
    without: Sequence[float] = (),
) -> tuple[GateResult, ...]:
    """G4's verdicts: one per curve (pass; retry when the curve is off agreeing neighbours and
    fits no side, for a lasso to pick again; a change shared with one side kept), then one for the
    line (its coverage), unit LINE. `without`: the xmids without a curve, for the coverage."""
    ordered = sorted(curves, key=lambda curve: curve.xmid_m)
    per_side = max(1, thresholds.neighbour_count // 2)
    step_m = line_step([*(one.xmid_m for one in ordered), *without])
    found = neighbourhoods(
        ordered,
        thresholds.neighbour_count,
        thresholds.max_misfit,
        thresholds.min_shared_point_count,
        max_distance_m=thresholds.max_gap_in_line_steps * step_m if step_m > 0 else None,
    )
    results: list[GateResult] = []
    for curve, near in zip(ordered, found, strict=True):
        worst = near.worst
        measures = (
            Measure(
                name="neighbour_misfit",
                kind="fraction",
                value=None if np.isnan(worst) else round(worst, 3),
                threshold=thresholds.max_misfit,
                bound="max",
                passed=near.standing != "outlier",
                unit="",
                of="neighbours",
                over=f"{per_side} curves a side at most, within "
                f"{thresholds.max_gap_in_line_steps:g} line steps: on the wavelengths they "
                "share, the median relative difference to a side's median, the worst side",
            ),
            Measure(
                name="sides_compared",
                kind="number",
                value=len(near.compared),
                threshold=1,
                bound="min",
                passed=bool(near.compared),
                unit="",
                of="neighbours",
                over=f"its {len(near.sides)} sides: those whose curves agree with each other",
            ),
        )
        flags: list[Flag] = []
        if near.standing == "outlier":
            flags.append(
                Flag(
                    name="outlier",
                    message=f"The curve is {100 * worst:.0f} % off its neighbours, which agree "
                    f"with each other, {near.where}: a lasso picks it again.",
                    stage="picking",
                    action=Keep(note="off its neighbours: a lasso picks it again"),
                )
            )
        elif near.standing == "shared_change":
            flags.append(
                Flag(
                    name="shared_change",
                    message=f"The curve is {100 * near.off[0].misfit:.0f} % off the neighbours "
                    "on one side and fits the other: a change in the ground, kept.",
                    stage="picking",
                    action=Keep(note="a change shared with one side is geology"),
                )
            )
        elif near.standing == "no_neighbours":
            flags.append(
                Flag(
                    name="no_neighbours",
                    message="The curve fits neither side of its neighbours, and neither side "
                    f"holds {per_side} curves that agree with each other over "
                    f"{thresholds.min_shared_point_count} shared wavelengths: nothing to judge "
                    "it against.",
                    stage="picking",
                    action=Keep(note="no agreeing neighbours to compare with"),
                )
            )
        results.append(
            GateResult(
                gate=GATE,
                unit=curve.unit,
                # An outlier waits for a lasso: no automatic pick is made again.
                verdict="retry" if near.standing == "outlier" else "pass",
                measures=measures,
                flags=tuple(flags),
                kept=Kept(
                    wavelength_band_m=(float(curve.coordinates[0]), float(curve.coordinates[-1])),
                    point_count=int(curve.coordinates.size),
                ),
            )
        )
    return (*results, _line_result(ordered, without, thresholds))


def _line_result(
    curves: Sequence[Series], without: Sequence[float], thresholds: ProfileThresholds
) -> GateResult:
    """Coverage: the xmids without a curve, and how comparable the depths of investigation are
    along the line (the spread of the curves' longest wavelengths); and where velocity falls with
    wavelength along the line (said once, kept)."""
    longest_m = [float(curve.coordinates[-1]) for curve in curves]
    depth_spread = spread(longest_m)
    inverse = [curve.xmid_m for curve in curves if _falls(curve)]
    windows = len(curves) + len(without)
    measures = (
        Measure(
            name="curves",
            kind="number",
            value=len(curves),
            threshold=1,
            bound="min",
            passed=len(curves) >= 1,
            unit="",
            of="line",
            over=f"the line's {windows} windows: a curve G3 did not reject, compared",
        ),
        Measure(
            name="without_curve",
            kind="number",
            value=len(without),
            passed=True,
            unit="",
            of="line",
            over=f"the line's {windows} windows",
        ),
        Measure(
            name="depth_spread",
            kind="number",
            value=round(depth_spread, 3),
            threshold=thresholds.max_depth_spread,
            bound="max",
            passed=depth_spread <= thresholds.max_depth_spread,
            unit="",
            of="line",
            over=f"the {len(curves)} curves' longest wavelengths: MAD over median",
        ),
        Measure(
            name="inverse_curves",
            kind="number",
            value=len(inverse),
            passed=True,
            unit="",
            of="line",
            over=f"the {len(curves)} curves: velocity falling with wavelength",
        ),
    )
    step_m = line_step([*(one.xmid_m for one in curves), *without])
    flags: list[Flag] = []
    if without:
        flags.append(
            Flag(
                name="gaps",
                message=f"No curve at {stretches(without, step_m)}: the section has gaps there.",
                stage="picking",
                action=Keep(note="the gaps stay in the report"),
            )
        )
    if depth_spread > thresholds.max_depth_spread:
        flags.append(
            Flag(
                name="uneven_depth",
                message=f"The longest wavelengths vary by {100 * depth_spread:.0f} % along the "
                "line: the depths of investigation are not comparable.",
                stage="picking",
                action=Keep(note="the models will not reach the same depth everywhere"),
            )
        )
    if len(inverse) >= 2:
        flags.append(
            Flag(
                name="inverse_trend",
                message=f"Velocity falls with wavelength on {len(inverse)} of {len(curves)} "
                f"curves, at {stretches(inverse, step_m)}: a stiff layer over a softer one "
                "there, if the picks are right.",
                stage="picking",
                action=Keep(note="an inverse trend can be geology"),
            )
        )
    return GateResult(
        gate=GATE,
        unit=LINE,
        verdict="pass" if curves else "reject",
        measures=measures,
        flags=tuple(flags),
        kept=Kept(point_count=len(longest_m)),
    )


def _falls(curve: Series) -> bool:
    """Whether velocity falls with wavelength along the curve (a negative rank correlation, as
    G3's trend)."""
    if curve.coordinates.size < 3 or np.ptp(curve.coordinates) == 0 or np.ptp(curve.values) == 0:
        return False
    return float(np.corrcoef(rankdata(curve.coordinates), rankdata(curve.values))[0, 1]) < 0

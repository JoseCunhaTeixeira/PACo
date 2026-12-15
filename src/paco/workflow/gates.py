"""What every gate says, in one language: a verdict per unit (a record, a window, the line), its
measures with their limits (sigpipe's), the flags raised, and for each flag the stage at fault and
a change applied as it is; what the result keeps of the data. A change of settings is flat, as the
workflow's settings are ("<holder>.<field>": value, paco.workflow.settings)."""

from collections.abc import Iterable, Sequence
from itertools import pairwise
from typing import Annotated, Literal

from pydantic import Field
from sigpipe.objects.measures.report import Measure
from sigpipe.objects.model import Model

type Verdict = Literal["pass", "retry", "reject"]
# The stages, in the order of PAC's page: the records', the images', the picks'.
type Stage = Literal["preprocessing", "phase_shift", "picking"]
# The unit of a result on the whole line.
LINE = "line"


class Override(Model):
    """Change the settings of a stage: `settings`, flat, ready to apply."""

    kind: Literal["override"] = "override"
    stage: Stage
    settings: dict[str, float | None]


class ExcludeTraces(Model):
    """Leave traces out of the windows: a record's, or every record's (`record` LINE)."""

    kind: Literal["exclude_traces"] = "exclude_traces"
    record: str  # the record's file name
    traces: tuple[int, ...]  # receiver indices, from 0


class ExcludeRecord(Model):
    """Leave the record out of the windows that use it."""

    kind: Literal["exclude_record"] = "exclude_record"
    record: str


class Reject(Model):
    """A legitimate end state, with its reason."""

    kind: Literal["reject"] = "reject"
    reason: str


class Keep(Model):
    """Nothing to change: the flag is information (an inverse trend is geology, not a fault)."""

    kind: Literal["keep"] = "keep"
    note: str


# What a gate can advise.
type Action = Annotated[
    Override | ExcludeTraces | ExcludeRecord | Reject | Keep, Field(discriminator="kind")
]


class Flag(Model):
    """A problem a gate found, with the stage most likely at fault and what to do."""

    name: str  # ridge_at_vmax
    message: str  # one sentence
    stage: Stage  # most likely at fault: this gate's stage, or an earlier one
    action: Action
    fixable: bool = True  # False: no setting improves it (a dead geophone, a shifted trigger)


class Kept(Model):
    """What a result keeps of the data."""

    band_hz: tuple[float, float] | None = None
    wavelength_band_m: tuple[float, float] | None = None
    point_count: int | None = None
    trace_count: int | None = None


class GateResult(Model):
    """A gate's verdict on one unit: a record (G1), a window (G2, G3), or the line (G1, G4)."""

    gate: str  # G1 to G4
    unit: str  # the record's file name, the window's folder xmid_<x>, or LINE
    verdict: Verdict
    measures: tuple[Measure, ...] = ()
    flags: tuple[Flag, ...] = ()
    kept: Kept = Kept()


def acting(flags: Sequence[Flag]) -> list[Flag]:
    """The flags that ask something: a kept flag is information, which never changes a verdict."""
    return [flag for flag in flags if not isinstance(flag.action, Keep)]


def verdict_of(flags: Sequence[Flag]) -> Verdict:
    """A window's verdict from its flags (G2's, G3's): a pass when none acts, a reject when one
    no change fixes acts, else a retry."""
    acted = acting(flags)
    if not acted:
        return "pass"
    return "reject" if any(not flag.fixable for flag in acted) else "retry"


# Two xmids further apart than this many of the line's steps are not consecutive: xmids named to 2
# decimals can sit 0.24 and 0.26 m apart on a line of 0.25 m.
STRETCH_MARGIN = 1.5


def line_step(xmids_m: Iterable[float]) -> float:
    """The smallest gap between distinct `xmids_m`: the line's spacing of windows (0 for fewer than
    two)."""
    values = sorted(set(xmids_m))
    return min((b - a for a, b in pairwise(values)), default=0.0)


def stretches(xmids_m: Iterable[float], step_m: float | None = None) -> str:
    """Runs of consecutive xmids, as 'xmid 12.00-18.00 (7), 21.00 (1)'. `step_m`: the line's
    spacing of windows (by default, the smallest gap between `xmids_m`)."""
    values = sorted(set(xmids_m))
    if not values:
        return "no xmid"
    if len(values) == 1:
        return f"xmid {values[0]:.2f} (1)"
    step_m = step_m or line_step(values)
    groups: list[list[float]] = [[values[0]]]
    for value in values[1:]:
        if value - groups[-1][-1] <= STRETCH_MARGIN * step_m:
            groups[-1].append(value)
        else:
            groups.append([value])
    return "xmid " + ", ".join(
        f"{group[0]:.2f}-{group[-1]:.2f} ({len(group)})"
        if len(group) > 1
        else f"{group[0]:.2f} (1)"
        for group in groups
    )

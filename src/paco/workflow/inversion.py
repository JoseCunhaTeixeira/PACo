"""Each window's mode 0 inverted (step 7), as PAC's Seismic inversion page inverts it (sigpipe's
invert_line): the data choosing the layers (FreeLayers), each window's bounds from its own curve
(sigpipe's resolve_free_layers: its Vs from its slowest and fastest picks, its interfaces from its
shortest and longest wavelengths), sigpipe's sampling. A window whose chains did not converge (its
report says so) is inverted once more with RETRY_FACTOR times the iterations, the cheapest fix (the
old G5's). Each window's choices say its bounds and its sampling as its chains ran them, and
why.

The petrophysical inversion runs when the user asks for it, not in the workflow's run: its Silex
model the one covering the most windows' mode 0 (covering_silex_model)."""

import threading
from collections.abc import Iterable, Sequence
from pathlib import Path

from sigpipe.applications.line.inversion import invert_line, load_model_report, load_result
from sigpipe.applications.line.manifest import InversionOutcome
from sigpipe.applications.line.petro import silex_model_coverage
from sigpipe.objects.inversion.inversion import (
    FASTEST_PICK_FACTOR,
    LONGEST_WAVELENGTH_DIVISOR,
    SHORTEST_WAVELENGTH_DIVISOR,
    SLOWEST_PICK_FRACTION,
    FreeLayers,
    Sampling,
)
from sigpipe.objects.inversion.silex import SilexCard

from paco.workflow.record import Choice, Failure

# The modes inverted: mode 0 alone, as the workflow picks it (step 6).
MODES = frozenset({0})
# The layers the data choose, each bound left out found from the window's curve, Vp/Vs sigpipe's
# 1.77 (mode 0's fit barely tells one ratio from another); sigpipe's sampling. All sigpipe's
# defaults: on the tuning lines, the chains of 466 of 478 windows converged, the other 12 (thin
# layers: too few independent samples) with RETRY_FACTOR times the iterations.
PRIOR = FreeLayers()
SAMPLING = Sampling()
# A window whose chains did not converge is inverted once more with this many times the iterations.
RETRY_FACTOR = 2


def invert_windows(
    run_folder: Path,
    units: Sequence[str],
    workers: int,
    stop: threading.Event | None = None,
) -> tuple[dict[str, tuple[Choice, ...]], tuple[Failure, ...]]:
    """The mode 0 of each window folder of `units` in `run_folder` inverted on `workers`
    processes (the module says how): each inverted window's choices, by folder, and the windows
    that failed. Stopped once `stop` is set, as sigpipe's invert_line: the windows finished
    keep their inversion."""
    first = _invert(run_folder, units, SAMPLING, workers, stop)
    unconverged = [
        outcome.unit
        for outcome in first
        if _succeeded(outcome) and _converged(run_folder / outcome.unit) is False
    ]
    longer = SAMPLING.replace(iteration_count=RETRY_FACTOR * SAMPLING.iteration_count)
    retried = (
        {
            outcome.unit: outcome
            for outcome in _invert(run_folder, unconverged, longer, workers, stop)
        }
        if unconverged
        else {}
    )
    choices: dict[str, tuple[Choice, ...]] = {}
    failures: list[Failure] = []
    for outcome in first:
        if not _succeeded(outcome):
            failures.append(Failure(where=outcome.unit, error=_error(outcome)))
            continue
        again = retried.get(outcome.unit)
        if again is not None and not _succeeded(again):  # its first inversion kept
            failures.append(Failure(where=outcome.unit, error=f"inverted again: {_error(again)}"))
        choices[outcome.unit] = _choices(
            run_folder / outcome.unit, again is not None and _succeeded(again)
        )
    return choices, tuple(failures)


def covering_silex_model(run_folder: Path, cards: Iterable[SilexCard]) -> SilexCard | None:
    """Of the Silex models of `cards`, the one whose trained range covers the mode 0 of the most
    windows of `run_folder` (sigpipe's silex_model_coverage), the first of those covering as
    many; None when none covers any."""
    chosen, most = None, 0
    for card in cards:
        covered = sum(not gaps for gaps in silex_model_coverage(run_folder, card).values())
        if covered > most:
            chosen, most = card, covered
    return chosen


def _invert(
    run_folder: Path,
    units: Sequence[str],
    sampling: Sampling,
    workers: int,
    stop: threading.Event | None,
) -> tuple[InversionOutcome, ...]:
    return invert_line(run_folder, units, PRIOR, sampling, MODES, workers, stop=stop)


def _succeeded(outcome: InversionOutcome) -> bool:
    return outcome.duration_s is not None


def _error(outcome: InversionOutcome) -> str:
    return f"{outcome.error_type}: {outcome.message}"


def _converged(folder: Path) -> bool | None:
    """Whether the chains of the window in `folder` converged, as its report says; None without
    one (sigpipe could not measure its inversion)."""
    report = load_model_report(folder)
    return None if report is None else report.converged


def _choices(folder: Path, retried: bool) -> tuple[Choice, ...]:
    """A window's inversion choices: its bounds, as its chains ran them, and its sampling."""
    result = load_result(folder)
    assert result is not None  # inverted: invert_line succeeded
    prior = result.prior
    assert isinstance(prior, FreeLayers)  # the workflow's layering
    bounds = (
        f"from its mode 0: Vs from {SLOWEST_PICK_FRACTION:g} times its slowest pick to "
        f"{FASTEST_PICK_FACTOR:g} times its fastest, interfaces from its shortest wavelength over "
        f"{SHORTEST_WAVELENGTH_DIVISOR} to its longest over {LONGEST_WAVELENGTH_DIVISOR}"
    )
    iterations = result.sampling.iteration_count
    verdict = {
        True: "its chains converged",
        False: "its chains did not converge",
        None: "its chains not measured",
    }[_converged(folder)]
    why = (
        f"sigpipe's iterations did not converge: {RETRY_FACTOR} times as many; {verdict}"
        if retried
        else f"sigpipe's sampling; {verdict}"
    )
    return (
        Choice(
            setting="prior.min_shear_velocity_m_per_s",
            value=f"{prior.min_shear_velocity_m_per_s:g}",
            why=bounds,
        ),
        Choice(
            setting="prior.max_shear_velocity_m_per_s",
            value=f"{prior.max_shear_velocity_m_per_s:g}",
            why=bounds,
        ),
        Choice(setting="prior.min_depth_m", value=f"{prior.min_depth_m:g}", why=bounds),
        Choice(setting="prior.max_depth_m", value=f"{prior.max_depth_m:g}", why=bounds),
        Choice(setting="sampling.iteration_count", value=f"{iterations:_}", why=why),
    )

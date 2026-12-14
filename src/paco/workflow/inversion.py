"""Each window's mode 0 inverted (step 7), as PAC's Seismic inversion page inverts it (sigpipe's
invert_line): the data choosing the layers (FreeLayers), each window's bounds from its own curve
(sigpipe's resolve_free_layers: its Vs from its slowest and fastest picks, its interfaces from its
shortest and longest wavelengths), sigpipe's sampling. A window whose chains did not converge (its
report says so) is inverted once more with RETRY_FACTOR times the iterations, the cheapest fix (the
old G5's). Each window's choices say its bounds and its sampling as its chains ran them, and
why. A bound or iterations the user gave are every window's.

The petrophysical inversion runs when the user asks for it, not in the workflow's run: its Silex
model the one covering the most windows' mode 0 (covering_silex_model)."""

import threading
from collections.abc import Iterable, Sequence
from pathlib import Path

from sigpipe.applications.line.inversion import (
    OnWindow,
    invert_line,
    load_model_report,
    load_result,
)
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
from sigpipe.running.tasks import ProgressCallback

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
# The bounds of a window's layers, each found from its curve where the prior leaves it None, and
# how (sigpipe's resolve_free_layers).
BOUNDS = {
    "min_shear_velocity_m_per_s": f"{SLOWEST_PICK_FRACTION:g} times its slowest mode 0 pick",
    "max_shear_velocity_m_per_s": f"{FASTEST_PICK_FACTOR:g} times its fastest mode 0 pick",
    "min_depth_m": f"its shortest wavelength divided by {SHORTEST_WAVELENGTH_DIVISOR}",
    "max_depth_m": f"its longest wavelength divided by {LONGEST_WAVELENGTH_DIVISOR}",
}


def invert_windows(
    run_folder: Path,
    units: Sequence[str],
    workers: int,
    stop: threading.Event | None = None,
    prior: FreeLayers = PRIOR,
    sampling: Sampling = SAMPLING,
    retry: bool = True,
    on_progress: ProgressCallback | None = None,
) -> tuple[dict[str, tuple[Choice, ...]], tuple[Failure, ...]]:
    """The mode 0 of each window folder of `units` in `run_folder` inverted on `workers`
    processes (the module says how), with `prior` (each bound it leaves None found from the
    window's curve) and `sampling`: each inverted window's choices, by folder, and the windows
    that failed. `retry` False (the iterations the user's), none is inverted again, nor are its
    iterations said as a choice. `on_progress` is told the inversions done, of those to do, as each
    finishes: each window once, and again where its chains did not converge. Stopped once `stop`
    is set, as sigpipe's invert_line: the windows finished keep their inversion."""

    def told(before: int) -> OnWindow | None:
        """`on_progress` told an inversion done, `before` done ahead of this pass."""
        if (tell := on_progress) is None:
            return None
        return lambda done, total, _: tell(before + done, before + total)

    first = _invert(run_folder, units, prior, sampling, workers, stop, told(0))
    unconverged = [
        outcome.unit
        for outcome in first
        if retry and _succeeded(outcome) and _converged(run_folder / outcome.unit) is False
    ]
    longer = sampling.replace(iteration_count=RETRY_FACTOR * sampling.iteration_count)
    retried = (
        {
            outcome.unit: outcome
            for outcome in _invert(
                run_folder, unconverged, prior, longer, workers, stop, told(len(units))
            )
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
            run_folder / outcome.unit, prior, again is not None and _succeeded(again), retry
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
    prior: FreeLayers,
    sampling: Sampling,
    workers: int,
    stop: threading.Event | None,
    on_window: OnWindow | None,
) -> tuple[InversionOutcome, ...]:
    return invert_line(
        run_folder, units, prior, sampling, MODES, workers, on_window=on_window, stop=stop
    )


def _succeeded(outcome: InversionOutcome) -> bool:
    return outcome.duration_s is not None


def _error(outcome: InversionOutcome) -> str:
    return f"{outcome.error_type}: {outcome.message}"


def _converged(folder: Path) -> bool | None:
    """Whether the chains of the window in `folder` converged, as its report says; None without
    one (sigpipe could not measure its inversion)."""
    report = load_model_report(folder)
    return None if report is None else report.converged


def _choices(
    folder: Path, prior: FreeLayers, retried: bool, iterations_chosen: bool
) -> tuple[Choice, ...]:
    """A window's inversion choices: the bounds its curve gave (those `prior`, the one it was
    inverted with, leaves None), as its chains ran them, each with how (BOUNDS), and its
    iterations where the workflow chose them (`iterations_chosen`)."""
    result = load_result(folder)
    assert result is not None  # inverted: invert_line succeeded
    ran = result.prior
    assert isinstance(ran, FreeLayers)  # the workflow's layering
    found = tuple(
        Choice(setting=f"prior.{name}", value=f"{getattr(ran, name):g}", why=why)
        for name, why in BOUNDS.items()
        if getattr(prior, name) is None
    )
    if not iterations_chosen:
        return found
    iterations = result.sampling.iteration_count
    verdict = {
        True: "its chains converged",
        False: "its chains did not converge",
        None: "its chains not measured",
    }[_converged(folder)]
    why = (
        f"{RETRY_FACTOR} times the default, which did not converge: {verdict}"
        if retried
        else f"the default: {verdict}"
    )
    return (*found, Choice(setting="sampling.iteration_count", value=f"{iterations:_}", why=why))

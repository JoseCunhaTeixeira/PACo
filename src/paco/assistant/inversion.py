"""Each window's mode 0 inverted (step 7), as PAC's Seismic inversion page inverts it (sigpipe's
invert_line): the data choosing the layers (FreeLayers), each window's bounds from its own curve
(sigpipe's resolve_free_layers: its Vs from its slowest and fastest picks, its interfaces from its
shortest and longest wavelengths), sigpipe's sampling. Each model is then checked as the
original's G5 checked it (checks/models.py) and inverted again as its checks ask, within their
bounds, those asking the same settings together; then the models along the line, as G6
(checks/line.py). Each window's choices say its bounds and its sampling as its chains ran them,
and why. A bound or iterations the user gave are every window's, and no re-inversion changes them.

The petrophysical inversion runs when the user asks for it, not with the seismic one: its Silex
model the one covering the most windows' mode 0 (covering_silex_model)."""

import threading
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path
from typing import cast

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
from sigpipe.running.tasks import Stopped

from paco.assistant.checks.curves import verdict_of
from paco.assistant.checks.line import check_line_models
from paco.assistant.checks.models import (
    LONGER_RUN_FACTOR,
    MODEL_RETRIES,
    judge_model,
)
from paco.assistant.checks.retries import allowed, merged
from paco.assistant.record import Choice, Failure, Mark, Retry, WindowCheck
from paco.assistant.settings import PRIOR, SAMPLING

# The modes inverted: mode 0 alone, as the assistant picks it.
MODES = frozenset({0})
# The bounds of a window's layers, each found from its curve where the prior leaves it None, and
# how (sigpipe's resolve_free_layers).
BOUNDS = {
    "min_shear_velocity_m_per_s": f"{SLOWEST_PICK_FRACTION:g} times its slowest mode 0 pick",
    "max_shear_velocity_m_per_s": f"{FASTEST_PICK_FACTOR:g} times its fastest mode 0 pick",
    "min_depth_m": f"its shortest wavelength divided by {SHORTEST_WAVELENGTH_DIVISOR}",
    "max_depth_m": f"its longest wavelength divided by {LONGEST_WAVELENGTH_DIVISOR}",
}
# The settings a re-inversion may change beside the Vs bounds: the iterations, the layers allowed.
ITERATIONS = "sampling.iteration_count"
LAYERS = "prior.max_layer_count"


# What invert_windows returns: each inverted window's choices and check, by folder, and the
# windows that failed.
type Inverted = tuple[dict[str, tuple[Choice, ...]], dict[str, WindowCheck], tuple[Failure, ...]]


def invert_windows(
    run_folder: Path,
    units: Sequence[str],
    workers: int,
    stop: threading.Event | None = None,
    prior: FreeLayers = PRIOR,
    sampling: Sampling = SAMPLING,
    given: frozenset[str] = frozenset(),
    on_progress: Callable[[str], None] | None = None,
) -> Inverted:
    """The mode 0 of each window folder of `units` in `run_folder` inverted on `workers`
    processes (the module says how), with `prior` (each bound it leaves None found from the
    window's curve) and `sampling`; each model checked (judge_model) and inverted again while its
    checks ask re-inversions allowed (retries.allowed: MODEL_RETRIES a window; none changing a
    setting in `given`, the user's, held back and marked), the windows asking the same settings
    inverted together; then the models compared along the line (check_line_models). Each
    inverted window's choices and check, by folder, and the windows that failed (a re-inversion
    failing, its window keeps the inversion before). `on_progress` is told where they stand as
    each finishes, of its pass's: the windows inverted, then, a pass each, those inverted again as
    their checks ask. Once `stop` is set, as sigpipe's invert_line, the windows finished keep
    their inversion: those inverted, judged, and Stopped raised with what would be returned of
    them (Inverted), without the line's checks."""
    done: dict[str, tuple[Retry, ...]] = {}
    checks: dict[str, WindowCheck] = {}
    failures: list[Failure] = []
    asked: dict[str, tuple[Retry, ...]] = dict.fromkeys(units, ())
    stage = "inverting the windows for Vs"
    halted = False
    while asked and not halted:
        this_pass, asked = asked, {}
        finished = 0  # of this pass
        groups: dict[tuple[tuple[str, float], ...], list[str]] = {}
        for unit, retries in this_pass.items():
            groups.setdefault(tuple(sorted(merged(retries).items())), []).append(unit)
        for settings, group in groups.items():
            try:
                outcomes = invert_line(
                    run_folder,
                    group,
                    *_with(prior, sampling, dict(settings)),
                    MODES,
                    workers,
                    on_window=_told(on_progress, stage, finished, len(this_pass)),
                    stop=stop,
                )
            except Stopped as stopped:
                outcomes, halted = cast(tuple[InversionOutcome, ...], stopped.kept), True
            finished += len(group)
            for outcome in outcomes:
                unit = outcome.unit
                if outcome.duration_s is None:
                    again = "inverted again: " if unit in checks else ""
                    error = f"{again}{outcome.error_type}: {outcome.message}"
                    failures.append(Failure(where=unit, error=error))
                    continue
                done[unit] = this_pass[unit]
                checks[unit], attempt = _checked(run_folder / unit, given, done[unit])
                if attempt is not None:
                    asked[unit] = (*done[unit], attempt)
            if halted:
                break
        stage = "inverting again the windows the checks ask"
    if not halted:
        compared = [unit for unit, check in checks.items() if check.verdict != "refused"]
        for unit, marks in check_line_models(run_folder, compared).items():
            check = checks[unit]
            checks[unit] = check.replace(
                verdict=verdict_of((*check.marks, *marks)), marks=(*check.marks, *marks)
            )
    choices = {unit: _choices(run_folder / unit, prior, given, done[unit]) for unit in checks}
    order = {unit: index for index, unit in enumerate(units)}
    inverted = choices, checks, tuple(sorted(failures, key=lambda failure: order[failure.where]))
    if halted:
        raise Stopped(inverted)
    return inverted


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


def _checked(
    folder: Path, given: frozenset[str], done: tuple[Retry, ...]
) -> tuple[WindowCheck, Retry | None]:
    """The model in window folder `folder` judged (judge_model), its re-inversions `done`
    counted: its check, and the next re-inversion, those its judgement asks allowed together;
    None where none is (a refusal ends it, as G5's rejection did). A re-inversion changing a
    setting in `given` is held back and marked."""
    report = load_model_report(folder)
    result = load_result(folder)
    assert result is not None and isinstance(result.prior, FreeLayers)  # inverted here
    if report is None:
        mark = Mark(check="not_measured", said="Its inversion could not be measured.")
        return WindowCheck(verdict="marked", marks=(mark,), retries=done), None
    longer_runs = sum("not_converged" in retry.checks for retry in done)
    judgement = judge_model(report, result.prior, result.sampling, longer_runs)
    answers = [
        (
            retry,
            allowed(
                retry,
                done,
                given,
                MODEL_RETRIES,
                MODEL_RETRIES,
                _ran_with(result.prior, result.sampling, retry.settings),
            ),
        )
        for retry in judgement.retries
    ]
    tried = [retry for retry, answer in answers if answer == "try"]
    held = [_held_back(retry, given) for retry, answer in answers if answer == "given"]
    marks = (*judgement.marks, *held)
    check = WindowCheck(verdict=verdict_of(marks), marks=marks, retries=done)
    if not tried or any(mark.refuses for mark in judgement.marks):
        return check, None
    checks = tuple(check for retry in tried for check in retry.checks)
    return check, Retry(checks=checks, settings=merged(tried))


def _with(
    prior: FreeLayers, sampling: Sampling, settings: Mapping[str, float]
) -> tuple[FreeLayers, Sampling]:
    """`prior` and `sampling` with `settings` (prior.* and sampling.*, with_settings' names)."""
    priors = {
        name.removeprefix("prior."): value
        for name, value in settings.items()
        if name.startswith("prior.")
    }
    samplings = {
        name.removeprefix("sampling."): value
        for name, value in settings.items()
        if name.startswith("sampling.")
    }
    return prior.replace(**priors), sampling.replace(**samplings)


def _ran_with(
    prior: FreeLayers, sampling: Sampling, settings: Iterable[str]
) -> dict[str, float | None]:
    """The values `prior` and `sampling`, as a window's chains ran them, hold of `settings`."""
    held = {"prior": prior, "sampling": sampling}
    return {name: getattr(held[name.split(".", 1)[0]], name.split(".", 1)[1]) for name in settings}


def _held_back(retry: Retry, given: frozenset[str]) -> Mark:
    """The mark of `retry`, held back: it changes settings the user gave (`given`)."""
    names = ", ".join(name for name in retry.settings if name in given)
    return Mark(check="held_back", said=f"Its re-inversion would change your {names}: not tried.")


def _told(
    on_progress: Callable[[str], None] | None, stage: str, before: int, total: int
) -> OnWindow | None:
    """`on_progress` told an inversion of `stage` done, `before` done ahead of this call, of
    `total`."""
    if (tell := on_progress) is None:
        return None
    return lambda done, _, __: tell(f"{stage}: {before + done} of {total}")


def _choices(
    folder: Path, prior: FreeLayers, given: frozenset[str], done: Sequence[Retry]
) -> tuple[Choice, ...]:
    """A window's inversion choices: the bounds its curve gave (those `prior`, the user's, leaves
    None), as its chains ran them, each with how (BOUNDS), or as its re-inversions moved them (a
    check's); the layers allowed where they moved them; its iterations, but where the user gave
    them (`given`)."""
    result = load_result(folder)
    assert result is not None and isinstance(result.prior, FreeLayers)  # inverted here
    ran = result.prior
    moved = merged(done)
    found: list[Choice] = []
    for name, why in BOUNDS.items():
        setting = f"prior.{name}"
        if getattr(prior, name) is not None:
            continue
        value = f"{getattr(ran, name):g}"
        if setting in moved:
            widened = f"{why}, widened: its posterior piled at it"
            found.append(Choice(setting=setting, value=value, why=widened, origin="check"))
        else:
            found.append(Choice(setting=setting, value=value, why=why))
    if LAYERS in moved:
        why = "its models piled at the most layers allowed"
        found.append(
            Choice(setting=LAYERS, value=f"{ran.max_layer_count}", why=why, origin="check")
        )
    if ITERATIONS in given:
        return tuple(found)
    longer = sum("not_converged" in retry.checks for retry in done)
    report = load_model_report(folder)
    verdict = {
        True: "its chains converged",
        False: "its chains did not converge",
        None: "its chains not measured",
    }[None if report is None else report.converged]
    iterations = f"{result.sampling.iteration_count:_}"
    if not longer:
        return (*found, Choice(setting=ITERATIONS, value=iterations, why=f"the default: {verdict}"))
    why = f"{LONGER_RUN_FACTOR**longer} times the default, which did not converge: {verdict}"
    return (*found, Choice(setting=ITERATIONS, value=iterations, why=why, origin="check"))

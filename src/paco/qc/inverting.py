"""S4 on a judged run, the QC way (docs/qc_workflow.md): the windows whose curve G3 and G4 did
not reject, each inverted with bounds derived from its own curve (the checks before S4) and the
values given, every window's chains sharing the worker processes; G5 on each model and its
retries (sampling longer, a bound widened, a layer more or fewer), then G6 over the line and
its own (a non-unique model inverted again), within the budgets; every attempt in the QC log,
and the report written. What invert runs as a background job, whose record (inversion.json)
job_status reads."""

import hashlib
import logging
import math
import traceback
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import Future
from dataclasses import dataclass
from datetime import UTC, datetime
from functools import partial
from itertools import pairwise
from pathlib import Path
from typing import Any, NamedTuple, cast

import numpy as np
from pydantic import ValidationError
from sigpipe.algorithms.inversion.measuring import InversionMeasures, report_depths
from sigpipe.algorithms.inversion.priors import (
    FIXED_KEYS,
    MIN_LAYERS,
    THICKNESS_STEP_SHARE,
    Derived,
    InversionError,
    broadcast_layers,
    checkable,
    derive_inversion,
)
from sigpipe.algorithms.inversion.rayleigh.seismic.mcmc import Ran
from sigpipe.algorithms.inversion.rayleigh.seismic.parameters import InversionParameters
from sigpipe.algorithms.picking.dispersion.curve import longest_reached_wavelength
from sigpipe.base import DispersionCurve
from sigpipe.base.dispersion_curve import Mode
from sigpipe.dataio.dispersion.picks import CURVES_FILE, load_curves
from sigpipe.dataio.inversion.line import save_comparison, save_section, save_sections_file
from sigpipe.dataio.inversion.measuring import measure_inversion
from sigpipe.dataio.inversion.summary import save_line_summary
from sigpipe.dataio.inversion.window import M0, WindowSampling, finish_window, window_sampling
from sigpipe.dataio.run import RunError, RunManifest, find_run, load_manifest, window_length
from sigpipe.dataio.run.writing import RunBusy, run_lock, write_atomic
from sigpipe.runs import start_worker
from sigpipe.runs.scheduling import Scheduler, Split
from sigpipe.runs.stopping import Stopped, commit, staging, undo
from sigpipe.workers import one_thread_each

from paco import stopping
from paco.inversion import (
    InversionRecord,
    JobProgress,
    WindowInversion,
    new_job_id,
    read_record,
    window_result,
    write_record,
)
from paco.qc.attempts import invalidate, restore, set_aside
from paco.qc.budgets import refused, was_refused
from paco.qc.config import QCConfig, read_qc_config, run_qc_config
from paco.qc.g5_model import ModelThresholds, judge_model, significant
from paco.qc.g6_models import LINE, judge_model_profile
from paco.qc.given import locked
from paco.qc.judging import saved_m0
from paco.qc.lateral import Series
from paco.qc.log import (
    afresh,
    append_attempt,
    attempts_of,
    latest,
    read_attempts,
    record_result,
    starts_afresh,
)
from paco.qc.loops import RetryBudget, deep_merge, refusal, stage_changes
from paco.qc.models import Attempt, GateResult
from paco.qc.origin import run_work
from paco.qc.report import (
    build_report,
    changed_settings,
    summarize_report,
    write_report,
    xmid_of,
)
from paco.qc.state import read_report
from paco.settings import Settings

MEASURES_FILE = "SeismicInversion_Measures_0000.json"  # what G5 judged, and G6 compares
# How long a job waits for its run, held by another writer, before it fails.
JOB_WAIT_S = 60.0
ERROR_FILE = "inversion_error.log"

# Called with (windows done, windows in the batch, what the batch does: "inverted", or the
# retries of a gate's flag).
type ProgressCallback = Callable[[int, int, str], None]
# Called as each window's inversion ends, with what the job reports of it.
type OnWindow = Callable[[WindowInversion], None]

logger = logging.getLogger(__name__)


def submit_inversion(
    run_id: str,
    given: Mapping[str, Any] | None,
    settings: Settings,
    units: Sequence[str] | None = None,
    notes: Sequence[str] = (),
    ignored: Sequence[str] = (),
) -> InversionRecord:
    """Record a new inversion job of run `run_id`, queued, and return it: the windows whose
    curves the inversion takes (invertible), or `units` of them, with `given` (the inversion's
    parameters the user typed), `notes` (what was done before it) and `ignored` (the settings
    the call gave that the inversion could not take). Refuses a run without a curve to invert,
    values that cannot hold, and a run already being inverted."""
    run_folder = find_run(run_id, settings)
    ready = invertible(run_folder, load_manifest(run_id, settings))
    layers = run_qc_config(run_folder, settings.qc_config).priors.n_layers
    given = broadcast_layers(given or {}, layers)
    try:
        InversionParameters.model_validate(checkable(given, layers))
    except ValidationError as error:
        problems = "; ".join(str(problem["msg"]) for problem in error.errors())
        raise InversionError(f"The inversion's parameters do not hold: {problems}") from error
    previous = read_record(run_folder)
    if previous is not None and previous.state in ("queued", "running"):
        raise InversionError(
            f"Run '{run_id}' is already being inverted: job '{previous.job_id}' is "
            f"{previous.state}. Follow it with job_status."
        )
    record = InversionRecord(
        job_id=new_job_id(),
        run_id=run_id,
        given=given,
        state="queued",
        submitted_at=datetime.now(UTC),
        total=len(units) if units is not None else len(ready),
        notes=tuple(notes),
        ignored=tuple(ignored),
    )
    write_record(run_folder, record)
    return record


def run_inversion_job(
    record: InversionRecord,
    settings: Settings,
    on_progress: ProgressCallback | None = None,
    units: Sequence[str] | None = None,
    overrides: Mapping[str, Any] | None = None,
    triggered_by: str = "backtrack",
    replace_hand: bool = False,
) -> InversionRecord:
    """Run queued job `record` to its end: the first inversions (or, with `units`, those
    windows again with `overrides`, `triggered_by` the agent's backtrack or the user's ask), the
    gates' retries, each window recorded as it ends, then the gates' summary. The job fails when
    every window failed, or on any other failure. It holds the run while it writes it,
    waiting a while for another writer (the tool that submitted it, a page of PAC); one that
    keeps it fails the job, saying who."""
    run_folder = find_run(record.run_id, settings)
    try:
        with run_lock(run_folder, f"PACo (inversion job {record.job_id})", wait_s=JOB_WAIT_S):
            return _run_job(
                record, settings, on_progress, units, overrides, triggered_by, replace_hand
            )
    except RunBusy as busy:
        failed = record.model_copy(
            update={"state": "failed", "error": str(busy), "finished_at": datetime.now(UTC)}
        )
        write_record(run_folder, failed)
        return failed


def _run_job(
    record: InversionRecord,
    settings: Settings,
    on_progress: ProgressCallback | None,
    units: Sequence[str] | None,
    overrides: Mapping[str, Any] | None,
    triggered_by: str,
    replace_hand: bool,
) -> InversionRecord:
    run_folder = find_run(record.run_id, settings)
    record = record.model_copy(update={"state": "running", "started_at": datetime.now(UTC)})
    write_record(run_folder, record)
    windows: dict[str, WindowInversion] = {}
    try:
        ready = invertible(run_folder, load_manifest(record.run_id, settings))
        record = record.model_copy(update={"depths_m": line_depths(ready)})
        write_record(run_folder, record)
    except RunError:
        pass  # said again, as the job's error, below

    def on_window(window: WindowInversion) -> None:
        nonlocal record
        windows[window.folder] = window
        ordered = tuple(sorted(windows.values(), key=lambda one: one.xmid))
        record = record.model_copy(update={"windows": ordered})
        write_record(run_folder, record)

    def progressed(done: int, total: int, doing: str) -> None:
        nonlocal record
        progress = JobProgress(done=done, total=total, doing=doing)
        record = record.model_copy(update={"progress": progress})
        write_record(run_folder, record)
        if on_progress is not None:
            on_progress(done, total, doing)

    try:
        if units is None:
            judge_inversions(record.run_id, settings, record.given, progressed, on_window)
        else:
            rerun_inversion(
                record.run_id,
                units,
                overrides or {},
                settings,
                triggered_by,
                progressed,
                on_window,
                replace_hand,
            )
        report = read_report(run_folder)
        summary = summarize_report(report, gates=("G5", "G6"))
        changed = changed_settings(report, ("inversion",))
        # The verdicts as they ended: a retry refused for want of budget stays flagged.
        final = {unit.unit: unit.verdicts.get("G5") for unit in report.units}
        # PAC's section of the line, over the models G5 did not reject (passed or flagged), as
        # its Visualization shows it (smoothed too, over the run's window length): best effort,
        # never the job's failure.
        passed = [unit for unit, verdict in final.items() if verdict in ("pass", "retry")]
        # A person's models too, made in PAC's Seismic inversion page: verified by them.
        manifest = load_manifest(record.run_id, settings)
        passed += [
            unit for unit, one in run_work(run_folder, manifest).items() if one.model == "user"
        ]
        try:
            window_m = window_length(run_folder)
            if (section := save_section(run_folder, passed, window_m=window_m)) is not None:
                summary += (
                    f"\nSection of the {len(passed)} models G5 did not reject: {section.name}."
                )
            save_sections_file(run_folder, passed)
            save_comparison(run_folder, passed)
            model = read_qc_config(run_folder).model
            save_line_summary(run_folder, passed, model.max_misfit, model.max_rhat)
        except Exception:
            logger.exception("Could not save the velocity section of %s", run_folder)
        record = record.model_copy(
            update={
                "windows": tuple(
                    window.model_copy(update={"verdict": final.get(window.folder, window.verdict)})
                    for window in record.windows
                )
            }
        )
        if record.windows and all(window.status == "failed" for window in record.windows):
            update: dict[str, Any] = {
                "state": "failed",
                "error": "Every window failed: see errors.",
            }
        else:
            update = {"state": "succeeded"}
        record = record.model_copy(
            update={**update, "summary": summary, "changed": changed, "progress": None}
        )
    except Stopped:
        # On request: the windows that finished kept, the others as they were.
        record = record.model_copy(update={"state": "stopped", "progress": None})
    except Exception as exc:
        record = record.model_copy(
            update={"state": "failed", "error": f"{type(exc).__name__}: {exc}"}
        )
    record = record.model_copy(update={"finished_at": datetime.now(UTC)})
    write_record(run_folder, record)
    return record


# The sampler where the user gave none, at the quick effort (Settings.inversion_effort): 15
# models a chain (one every SAVE_EVERY of 150 after the burn-in), two chains.
QUICK_SAMPLER: dict[str, int] = {"n_iterations": 3_000, "n_burnin_iterations": 750, "n_chains": 2}


def with_effort(derived: Derived, given: Mapping[str, Any] | None, settings: Settings) -> Derived:
    """`derived` at the settings' inversion effort: quick, the sampler's fields the user did not
    give (`given`) short (QUICK_SAMPLER); full, as derived."""
    if settings.inversion_effort != "quick":
        return derived
    quick = {key: value for key, value in QUICK_SAMPLER.items() if key not in (given or {})}
    return derived.replace(parameters=derived.parameters.model_copy(update=quick))


def judge_inversions(
    run_id: str,
    settings: Settings,
    given: Mapping[str, Any] | None = None,
    on_progress: ProgressCallback | None = None,
    on_window: OnWindow | None = None,
) -> tuple[GateResult, ...]:
    """S4 on every window of run `run_id` whose curve the inversion takes (invertible) and that
    has no model yet: bounds derived from each curve, with `given` (the inversion's parameters
    the user typed) kept where they pass the checks; then G5 and G6 with their retries. Returns
    G5's first results, by xmid."""
    run_folder = find_run(run_id, settings)
    manifest = load_manifest(run_id, settings)
    ready = invertible(run_folder, manifest)
    config = run_qc_config(run_folder, settings.qc_config)
    work = run_work(run_folder, manifest)
    pending = {
        unit: curve
        for unit, curve in ready.items()
        if work[unit].model is None and not (run_folder / unit / MEASURES_FILE).exists()
    }
    jobs: dict[str, Derived] = {}
    refused: dict[str, InversionError] = {}
    mine = locked(run_folder, "inversion")
    for unit, curve in pending.items():
        try:
            jobs[unit] = with_effort(
                derive_inversion(curve, config.priors, given, mine), given, settings
            )
        except InversionError as error:
            refused[unit] = error
    if refused and not jobs:
        # Every window refused: the parameters given, most likely, which the job fails with.
        raise next(iter(refused.values()))
    for unit, error in refused.items():
        # A curve too short in wavelength for a layered model: left out with its reason, the
        # line's other windows inverted all the same.
        _not_invertible(run_folder, unit, error, on_window)
    depths = line_depths(ready)
    results, _ = invert_windows(
        run_folder, jobs, depths, config, "initial", settings.workers, on_progress, on_window
    )
    settle_models(run_folder, manifest, config, settings, ready, depths, on_window, on_progress)
    write_report(
        build_report(run_id, run_folder, config.budgets, len(manifest.windows)), run_folder
    )
    return results


def rerun_inversion(
    run_id: str,
    units: Sequence[str],
    overrides: Mapping[str, Any],
    settings: Settings,
    triggered_by: str = "backtrack",
    on_progress: ProgressCallback | None = None,
    on_window: OnWindow | None = None,
    replace_hand: bool = False,
) -> tuple[GateResult, ...]:
    """The inversion again for the windows `units` of run `run_id`, from each one's latest
    parameters with `overrides` on them, through the checks before S4 again; then G5 and G6
    with their retries. A model a person made in PAC is inverted again only when they chose it
    (`replace_hand`), theirs set aside first."""
    run_folder = find_run(run_id, settings)
    manifest = load_manifest(run_id, settings)
    ready = invertible(run_folder, manifest)
    config = run_qc_config(run_folder, settings.qc_config)
    if unknown := [unit for unit in units if unit not in ready]:
        raise RunError(
            f"Run '{run_id}' has no curve to invert at {', '.join(unknown)}. Those it has: "
            f"{', '.join(ready) or 'none'}."
        )
    work = run_work(run_folder, manifest)
    by_hand = [unit for unit in units if work[unit].model == "user"]
    if by_hand and not replace_hand:
        raise RunError(
            f"The models at {', '.join(by_hand)} were made in PAC's Seismic inversion page: "
            "verified by the user, left as they are."
        )
    for unit in by_hand:
        set_aside(run_folder / unit, "inversion")
    if unexpected := sorted(set(overrides) - set(InversionParameters.model_fields)):
        raise RunError(
            f"Unknown inversion parameter(s) {', '.join(unexpected)}. The inversion's are "
            f"{', '.join(InversionParameters.model_fields)}."
        )
    attempts = read_attempts(run_folder)
    jobs: dict[str, Derived] = {}
    mine = locked(run_folder, "inversion")
    for unit in units:
        previous = latest(attempts, unit, "inversion")
        base = dict(previous.parameters) if previous is not None else {}
        again = given_again(base, overrides)
        jobs[unit] = with_effort(
            derive_inversion(ready[unit], config.priors, again, mine), again, settings
        )
    depths = line_depths(ready)
    results, _ = invert_windows(
        run_folder, jobs, depths, config, triggered_by, settings.workers, on_progress, on_window
    )
    settle_models(run_folder, manifest, config, settings, ready, depths, on_window, on_progress)
    write_report(
        build_report(run_id, run_folder, config.budgets, len(manifest.windows)), run_folder
    )
    return results


def given_again(previous: Mapping[str, Any], changes: Mapping[str, Any]) -> dict[str, Any]:
    """The values an inversion done again starts from: its previous parameters with `changes`
    on them. Another number of layers spreads the ranges over the new count, down to the same
    depth (`relayered`); other iterations without a burn-in get a quarter of them. Layers asked
    of a window whose data chose them are the layers given, from the curve: the previous run's
    table was the defaults', unused."""
    base = dict(previous)
    if (
        base.get("layering") == "free"
        and "layering" not in changes
        and any(key in changes for key in FIXED_KEYS)
    ):
        base = {
            key: value
            for key, value in base.items()
            if key not in (*FIXED_KEYS, "free", "layering")
        }
    if "n_iterations" in changes and "n_burnin_iterations" not in changes:
        base.pop("n_burnin_iterations", None)
    merged = deep_merge(base, {key: value for key, value in changes.items() if key != "n_layers"})
    count = changes.get("n_layers")
    if isinstance(count, int) and count != merged.get("n_layers"):
        merged = relayered(merged, count)
    return merged


def relayered(values: Mapping[str, Any], n_layers: int) -> dict[str, Any]:
    """`values` for `n_layers` layers: every layer above the half-space takes the Vs range that
    holds all of them before, the half-space keeps its own, and the layers share the same depth
    evenly, each step in proportion to its range. A list of ranges that is not one per layer
    (given anew) is left as it is; one that lacks a bound is derived again."""
    before = values.get("n_layers")
    result = {**values, "n_layers": n_layers}
    if not isinstance(before, int):
        return result
    vs_layers = values.get("vs_layers")
    if isinstance(vs_layers, list | tuple) and len(cast(Sequence[Any], vs_layers)) == before:
        ranges = [dict(layer) for layer in cast(Sequence[Mapping[str, Any]], vs_layers)]
        if all({"vs_min", "vs_max", "vs_perturb_std"} <= set(layer) for layer in ranges):
            *above, half_space = ranges
            envelope = {
                "vs_min": min(layer["vs_min"] for layer in above),
                "vs_max": max(layer["vs_max"] for layer in above),
                "vs_perturb_std": max(layer["vs_perturb_std"] for layer in above),
            }
            result["vs_layers"] = [envelope] * (n_layers - 1) + [half_space]
        else:
            del result["vs_layers"]
    thickness_layers = values.get("thickness_layers")
    if (
        isinstance(thickness_layers, list | tuple)
        and len(cast(Sequence[Any], thickness_layers)) == before - 1
    ):
        ranges = [dict(layer) for layer in cast(Sequence[Mapping[str, Any]], thickness_layers)]
        keys = {"thickness_min", "thickness_max", "thickness_perturb_std"}
        if all(keys <= set(layer) for layer in ranges):
            depth = sum(float(layer["thickness_max"]) for layer in ranges)
            thinnest = max(float(layer["thickness_min"]) for layer in ranges)
            shares = [
                layer["thickness_perturb_std"] / (layer["thickness_max"] - layer["thickness_min"])
                for layer in ranges
                if layer["thickness_max"] > layer["thickness_min"]
            ]
            # Rounded down: the layers never reach deeper than the depth they share.
            thickest = math.floor(depth / (n_layers - 1) * 100) / 100
            step = max(shares, default=THICKNESS_STEP_SHARE) * (thickest - thinnest)
            layer = {
                "thickness_min": thinnest,
                "thickness_max": thickest,
                "thickness_perturb_std": max(significant(step), 0.01),
            }
            result["thickness_layers"] = [layer] * (n_layers - 1)
        else:
            del result["thickness_layers"]
    return result


# The triggers of an inversion sampled longer, its chains disagreeing.
LONGER = ("G5:not_converged", "G6:non_unique")


def longer_runs(
    attempts: Sequence[Attempt], unit: str, current: Mapping[str, Any] | None = None
) -> int:
    """How many times `unit`'s inversion was sampled longer: its attempts logged, and the one
    being judged (its parameters `current`), each with more iterations than the one before. A
    retry for chains that disagreed that narrowed the ranges instead is not one."""
    runs = _runs(attempts, unit, current)
    return sum(
        int(after.get("n_iterations", 0)) > int(before.get("n_iterations", 0))
        for before, after in pairwise(runs)
    )


def narrowed(
    attempts: Sequence[Attempt],
    unit: str,
    triggered_by: str = "",
    current: Mapping[str, Any] | None = None,
) -> bool:
    """Whether a retry for chains that disagreed narrowed `unit`'s ranges already: one
    triggered by G5's not_converged that kept the iterations of the attempt before, the one
    being judged (`triggered_by`, `current`) among them."""
    logged = attempts_of(attempts, unit, "inversion")
    triggers = [attempt.triggered_by for attempt in logged] + ([triggered_by] if current else [])
    runs = _runs(attempts, unit, current)
    return any(
        trigger == "G5:not_converged"
        and int(after.get("n_iterations", 0)) == int(before.get("n_iterations", 0))
        for trigger, (before, after) in zip(triggers[1:], pairwise(runs), strict=False)
    )


def _runs(
    attempts: Sequence[Attempt], unit: str, current: Mapping[str, Any] | None
) -> list[Mapping[str, Any]]:
    """The parameters of `unit`'s inversions, logged then `current`."""
    runs: list[Mapping[str, Any]] = [
        attempt.parameters for attempt in attempts_of(attempts, unit, "inversion")
    ]
    return runs + ([current] if current is not None else [])


def fewest_layers(attempts: Sequence[Attempt], unit: str) -> int:
    """The fewest layers `unit`'s inversion goes down to: one more than any count G5 found to
    misfit, so that the loop does not go back and forth between two counts."""
    misfit = [
        int(attempt.parameters.get("n_layers", 0))
        for attempt in attempts_of(attempts, unit, "inversion")
        if (g5 := attempt.results.get("G5")) is not None
        and any(flag.name == "underfit" for flag in g5.flags)
    ]
    return max([MIN_LAYERS, *(count + 1 for count in misfit)])


def settle_models(
    run_folder: Path,
    manifest: RunManifest,
    config: QCConfig,
    settings: Settings,
    ready: Mapping[str, DispersionCurve],
    depths: tuple[float, ...],
    on_window: OnWindow | None = None,
    on_progress: ProgressCallback | None = None,
) -> None:
    """G5's retries until none is asked or the budgets are spent, then G6 over the line and its
    own retries (then G5 on those models), until G6 asks for none."""
    n_units = max(1, len(manifest.windows))
    batch = RetryBatch(run_folder, config, settings, ready, depths, n_units, on_window, on_progress)
    retry_failed(batch)
    while True:
        while True:
            attempts = read_attempts(run_folder)
            results = [
                attempt.results["G5"]
                for unit in ready
                if (attempt := latest(attempts, unit, "inversion")) is not None
                and "G5" in attempt.results
            ]
            if not _retry_models(results, batch):
                break
        line = judge_model_line(run_folder, manifest, config)
        g6 = [result for result in line if result.unit != LINE]
        if not _retry_models(g6, batch):
            return


@dataclass(frozen=True)
class RetryBatch:
    """What every batch of retries of a job shares."""

    run_folder: Path
    config: QCConfig
    settings: Settings
    ready: Mapping[str, DispersionCurve]
    depths: tuple[float, ...]
    n_units: int
    on_window: OnWindow | None
    on_progress: ProgressCallback | None

    def invert(self, jobs: Mapping[str, Derived], trigger: str) -> None:
        invert_windows(
            self.run_folder,
            jobs,
            self.depths,
            self.config,
            trigger,
            self.settings.workers,
            self.on_progress,
            self.on_window,
        )


def retry_failed(batch: RetryBatch) -> None:
    """Invert once more, with the same parameters, the windows whose inversion failed: sigpipe's
    sampler is not seeded, so a failure may not come back."""
    attempts = read_attempts(batch.run_folder)
    budget = RetryBudget(attempts, batch.config.budgets, batch.n_units)
    jobs: dict[str, Derived] = {}
    for unit in batch.ready:
        attempt = latest(attempts, unit, "inversion")
        if attempt is None or attempt.status != "failed" or not budget.grant(unit, "S4"):
            continue
        try:
            derived = derive_inversion(batch.ready[unit], batch.config.priors)
        except InversionError:
            continue  # the curve gives no parameters (_not_invertible): no retry changes that
        parameters = InversionParameters.model_validate(attempt.parameters)
        jobs[unit] = Derived(
            parameters=parameters,
            notes=attempt.notes,
            reach_m=derived.reach_m,
            max_layers=derived.max_layers,
        )
    if jobs:
        batch.invert(jobs, "S4:failed")


def _retry_models(results: Sequence[GateResult], batch: RetryBatch) -> bool:
    """Invert again the windows whose `results` ask a change of the inversion and have budget
    left (the others that ask stay flagged, a note saying why: "budget spent"); whether any
    was."""
    run_folder, config, ready = batch.run_folder, batch.config, batch.ready
    attempts = read_attempts(run_folder)
    budget = RetryBudget(attempts, config.budgets, batch.n_units)
    mine = locked(run_folder, "inversion")
    by_trigger: dict[str, dict[str, Derived]] = {}
    for result in results:
        attempt = latest(attempts, result.unit, "inversion")
        if attempt is None or result.verdict != "retry" or was_refused(result):
            continue
        wanted = stage_changes(result, "inversion", mine)
        if wanted is None:
            why, held = refusal(result, "inversion", attempt.parameters, mine)
            if why == "locked":
                spent = refused(result, why, held)
                record_result(run_folder, result.unit, "inversion", attempt.attempt, spent)
            continue
        changes, flag = wanted
        given = given_again(attempt.parameters, changes)
        # Its parameters already the attempt's: it would give its result again.
        unchanged = given == dict(attempt.parameters)
        if unchanged or not budget.grant(result.unit, result.gate):
            spent = refused(result, "unchanged" if unchanged else "budget")
            record_result(run_folder, result.unit, "inversion", attempt.attempt, spent)
            continue
        try:
            derived = derive_inversion(ready[result.unit], config.priors, given, mine)
        except InversionError:
            spent = refused(result)
            record_result(run_folder, result.unit, "inversion", attempt.attempt, spent)
            continue
        by_trigger.setdefault(f"{result.gate}:{flag}", {})[result.unit] = derived
    for trigger, jobs in by_trigger.items():
        batch.invert(jobs, trigger)
    return bool(by_trigger)


def invertible(run_folder: Path, manifest: RunManifest) -> dict[str, DispersionCurve]:
    """The windows whose M0 the inversion takes, with that curve: a person's, as it is
    (verified by them), or an automatic one G3 and G4 judged as it is now and did not reject
    (passed or flagged: only a rejected unit stops), on a line G4 did not reject (the gate
    decision before S4). Refuses a run with none, saying why."""
    attempts = read_attempts(run_folder)
    work = run_work(run_folder, manifest, attempts)
    line = latest(attempts, LINE, "picking")
    g4 = line.results.get("G4") if line is not None else None
    ready: dict[str, DispersionCurve] = {}
    for window in manifest.windows:
        state = work[window.folder].m0
        if state == "judged" and (g4 is None or g4.verdict == "reject"):
            continue
        picked = latest(attempts, window.folder, "picking")
        if state == "judged" and (
            picked is None
            or "G3" not in picked.results
            or any(
                gate in picked.results and picked.results[gate].verdict == "reject"
                for gate in ("G3", "G4")
            )
        ):
            continue
        if state in ("user", "judged") and (
            curve := saved_m0(run_folder / window.folder / CURVES_FILE)
        ):
            ready[window.folder] = curve
    if ready:
        return ready
    run_id = manifest.run_id
    if not any(one.m0 is not None for one in work.values()):
        raise RunError(f"Run '{run_id}' has no curve: pick it first.")
    if any(one.m0 == "unjudged" for one in work.values()):
        raise RunError(f"Run '{run_id}' holds automatic curves no check judged: judge them first.")
    if g4 is None:
        raise RunError(f"Run '{run_id}' has not been judged up to G4: judge it before inverting.")
    if g4.verdict == "reject":
        raise RunError(
            f"G4 rejected the line of run '{run_id}': no curve passed, nothing to invert."
        )
    raise RunError(f"Run '{run_id}' has no curve G3 and G4 did not reject, nor one picked by hand.")


def judge_model_line(
    run_folder: Path, manifest: RunManifest, config: QCConfig
) -> tuple[GateResult, ...]:
    """G6 over the line: the ensemble of every window whose latest inversion G5 did not reject
    (passed or flagged), down to its depth of investigation (half its curve's longest wavelength), against its
    neighbours. A window's verdict goes to its latest inversion attempt, the line's own to an
    attempt of the unit "line"."""
    attempts = read_attempts(run_folder)
    models: list[Series] = []
    curves: dict[str, GateResult] = {}
    informed: dict[str, float | None] = {}
    without: list[float] = []
    shallow: list[float] = []
    flagged: set[str] = set()
    for window in manifest.windows:
        inverted = latest(attempts, window.folder, "inversion")
        g5 = inverted.results.get("G5") if inverted is not None else None
        path = run_folder / window.folder / MEASURES_FILE
        if inverted is None or g5 is None or g5.verdict == "reject" or not path.exists():
            without.append(window.xmid)
            continue
        measures = InversionMeasures.model_validate_json(path.read_text(encoding="utf-8"))
        # Down to the depth the data inform (G5's, where the models' Vs spread U stays under its
        # limit: one depth informed), within the curve's depth of investigation: below it, the
        # priors speak, and models differ by them alone.
        curve = saved_m0(run_folder / window.folder / CURVES_FILE)
        reach = investigation_depth(curve, config) if curve is not None else np.inf
        own = measures.useful_depth_m
        limit = min(reach, own) if own is not None else reach
        depths = [(depth, vs) for depth, vs in measures.vs_at_depths if depth <= limit]
        if not depths:  # a model, informed above the line's compared depths
            shallow.append(window.xmid)
            continue
        models.append(
            Series(
                window.folder,
                window.xmid,
                np.array([depth for depth, _ in depths]),
                np.array([vs for _, vs in depths]),
            )
        )
        picked = latest(attempts, window.folder, "picking")
        if picked is not None and "G4" in picked.results:
            curves[window.folder] = picked.results["G4"]
        informed[window.folder] = None if np.isinf(limit) else limit
        if g5.verdict == "retry":
            flagged.add(window.folder)
    started_at = datetime.now(UTC)
    results = judge_model_profile(
        models, curves, informed, config.models, without, shallow, frozenset(flagged)
    )
    for result in results:
        if result.unit != LINE:
            inverted = latest(attempts, result.unit, "inversion")
            if inverted is not None:
                record_result(run_folder, result.unit, "inversion", inverted.attempt, result)
            continue
        append_attempt(
            run_folder,
            Attempt(
                unit=LINE,
                stage="inversion",
                attempt=len(attempts_of(attempts, LINE, "inversion")) + 1,
                parameters={},
                triggered_by="initial",
                started_at=started_at,
                finished_at=datetime.now(UTC),
                status="succeeded",
                results={result.gate: result},
            ),
        )
    return results


def investigation_depth(curve: DispersionCurve, config: QCConfig) -> float:
    """The depth `curve` informs a model down to: its longest wavelength times the priors'
    `max_depth` (half of it), MASW's depth of investigation and the deepest the half-space's top
    may be (the checks before S4)."""
    wavelengths = np.asarray(curve.vs, dtype=float) / np.asarray(curve.fs, dtype=float)
    return round(config.priors.max_depth * float(wavelengths.max()), 2)


def line_depths(ready: Mapping[str, DispersionCurve]) -> tuple[float, ...]:
    """Where the line's models are reported and compared: round depths down to half the median
    longest wavelength, each curve's counted up to its window's reach."""
    return report_depths([longest_within_reach(curve) for curve in ready.values()])


def longest_within_reach(curve: DispersionCurve) -> float:
    """`curve`'s longest wavelength, up to its window's reach (three window lengths, beyond which
    G3 flags its points); all of it where the array geometry isn't known."""
    longest = float(np.max(np.asarray(curve.vs, dtype=float) / np.asarray(curve.fs, dtype=float)))
    reach = longest_reached_wavelength(curve.acquisition)
    return min(longest, reach) if reach else longest


class Loop(NamedTuple):
    """What G5's loop weighs a window's inversion against, from its runs before: the fewest
    layers it goes down to, the times it was sampled longer (this run included), whether a run
    narrowed its ranges for chains that disagreed (this run included)."""

    fewest_layers: int
    longer_runs: int
    narrowed: bool


def window_seed(run_id: str, unit: str, number: int) -> int:
    """A window's inversion seed: a hash of its run, the window and its attempt's number."""
    digest = hashlib.sha256(f"{run_id}/{unit}/{number}".encode()).digest()
    return int.from_bytes(digest[:4], "big")


def invert_windows(
    run_folder: Path,
    jobs: Mapping[str, Derived],
    depths: tuple[float, ...],
    config: QCConfig,
    triggered_by: str,
    workers: int,
    on_progress: ProgressCallback | None = None,
    on_window: OnWindow | None = None,
    seeds: Mapping[str, int] | None = None,
    loops: Mapping[str, Loop] | None = None,
) -> tuple[tuple[GateResult, ...], dict[str, WindowInversion]]:
    """Each window of `jobs` inverted with its parameters, the previous attempt's files archived
    first: every window's chains on whichever worker is free, the costliest first (sigpipe's
    Scheduler), then each window's files in a worker too; G5 on each, logged as its inversion
    attempt. A window's inversion writes into a staging folder, moved into place once it
    finished: stopped (see paco.stopping), the windows not finished get their previous attempt
    back. G5's results by position, and each window's result by its folder.

    A retry a gate asked for goes on from the window's attempts; any other inversion (the first,
    or one the agent was asked to do again) starts them afresh: once its result is in, the
    window's earlier attempts are forgotten, their lines and archived results. With `seeds`, each
    window's chains seeded, the seed in its attempt's notes; `loops`, by window, what G5's loop
    weighs it against where the log forgot it (the autonomous agent's runs, each afresh)."""
    attempts = read_attempts(run_folder)
    fresh = starts_afresh(triggered_by)
    # What the gates weigh this inversion against: its window's attempts, none when afresh.
    history = tuple(
        a for a in attempts if not (fresh and a.stage == "inversion" and a.unit in jobs)
    )
    numbers: dict[str, int] = {}
    archived: dict[str, int] = {}  # the attempt each window's files were archived as, if any
    for unit in jobs:
        previous = attempts_of(attempts, unit, "inversion")
        if previous:
            invalidate(run_folder / unit, "inversion", len(previous))
        archived[unit] = len(previous)
        numbers[unit] = 1 if fresh else len(previous) + 1
    # Every inversion seeded: by its run, its window and its attempt unless given, so that the
    # same inversion made again gives the same models.
    seeds = seeds or {unit: window_seed(run_folder.name, unit, numbers[unit]) for unit in jobs}
    results: list[GateResult] = []
    windows: dict[str, WindowInversion] = {}
    started_at = datetime.now(UTC)
    # Each window's curves read and its parameters checked here, before any worker starts: one
    # refused fails as a window whose inversion failed.
    sampled: dict[str, WindowSampling | Exception] = {}
    for unit, derived in jobs.items():
        folder = run_folder / unit
        try:
            sampled[unit] = window_sampling(
                folder, derived.parameters, window_modes(folder), seeds[unit] if seeds else None
            )
        except Exception as exc:
            sampled[unit] = exc
    parts = sum(
        len(one.sampling.parts) for one in sampled.values() if isinstance(one, WindowSampling)
    )
    one_thread_each()  # the workers are the cores the inversions take
    with Scheduler(
        max(1, min(workers, parts)), initializer=start_worker, initargs=(run_folder,)
    ) as scheduler:
        futures: dict[Future[InversionMeasures], str] = {
            _submitted(scheduler, one, depths, config.model, staging(run_folder / unit)): unit
            for unit, one in sampled.items()
        }
        waiting = dict(futures)  # the windows not finished yet
        doing = {"initial": "inverted", "backtrack": "inverted again"}.get(
            triggered_by, f"{triggered_by} retries"
        )
        if on_progress is not None:
            on_progress(0, len(futures), doing)
        try:
            for done, future in enumerate(scheduler.finished(futures, stopping.current()), start=1):
                unit = waiting.pop(future)
                derived = jobs[unit]
                attempt = Attempt(
                    unit=unit,
                    stage="inversion",
                    attempt=numbers[unit],
                    parameters=derived.parameters.model_dump(mode="json"),
                    triggered_by=triggered_by,
                    started_at=started_at,
                    finished_at=datetime.now(UTC),
                    status="succeeded",
                    notes=(*derived.notes, f"seed {seeds[unit]}") if seeds else derived.notes,
                )
                xmid = xmid_of(unit) or 0.0
                try:
                    measures = future.result()
                    commit(run_folder / unit)
                    ran = derived.parameters.model_dump(mode="json")
                    loop = (loops or {}).get(unit) or Loop(
                        fewest_layers(history, unit),
                        longer_runs(history, unit, ran),
                        narrowed(history, unit, triggered_by, ran),
                    )
                    g5 = judge_model(
                        unit,
                        measures,
                        derived.parameters,
                        config.model,
                        derived.reach_m,
                        derived.max_layers,
                        loop.fewest_layers,
                        loop.longer_runs,
                        loop.narrowed,
                    )
                    attempt = attempt.model_copy(update={"results": {g5.gate: g5}})
                    results.append(g5)
                    window = window_result(xmid, unit, measures, g5.verdict, derived.reach_m)
                except Exception as exc:
                    undo(run_folder / unit, created=False)  # a failed inversion's files not kept
                    (run_folder / unit / ERROR_FILE).write_text(
                        "".join(traceback.format_exception(exc)), encoding="utf-8"
                    )
                    error = f"{type(exc).__name__}: {exc}"
                    attempt = attempt.model_copy(update={"status": "failed", "error": error})
                    window = WindowInversion(xmid=xmid, folder=unit, status="failed", error=error)
                append_attempt(run_folder, afresh(run_folder, attempt) if fresh else attempt)
                windows[unit] = window
                if on_window is not None:
                    on_window(window)
                if on_progress is not None:
                    on_progress(done, len(futures), doing)
        except Stopped:
            for unit in waiting.values():
                undo(run_folder / unit, created=False)
                if archived[unit]:
                    restore(run_folder / unit, "inversion", archived[unit])
            raise
    ordered = sorted(results, key=lambda result: float(result.unit.removeprefix("xmid_")))
    return tuple(ordered), windows


def _not_invertible(
    run_folder: Path, unit: str, error: InversionError, on_window: OnWindow | None
) -> None:
    """Window `unit`, whose curve gives no inversion parameters, logged as a failed attempt and
    reported with why."""
    said = f"{type(error).__name__}: {error}"
    now = datetime.now(UTC)
    # A first inversion: whatever the window had of an earlier one, forgotten.
    append_attempt(
        run_folder,
        afresh(
            run_folder,
            Attempt(
                unit=unit,
                stage="inversion",
                attempt=1,
                parameters={},
                triggered_by="initial",
                started_at=now,
                finished_at=now,
                status="failed",
                error=said,
            ),
        ),
    )
    if on_window is not None:
        on_window(
            WindowInversion(xmid=xmid_of(unit) or 0.0, folder=unit, status="failed", error=said)
        )


def _submitted(
    scheduler: Scheduler,
    window: WindowSampling | Exception,
    depths: tuple[float, ...],
    thresholds: ModelThresholds,
    output: Path,
) -> Future[InversionMeasures]:
    """A window's inversion to run: its chains on whichever worker is free, then its files and
    what G5 judges, in `output` (its staging folder); a window refused, its error as its
    outcome."""
    if isinstance(window, Exception):
        refused: Future[InversionMeasures] = Future()
        refused.set_exception(window)
        return refused
    return scheduler.submit(
        Split(
            parts=window.sampling.parts,
            finish=partial(_finish_and_measure, window, depths, thresholds, output),
            cost=window.sampling.cost,
        )
    )


def _finish_and_measure(
    window: WindowSampling,
    depths: tuple[float, ...],
    thresholds: ModelThresholds,
    output: Path,
    ran: Sequence[Ran],
) -> InversionMeasures:
    """Runs in a worker: the window's inversion made of its chains' outputs, of every mode
    picked in it (window_modes), then what G5 judges (M0's fit), saved in `output` (a staging
    folder, moved into place once this ended)."""
    finish_window(window, ran, output)
    measures = measure_inversion(
        window.folder,
        window.parameters,
        depths,
        thresholds.n_bands,
        thresholds.bound_edge,
        thresholds.useful_uncertainty,
        output_folder=output,
    )
    write_atomic(output / MEASURES_FILE, measures.model_dump_json(indent=2))
    return measures


def window_modes(folder: Path) -> tuple[Mode, ...]:
    """The modes a window's inversion inverts: every one picked in it, as PAC inverts them by
    default, M0 always: the line's modes PACo labels together (sigpipe.dataio.dispersion.modes) and those a
    person picked in PAC. G5 checks each curve against the model's modes (mode_mismatch)."""
    return tuple(sorted({curve.mode for curve in load_curves(folder) or ()} | {M0}))  # pyright: ignore[reportUnhashable]

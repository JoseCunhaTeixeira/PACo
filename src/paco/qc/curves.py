"""The picking stage the QC way (docs/qc_workflow.md): S3 and G3 on every window whose
image passed G2, the picking done again for the windows G3 asks it of, then G4 over the line
and the outliers picked again along their neighbours' curve, each gate within its budgets.
What pick runs; its verdict (G4's, on the line) is what invert reads. A person's work, made in
PAC's pages (paco.qc.origin), is taken as it is: an image made there is picked, a curve picked
by hand is never picked again, and G4 compares the others with it. judge_curves judges the
automatic curves the assistant did not check, PAC's own automatic picks, picking nothing."""

import logging
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import ValidationError
from sigpipe.algorithms.picking.dispersion.lasso import pick_lasso
from sigpipe.algorithms.picking.dispersion.tracking import PickingParameters
from sigpipe.base.dispersion_curve import DispersionCurve, Mode
from sigpipe.masw.modes import (
    WAVE,
    hand_curves,
    label_run,
    labels_said,
    mode_curves,
    save_modes,
)
from sigpipe.masw.picks import CURVES_FILE, save_picks_figures
from sigpipe.masw.quality.curve import pick_of
from sigpipe.masw.runs import (
    RunError,
    RunManifest,
    find_run,
    load_image,
    load_manifest,
    window_folders,
    xmid_of,
)
from sigpipe.masw.runs.finding import IMAGE_FILE
from sigpipe.masw.runs.origin import JUDGED

from paco.llm.chat import chat_model
from paco.llm.protocol import ChatModel
from paco.llm.settings import ModelSettings
from paco.modes import ModeSettings
from paco.qc.attempts import invalidate, set_aside
from paco.qc.bounded import Chooser, improve_line, prices_of
from paco.qc.budgets import refused, was_refused
from paco.qc.coherence import nearest_offset
from paco.qc.config import QCConfig, load_qc_config, run_qc_config, snapshot_qc_config
from paco.qc.g3_curve import judge_curve, unretried
from paco.qc.g4_profile import LINE
from paco.qc.given import locked
from paco.qc.judging import judge_line, pick_windows, saved_m0
from paco.qc.log import (
    afresh,
    append_attempt,
    attempts_of,
    latest,
    read_attempts,
    record_result,
    starts_afresh,
)
from paco.qc.loops import RetryBudget, deep_merge, next_try, refusal, spent
from paco.qc.models import Attempt, GateResult
from paco.qc.origin import assistant_run, run_work
from paco.qc.report import QCReport, build_report, write_report
from paco.qc.review import review_line
from paco.settings import Settings

logger = logging.getLogger(__name__)

# How a pick of the line's modes is made, as its attempt says it (Attempt.how).
MODES = "modes"


def pick_line(
    run_id: str,
    settings: Settings,
    units: Sequence[str] | None = None,
    changes: Mapping[str, Any] | None = None,
    triggered_by: str = "initial",
    fresh: bool = False,
    replace_hand: bool = False,
) -> QCReport:
    """Pick the windows `units` of run `run_id` (every window whose image passed G2 when None;
    in a run processed in PAC's pages, every window with an image) from the line's modes, every
    window with an image labelled together (sigpipe.masw.modes), within the band `changes`
    gives (its fmin and fmax); then G3 on each window's M0 and G4 over the line. The labels follow
    the current rules, as PAC's Auto-pick does (the same on every run: from λmin up, no cap at
    three window lengths), the run's record of its configuration updated to them. A curve a person
    picked is left as it is and anchors the labels, unless the user chose to have its window
    picked again (`replace_hand`). `fresh` is kept for the callers: every pick is afresh."""
    del fresh
    run_folder = find_run(run_id, settings)
    manifest = load_manifest(run_id, settings)
    config = run_qc_config(run_folder, settings.qc_config)
    current = load_qc_config(settings.qc_config).modes
    if config.modes != current:
        config = config.model_copy(update={"modes": current})
        snapshot_qc_config(config, run_folder)
    attempts = read_attempts(run_folder)
    ready = imaged_windows(run_folder, manifest)
    if units is not None and (unknown := [unit for unit in units if unit not in ready]):
        raise RunError(
            f"Run '{run_id}' has no window {', '.join(unknown)} with an image G2 did not reject. "
            f"Those it has: {', '.join(ready) or 'none'}."
        )
    work = run_work(run_folder, manifest, attempts)
    asked: list[str] = []
    for unit in units if units is not None else list(ready):
        if work[unit].m0 == "user":
            if not replace_hand:
                continue  # a person's curve, kept as it is
            set_aside(run_folder / unit, "picking")
        asked.append(unit)
    bounded = _bounded()
    if asked:
        review = _reviewer(manifest) if bounded else None
        pick_modes(run_folder, ready, asked, attempts, config, changes, triggered_by, review)
    # The curves picked together along the line: no window's pick is done again by a gate.
    judge_line(run_folder, manifest, config)
    if bounded:
        # The autonomous mode: the bounded agent on the line's flagged stretches, then G4 again.
        improve_line(run_id, settings, config, _chooser(manifest))
        judge_line(run_folder, manifest, config)
    # The picks along the line as PAC shows them, before any inversion: best effort.
    try:
        save_picks_figures(run_folder, window_folders(run_folder))
    except Exception:
        logger.exception("Could not draw the picks' figures of %s", run_folder)
    report = build_report(run_id, run_folder, config.budgets, len(manifest.windows))
    write_report(report, run_folder)
    return report


def pick_modes(
    run_folder: Path,
    ready: Mapping[str, GateResult | None],
    asked: Sequence[str],
    attempts: Sequence[Attempt],
    config: QCConfig,
    changes: Mapping[str, Any] | None,
    triggered_by: str,
    review: Reviewer | None = None,
) -> None:
    """The line's modes labelled over every window of `ready` (in their order along the line),
    each window's curves a person picked its anchors; with a `review`, the windows its labels
    leave open reviewed by the model's eye and the line labelled again with its verdicts (qc.
    review); the windows `asked` each given their automatic curves within the band `changes`
    gives (M0 from the review's low end), G3 judging each one's M0 as it is (the labels are the
    line's: no window's pick is done again on its own), each pick an attempt of its own,
    how="modes", saying its labels and its review. A window's reviewed pick is kept only when G3
    finds it no worse than the window's own: else its own is kept, the review said set aside."""
    picking = PickingParameters.model_validate(
        deep_merge(config.picking.model_dump(), changes or {})
    )
    order = sorted(ready, key=xmid_of)
    anchors = {
        unit: hand_curves(run_folder / unit, _assistant_at(attempts, unit)) for unit in order
    }
    folders = [run_folder / unit for unit in order]
    labels = label_run(folders, config.modes, anchors)
    own = labels
    reviewed = None
    if review is not None:
        reviewed = review_line(
            run_folder, order, labels, config.review, review.facts, review.chat, review.model
        )
        if reviewed.verdicts:
            labels = label_run(folders, config.modes, anchors, reviewed.verdicts)
    started_at = datetime.now(UTC)
    for unit in asked:
        folder = run_folder / unit
        previous = len(attempts_of(attempts, unit, "picking"))
        if previous:
            invalidate(folder, "picking", previous)
        hand = set(anchors[unit])
        curves = mode_curves(
            folder,
            labels[unit],
            picking.wavelength_step,
            (picking.fmin, picking.fmax),
            reviewed.low_ends.get(unit) if reviewed is not None else None,
        )
        if reviewed is not None and reviewed.lassos.get(unit):
            curves = _lassoed(folder, curves, reviewed.lassos[unit], hand)
        window_labels, said = labels[unit], reviewed.said.get(unit) if reviewed else None
        if said is not None:
            # The review's referee: its pick kept only when G3 finds it no worse.
            plain = mode_curves(
                folder, own[unit], picking.wavelength_step, (picking.fmin, picking.fmax)
            )
            judged, as_own = (
                _g3_of(unit, folder, one, ready[unit], config, picking) for one in (curves, plain)
            )
            if RANK[judged] < RANK[as_own]:
                curves, window_labels = plain, own[unit]
                said = {**said, "set_aside": f"G3 {judged} where the window's own pick {as_own}"}
        save_modes(folder, curves, {Mode(WAVE, number) for number in anchors[unit]})
        image = load_image(folder)
        m0 = saved_m0(folder / CURVES_FILE)
        g2 = ready[unit]
        g3 = unretried(
            judge_curve(
                unit,
                image,
                pick_of(m0, image) if m0 is not None else None,
                config.curve,
                g2.kept.band_hz if g2 is not None else None,
                picking,
                nearest_offset(folder),
                mutable=False,
                labelled=True,
            )
        )
        attempt = Attempt(
            unit=unit,
            stage="picking",
            attempt=previous + 1,
            parameters=picking.model_dump(),
            triggered_by=triggered_by,
            started_at=started_at,
            finished_at=datetime.now(UTC),
            status="succeeded",
            results={g3.gate: g3},
            how=MODES,
            inputs={**labels_said(window_labels), **({"review": said} if said else {})},
        )
        append_attempt(
            run_folder, afresh(run_folder, attempt) if starts_afresh(triggered_by) else attempt
        )


# G3's verdicts, the better the higher: what the review's referee compares.
RANK = {"reject": 0, "retry": 1, "pass": 2}


def _g3_of(
    unit: str,
    folder: Path,
    curves: Sequence[DispersionCurve],
    g2: GateResult | None,
    config: QCConfig,
    picking: PickingParameters,
) -> str:
    """G3's verdict on the M0 of `curves`, as the pick judges a window's saved one."""
    image = load_image(folder)
    m0 = next((one for one in curves if one.mode.number == 0), None)
    return unretried(
        judge_curve(
            unit,
            image,
            pick_of(m0, image) if m0 is not None else None,
            config.curve,
            g2.kept.band_hz if g2 is not None else None,
            picking,
            nearest_offset(folder),
            mutable=False,
            labelled=True,
        )
    ).verdict


def _lassoed(
    folder: Path,
    curves: list[DispersionCurve],
    lassos: Sequence[tuple[str, Sequence[tuple[float, float]]]],
    hand: set[int],
) -> list[DispersionCurve]:
    """`curves` with each mode a review lassoed picked again inside its lasso (sigpipe's lasso,
    PAC's), a person's mode left as it is; a lasso around no ridge changes nothing."""
    image = load_image(folder)
    for label, polygon in lassos:
        mode = Mode.from_label(label)
        if mode.number in hand:
            continue
        try:
            picked = pick_lasso(image, polygon, mode)
        except ValueError:
            continue
        lassoed = next((one for one in picked.dispersion_curves or () if one.mode == mode), None)
        if lassoed is not None:
            curves = [one for one in curves if one.mode != mode] + [lassoed]
    return curves


@dataclass(frozen=True)
class Reviewer:
    """How a pick's open labels are reviewed: the line's facts the model reads, the model (its
    chat, made when asked, and its name)."""

    facts: str
    chat: Callable[[], ChatModel]
    model: str


def _bounded() -> bool:
    """Whether PACo runs its autonomous mode, the bounded agent: every pick reviewed by the
    user's model, the flagged stretches worked on after (PACO_AGENT_MODE)."""
    try:
        return ModeSettings().agent_mode == "autonomous"
    except ValidationError:
        return False


def _chooser(manifest: RunManifest) -> Chooser:
    """The bounded agent's model, the review's (PACO_LLM_*), its budget a line PACo's
    (PACO_AGENT_BUDGET)."""
    model_settings = ModelSettings()  # pyright: ignore[reportCallIssue]  # fields from .env
    review = _reviewer(manifest)
    return Chooser(
        chat=review.chat,
        model=review.model,
        facts=review.facts,
        prices=prices_of(model_settings.llm_provider, model_settings.llm_model),
        dollars=ModeSettings().agent_budget,
    )


def _reviewer(manifest: RunManifest) -> Reviewer:
    """The review of the user's model (PACO_LLM_*) for the run of `manifest`."""
    model_settings = ModelSettings()  # pyright: ignore[reportCallIssue]  # fields from .env
    profile = manifest.profile
    facts = (
        f"Line {profile.name}: {manifest.preset.mode} data, receivers "
        f"{profile.receiver_spacing_m:g} m apart."
    )
    return Reviewer(
        facts=facts, chat=lambda: chat_model(model_settings), model=model_settings.llm_model
    )


def _assistant_at(attempts: Sequence[Attempt], unit: str) -> datetime | None:
    """When the assistant last picked window `unit`'s M0 (not a judgement of a curve it did not
    pick): the origin rule's assistant time."""
    picks = [
        attempt
        for attempt in attempts_of(attempts, unit, "picking")
        if attempt.status == "succeeded" and attempt.triggered_by != JUDGED
    ]
    return (picks[-1].finished_at or picks[-1].started_at) if picks else None


def settle_curves(
    run_folder: Path, manifest: RunManifest, config: QCConfig, workers: int = 1
) -> None:
    """G3's re-picks until none is asked or the budgets are spent, then G4 over the line, and
    its outliers picked again (then G3 on them) until G4 asks for none; in up to `workers`
    processes."""
    while True:
        _settle_g3(run_folder, manifest, config, workers)
        results = judge_line(run_folder, manifest, config)
        again = _retries(
            [result for result in results if result.unit != LINE], run_folder, config, manifest
        )
        if not again:
            return
        _repick(run_folder, again, config, workers)


def _settle_g3(run_folder: Path, manifest: RunManifest, config: QCConfig, workers: int) -> None:
    while True:
        attempts = read_attempts(run_folder)
        work = run_work(run_folder, manifest, attempts)
        # G3's results on the curves the assistant's checks are of: not a person's, nor one
        # picked again in PAC since.
        results = [
            attempt.results["G3"]
            for window in manifest.windows
            if work[window.folder].m0 in ("judged", None)
            and (attempt := latest(attempts, window.folder, "picking")) is not None
            and "G3" in attempt.results
        ]
        again = _retries(results, run_folder, config, manifest)
        if not again:
            return
        _repick(run_folder, again, config, workers)


def _retries(
    results: Sequence[GateResult], run_folder: Path, config: QCConfig, manifest: RunManifest
) -> dict[str, tuple[dict[str, Any], str]]:
    """The windows of `results` to pick again, with their parameters and trigger; the ones
    that ask for it and cannot have it stay flagged, a note saying why ("budget spent"), but
    for a curve with too few points to invert, or none: rejected (G3's unretried)."""
    attempts = read_attempts(run_folder)
    budget = RetryBudget(attempts, config.budgets, max(1, len(manifest.windows)))
    given = locked(run_folder, "picking")
    again: dict[str, tuple[dict[str, Any], str]] = {}
    for result in results:
        attempt = latest(attempts, result.unit, "picking")
        if attempt is None:
            continue
        wanted = next_try(result, "picking", budget, attempt.parameters, given)
        if wanted is not None:
            again[result.unit] = wanted
        elif spent(result, "picking") and not was_refused(result):
            record_result(
                run_folder,
                result.unit,
                "picking",
                attempt.attempt,
                unretried(refused(result, *refusal(result, "picking", attempt.parameters, given))),
            )
    return again


def _repick(
    run_folder: Path,
    again: Mapping[str, tuple[dict[str, Any], str]],
    config: QCConfig,
    workers: int,
) -> None:
    """The windows of `again` picked again, with their parameters, batch by trigger, each
    against its latest image's band (G2's)."""
    attempts = read_attempts(run_folder)
    by_trigger: dict[str, dict[str, tuple[PickingParameters, tuple[float, float] | None]]] = {}
    for unit, (parameters, trigger) in again.items():
        imaged = latest(attempts, unit, "phase_shift")
        g2 = imaged.results.get("G2") if imaged is not None else None
        band = g2.kept.band_hz if g2 is not None else None
        by_trigger.setdefault(trigger, {})[unit] = (
            PickingParameters.model_validate(parameters),
            band,
        )
    for trigger, jobs in by_trigger.items():
        pick_windows(run_folder, jobs, config, trigger, workers)


def imaged_windows(run_folder: Path, manifest: RunManifest) -> dict[str, GateResult | None]:
    """The windows with an image to pick, with G2's result: those whose latest image G2 judged
    and did not reject; in a run processed in PAC's pages, every window with an image, a
    person's, which no gate judged (None)."""
    attempts = read_attempts(run_folder)
    if not assistant_run(attempts):
        return {
            window.folder: None
            for window in manifest.windows
            if (run_folder / window.folder / IMAGE_FILE).exists()
        }
    ready: dict[str, GateResult | None] = {}
    for window in manifest.windows:
        attempt = latest(attempts, window.folder, "phase_shift")
        if attempt is None or attempt.status != "succeeded":
            continue
        g2 = attempt.results.get("G2")
        if g2 is not None and g2.verdict != "reject":
            ready[window.folder] = g2
    return ready


def judge_curves(run_id: str, settings: Settings, units: Sequence[str] | None = None) -> QCReport:
    """G3 on the automatic M0 curves of run `run_id` its gates did not judge as they are now
    (PAC's own automatic picks), or on those of `units`, each judged as it is, nothing picked:
    an attempt of the window's picking triggered by "judge"; then G4 over the line. A person's
    curve is left out: verified by them."""
    run_folder = find_run(run_id, settings)
    manifest = load_manifest(run_id, settings)
    config = run_qc_config(run_folder, settings.qc_config)
    attempts = read_attempts(run_folder)
    work = run_work(run_folder, manifest, attempts)
    ready = imaged_windows(run_folder, manifest)
    wanted = (
        [unit for unit in units if work[unit].m0 in ("judged", "unjudged")]
        if units is not None
        else [unit for unit, one in work.items() if one.m0 == "unjudged"]
    )
    for unit in wanted:
        if unit not in ready:
            continue  # its image rejected, or none: nothing to judge the curve on
        folder = run_folder / unit
        image = load_image(folder)
        curve = saved_m0(folder / CURVES_FILE)
        previous = latest(attempts, unit, "picking")
        picking = (
            PickingParameters.model_validate(previous.parameters)
            if previous is not None and previous.parameters
            else config.picking
        )
        g2 = ready[unit]
        started_at = datetime.now(UTC)
        # Judged as it is: no retry of its pick comes.
        g3 = unretried(
            judge_curve(
                unit,
                image,
                pick_of(curve, image) if curve is not None else None,
                config.curve,
                g2.kept.band_hz if g2 is not None else None,
                picking,
                nearest_offset(folder),
                mutable=False,
            )
        )
        append_attempt(
            run_folder,
            Attempt(
                unit=unit,
                stage="picking",
                attempt=len(attempts_of(attempts, unit, "picking")) + 1,
                parameters=picking.model_dump(),
                triggered_by=JUDGED,
                started_at=started_at,
                finished_at=datetime.now(UTC),
                status="succeeded",
                results={g3.gate: g3},
                how="judge",
            ),
        )
    judge_line(run_folder, manifest, config)
    report = build_report(run_id, run_folder, config.budgets, len(manifest.windows))
    write_report(report, run_folder)
    return report

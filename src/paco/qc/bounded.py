"""The bounded agent, PACo's autonomous mode: after the workflow (every pick reviewed by the
model, review.py), the line's flagged stretches worked on and nothing else.

The problems are found without a model, from what the run measured: G3's and G4's flags, labels
the images leave open, an M0 far from both its neighbours', the review relabelling a piece, an M0
picked mostly past its window's reach. The flagged windows are grouped into stretches, a
person's work breaking them, a long one split. Each tool makes a candidate and never writes into
the run: a stretch imaged again in a scratch folder with the ladder's lengths nearest its own,
one shorter and the next longer (the run's records, its settings but the length), labelled with
the line; a composite's stretch never imaged with one length (each of its frequencies has its
own window). A deterministic referee decides which candidates are better: G2, G3 and G4 no
worse; M0 no farther from the neighbour at either of the stretch's edges than a neighbour may
lie; its band and depth shrunk no more than set; M0 closer to its neighbours, or fewer problems
with M0 as close. M0 is compared and measured where each
window resolves it, within three window lengths. With a model (the autonomous mode), the stretch
as it is and the candidates the referee takes are shown to it unlabelled, in an order of their
own: it keeps the stretch or chooses a candidate, and says where M0's ridge stops showing on the
one it chose, M0 cut there. Budgets bound it: the stretches a line, the model's calls and
dollars. Every candidate, its measures, the model's answer and the decision go into agent.json
(an answer taken again for the same candidates: nothing paid twice), the one kept into the QC
log as its windows' attempts (triggered_by "agent")."""

import base64
import hashlib
import io
import json
import random
import shutil
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from datetime import UTC, datetime
from itertools import pairwise
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import anyio
import numpy as np
from openai.types.chat import ChatCompletionMessageParam
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from sigpipe.algorithms.picking.dispersion.curve import longest_reached_wavelength
from sigpipe.algorithms.picking.dispersion.lines import WindowLabels
from sigpipe.algorithms.picking.dispersion.tracking import PickingParameters
from sigpipe.base.dispersion_curve import DispersionCurve, Mode
from sigpipe.masw.modes import WAVE, hand_curves, label_run, labels_said, mode_curves, save_modes
from sigpipe.masw.picks import load_curves
from sigpipe.masw.pipelines import image_of
from sigpipe.masw.presets import ActivePreset, PassivePreset, apply_overrides, resolve_preset
from sigpipe.masw.profiles import load_profile
from sigpipe.masw.quality.curve import pick_of
from sigpipe.masw.runs import (
    RunManifest,
    find_run,
    load_image,
    load_manifest,
    start_worker,
    xmid_of,
)
from sigpipe.masw.runs.processing import GEOMETRIES, RECORDS_FOLDER
from sigpipe.masw.runs.stopping import finished
from sigpipe.masw.runs.writing import write_atomic
from sigpipe.masw.windows import MASWParameters, MASWWindow, apply_exclusions
from sigpipe.masw.windows.building import build_windows
from sigpipe.transformers import Save
from sigpipe.workers import one_thread_each

from paco import prompts, stopping
from paco.llm.protocol import ChatModel, Filled
from paco.qc.attempts import invalidate
from paco.qc.coherence import nearest_offset
from paco.qc.g2_image import judge_image
from paco.qc.g3_curve import judge_curve, unretried
from paco.qc.log import append_attempt, attempts_of, read_attempts
from paco.qc.models import Attempt, GateResult, Stage
from paco.qc.origin import run_work
from paco.qc.review import ReviewError, distance, draw
from paco.qc.segments import sized_slicing
from paco.settings import Settings

if TYPE_CHECKING:
    from paco.qc.config import QCConfig

AGENT_FILE = "agent.json"
SCRATCH = "agent_candidates"  # in the run folder, while a stretch is tried
AGENT = "agent"  # an agent's attempt: its trigger and its way
IMAGE_FILES = ("DispersionImage_0000.hdf5", "DispersionImage_0000.png", "window.json")
COMPOSITE = "composite.json"  # a composite window's rungs, in its folder
# G3's verdicts, the better the higher: what a referee of a window's pick compares.
RANK = {"reject": 0, "retry": 1, "pass": 2}
REVIEWED = "the review relabelled a piece"
# The rows the model is shown: the stretch as it is and the candidates, in an order of their own.
ROWS = "ABCD"
# Dollars a million tokens (prompt, completion), for the budget: Claude's, PAC's default
# provider; another provider's model taken at Opus 5's, a model on the user's server free.
PRICES: dict[str, tuple[float, float]] = {
    "claude-fable-5-2": (8.0, 40.0),
    "claude-opus-5-5": (4.0, 20.0),
    "claude-opus-5": (5.0, 25.0),
    "claude-sonnet-5-5": (2.0, 10.0),
    "claude-sonnet-5": (2.0, 10.0),
    "claude-haiku-5-5": (0.1, 0.5),
}
UNKNOWN_PRICE = (5.0, 25.0)

# A window's M0: its frequencies and velocities by frequency, and its window's reach (m).
type Curve = tuple[np.ndarray, np.ndarray, float | None]


class BoundedRules(BaseModel):
    """What the agent works on and how far, what its referee takes as better, and how many
    calls its model may take."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    stretches: int = Field(default=8, ge=0, description="Stretches worked on at most a line.")
    longest: int = Field(default=8, ge=1, description="Windows a stretch: a longer one split.")
    line_share: float = Field(
        default=0.6,
        ge=0,
        le=1,
        description="The line's share flagged from which its window length is tried first, "
        "the whole line one stretch (0: never).",
    )
    gap: int = Field(default=1, ge=0, description="Unflagged windows a stretch spans between.")
    jump: float = Field(default=0.1, gt=0, description="M0 this far from both neighbours: flagged.")
    open_margin: float = Field(default=1.0, ge=0, description="A label under it: flagged.")
    beyond: float = Field(
        default=0.5, ge=0, le=1, description="M0's share past three window lengths: flagged."
    )
    menu: int = Field(default=3, ge=1, le=3, description="Window lengths tried a stretch.")
    better: float = Field(
        default=0.1, ge=0, description="M0's distance to its neighbours cut at least this much."
    )
    band_loss: float = Field(
        default=0.1, ge=0, description="M0's median lowest frequency may rise this share."
    )
    depth_loss: float = Field(
        default=0.15, ge=0, description="M0's median longest wavelength may fall this share."
    )
    calls: int = Field(default=30, ge=0, description="The model's calls at most a line.")


@dataclass(frozen=True)
class Stretch:
    """Flagged windows next to each other along the line, and why each was flagged."""

    units: tuple[str, ...]
    reasons: Mapping[str, tuple[str, ...]]


@dataclass(frozen=True)
class Chooser:
    """The model that chooses among a stretch's versions: its chat (made when first asked), its
    name, the line's facts it reads, its prices (dollars a million prompt and completion
    tokens) and the dollars it may spend on a line."""

    chat: Callable[[], ChatModel]
    model: str
    facts: str
    prices: tuple[float, float]
    dollars: float


def prices_of(provider: str, model: str) -> tuple[float, float]:
    """A model's prices for the budget: none on the user's own server."""
    return (0.0, 0.0) if provider == "server" else PRICES.get(model, UNKNOWN_PRICE)


@dataclass
class Measures:
    """A stretch's state: M0's distance to the neighbour outside each of its edges and along it
    (where both windows resolve it), its median lowest frequency and longest wavelength there,
    the problems the finder counts on it, and its gates' verdicts (G4's of its neighbours too)."""

    edges: dict[str, float] = field(default_factory=dict[str, float])
    along: float | None = None
    fmin: float | None = None
    depth: float | None = None
    flags: int = 0
    g2: dict[str, str] = field(default_factory=dict[str, str])
    g3: dict[str, str] = field(default_factory=dict[str, str])
    g4: dict[str, str] = field(default_factory=dict[str, str])

    def said(self) -> dict[str, Any]:
        return {
            "edges": {side: round(one, 4) for side, one in self.edges.items()},
            "along": None if self.along is None else round(self.along, 4),
            "fmin_hz": None if self.fmin is None else round(self.fmin, 2),
            "depth_m": None if self.depth is None else round(self.depth, 1),
            "flags": self.flags,
            "g2": self.g2,
            "g3": self.g3,
            "g4": self.g4,
        }


class LowEnd(BaseModel):
    model_config = ConfigDict(extra="forbid")

    xmid: float = Field(description="The window's xmid (m), as its title says.")
    m0_from_hz: float = Field(description="The lowest frequency where M0's ridge still shows.")


class StretchForm(BaseModel):
    """The model's choice: why first (a form does not think), the row, M0's low ends on it."""

    model_config = ConfigDict(extra="forbid")

    why: str = Field(description="What the rows show: one or two sentences.")
    best: Literal["A", "B", "C", "D"] = Field(
        description="The row whose picks follow M0's ridge best."
    )
    low_ends: list[LowEnd] = Field(
        description="On the chosen row, each window whose M0 is picked below where its ridge "
        "shows; else none."
    )


SCHEMA: dict[str, Any] = StretchForm.model_json_schema()


def _m0_of(curves: Sequence[DispersionCurve]) -> Curve | None:
    curve = next((one for one in curves if one.mode.number == 0), None)
    if curve is None:
        return None
    fs, vs = np.asarray(curve.fs, float), np.asarray(curve.vs, float)
    order = np.argsort(fs)
    return fs[order], vs[order], longest_reached_wavelength(curve.acquisition)


def _m0(folder: Path) -> Curve | None:
    """A window's saved M0; None without one."""
    curves = load_curves(folder)
    return _m0_of(list(curves) if curves is not None else [])


def _resolved(curve: Curve) -> tuple[np.ndarray, np.ndarray]:
    """M0's points its window resolves: within its reach."""
    fs, vs, reach = curve
    if not reach:
        return fs, vs
    keep = vs / fs <= reach
    return fs[keep], vs[keep]


def _apart(a: Curve | None, b: Curve | None) -> float | None:
    """How far window a's M0 lies from window b's, where both resolve it (review's distance);
    None when either resolves none of it."""
    if a is None or b is None:
        return None
    ra, rb = _resolved(a), _resolved(b)
    if not ra[0].size or not rb[0].size:
        return None
    return distance(ra, rb)


def _latest(attempts: Sequence[Attempt], unit: str, stage: Stage) -> Attempt | None:
    done = [one for one in attempts_of(attempts, unit, stage) if one.status == "succeeded"]
    return done[-1] if done else None


def _open(modes: Mapping[str, Any], rules: BoundedRules) -> list[str]:
    """The labels a pick's modes (labels_said's) leave open."""
    return [
        f"{label}'s label left open (margin {margin:g})"
        for label, said in modes.items()
        if isinstance(said, Mapping)
        and isinstance(margin := said.get("margin"), int | float)  # pyright: ignore[reportUnknownMemberType]
        and margin < rules.open_margin
    ]


def _curve_flags(
    order: Sequence[str], m0: Mapping[str, Curve | None], i: int, rules: BoundedRules
) -> list[str]:
    """Window i's M0 far from both neighbours', or mostly past its reach."""
    here = m0.get(order[i])
    if here is None:
        return []
    flags: list[str] = []
    far = [
        d
        for j in (i - 1, i + 1)
        if 0 <= j < len(order) and (d := _apart(here, m0.get(order[j]))) is not None
    ]
    if far and min(far) > rules.jump:
        flags.append(f"M0 {100 * min(far):.0f} % from both neighbours")
    reach = here[2]
    if reach:
        past = float(np.mean(here[1] / here[0] > reach))
        if past > rules.beyond:
            flags.append(f"M0 {100 * past:.0f} % past its window's reach")
    return flags


def window_flags(
    run_folder: Path, order: Sequence[str], attempts: Sequence[Attempt], rules: BoundedRules
) -> dict[str, list[str]]:
    """Why each window of `order` is flagged (none: not flagged), from what the run measured."""
    m0 = {unit: _m0(run_folder / unit) for unit in order}
    flags: dict[str, list[str]] = {}
    for i, unit in enumerate(order):
        found: list[str] = []
        pick = _latest(attempts, unit, "picking")
        if pick is not None:
            for gate in ("G3", "G4"):
                result = pick.results.get(gate)
                if result is not None and result.verdict != "pass":
                    names = ", ".join(one.name for one in result.flags) or result.verdict
                    found.append(f"{gate} {result.verdict}: {names}")
            found += _open(pick.inputs.get("modes") or {}, rules)
            review = pick.inputs.get("review") or {}
            if any(one.get("verdict") != "keep" for one in review.get("pieces", ())):
                found.append(REVIEWED)
        flags[unit] = found + _curve_flags(order, m0, i, rules)
    return flags


def _trimmed(group: Sequence[str], flags: Mapping[str, Sequence[str]]) -> list[str]:
    """A group without the unflagged windows at its ends."""
    marked = [i for i, unit in enumerate(group) if flags.get(unit)]
    return list(group[marked[0] : marked[-1] + 1]) if marked else []


def stretches_of(
    order: Sequence[str],
    flags: Mapping[str, Sequence[str]],
    frozen: Sequence[str],
    rules: BoundedRules,
) -> list[Stretch]:
    """The flagged windows grouped along the line (up to `gap` unflagged ones between), a
    person's work breaking them, a group longer than `longest` split evenly; the most flagged
    first, at most `stretches`."""
    groups: list[list[str]] = []
    run: list[str] = []
    quiet = 0
    for unit in order:
        if unit in frozen:
            groups.append(run)
            run, quiet = [], 0
            continue
        if flags.get(unit):
            run.append(unit)
            quiet = 0
        elif run:
            quiet += 1
            if quiet > rules.gap:
                groups.append(run)
                run, quiet = [], 0
            else:
                run.append(unit)
    groups.append(run)
    parts: list[list[str]] = []
    for group in (_trimmed(one, flags) for one in groups):
        if not group:
            continue
        pieces = -(-len(group) // rules.longest)
        size = -(-len(group) // pieces)
        parts += [
            kept
            for k in range(0, len(group), size)
            if (kept := _trimmed(group[k : k + size], flags))
        ]
    ranked = sorted(
        parts, key=lambda group: (-sum(len(flags.get(u, ())) for u in group), xmid_of(group[0]))
    )
    return [
        Stretch(units=tuple(group), reasons={u: tuple(flags.get(u, ())) for u in group})
        for group in ranked[: rules.stretches]
    ]


def menu(
    run_folder: Path,
    manifest: RunManifest,
    stretch: Stretch,
    rules: BoundedRules,
    ladder: Sequence[int],
) -> list[int]:
    """The window lengths a stretch is tried with: the ladder's nearest its own, the next
    shorter and the next longer ones, `menu` in all, within half the line's receivers; none for
    a composite's stretch, whose every frequency has its own window (one length would undo
    it)."""
    if any((run_folder / unit / COMPOSITE).exists() for unit in stretch.units):
        return []
    own = int(manifest.preset.masw.length)
    most = max(5, manifest.profile.n_receivers // 2)
    lengths = sorted({length for length in ladder if length <= most})
    shorter = [length for length in lengths if length < own][-1:]
    longer = [length for length in lengths if length > own]
    return (shorter + longer)[: rules.menu]


def _candidate(
    run_folder: Path,
    manifest: RunManifest,
    settings: Settings,
    config: QCConfig,
    stretch: Stretch,
    length: int,
    scratch: Path,
) -> dict[str, Path] | None:
    """The stretch's windows imaged with windows of `length` receivers, in `scratch`, as the run
    images them but for the length (a passive line's segments sized for it), in up to the
    settings' workers: those such a window fits, the longest run of them along the stretch;
    None when it holds under half of the stretch."""
    workers = settings.workers
    profile = load_profile(manifest.profile.name, settings)
    changes: dict[str, Any] = {"masw": {"length": length, "step": 1}}
    if str(manifest.preset.mode) == "passive":
        changes = {
            **changes,
            **sized_slicing(length, profile, config.segments, config.signal.vg_min),
        }
    preset = resolve_preset(apply_overrides(manifest.preset, changes), profile)
    masw = preset.masw
    built = build_windows(
        profile,
        MASWParameters(length=length, step=1, distance_min=masw.distance_min,
                       distance_max=masw.distance_max),
    )  # fmt: skip
    by_xmid = {}
    for window in built:
        kept = apply_exclusions(window, manifest.exclusions, GEOMETRIES[preset.mode])
        if kept is not None:
            by_xmid[round(kept.xmid, 2)] = kept
    runs: list[list[str]] = [[]]
    for unit in stretch.units:
        if round(xmid_of(unit), 2) in by_xmid:
            runs[-1].append(unit)
        elif runs[-1]:
            runs.append([])
    fitting = max(runs, key=len)
    if 2 * len(fitting) < len(stretch.units):
        return None
    scratch.mkdir(parents=True, exist_ok=True)
    shutil.copy2(run_folder / "run.json", scratch / "run.json")
    records = run_folder / RECORDS_FOLDER
    jobs = {unit: (by_xmid[round(xmid_of(unit), 2)], scratch / unit) for unit in fitting}
    if workers <= 1 or len(jobs) <= 1:
        for window, folder in jobs.values():
            _imaged(preset, window, records, folder)
    else:
        one_thread_each()  # the workers are the cores the images take
        with ProcessPoolExecutor(
            max_workers=min(workers, len(jobs)), initializer=start_worker, initargs=(scratch,)
        ) as executor:
            futures = {
                executor.submit(_imaged, preset, window, records, folder): unit
                for unit, (window, folder) in jobs.items()
            }
            for future in finished(executor, futures, stopping.current(), kill=False):
                future.result()
    return {unit: folder for unit, (_, folder) in jobs.items()}


def _imaged(
    preset: ActivePreset | PassivePreset, window: MASWWindow, records: Path, folder: Path
) -> None:
    """A candidate's window imaged from the run's records and saved in `folder`."""
    image = image_of(preset, window, records)
    Save(folder_path=folder).transform([image])
    write_atomic(folder / "window.json", window.model_dump_json(indent=2))


def _g4(
    run_folder: Path,
    manifest: RunManifest,
    attempts: Sequence[Attempt],
    config: QCConfig,
    replaced: Mapping[str, tuple[DispersionCurve | None, str]],
) -> dict[str, str]:
    """G4's verdicts over the line as judge_line gives them, the windows of `replaced` with
    their M0 and G3 verdict there: what a candidate would make of the line."""
    from sigpipe.masw.quality.line import Series

    from paco.qc.g4_profile import LINE, judge_profile
    from paco.qc.judging import saved_m0

    work = run_work(run_folder, manifest, attempts)
    curves: list[Series] = []
    trusted: set[str] = set()
    without: list[float] = []
    for window in manifest.windows:
        state = work[window.folder].m0
        if window.folder in replaced:
            curve, g3 = replaced[window.folder]
            curve = curve if g3 != "reject" else None
        else:
            picked = _latest(attempts, window.folder, "picking")
            g3 = picked.results.get("G3") if picked else None
            judged = state == "judged" and g3 is not None and g3.verdict != "reject"
            curve = (
                saved_m0(run_folder / window.folder / "DispersionCurves_0000.csv")
                if state == "user" or judged
                else None
            )
        if curve is None:
            without.append(window.xmid)
            continue
        curves.append(Series.from_curve(window.folder, window.xmid, curve))
        if state == "user":
            trusted.add(window.folder)
    results = judge_profile(curves, config.profile, without, frozenset(trusted))
    return {one.unit: one.verdict for one in results if one.unit != LINE}


def _around(order: Sequence[str], units: Sequence[str]) -> list[str]:
    """`units` and the window each side of them along the line."""
    first, last = order.index(units[0]), order.index(units[-1])
    return list(order[max(0, first - 1) : last + 2])


def _measured(
    order: Sequence[str],
    units: Sequence[str],
    m0: Mapping[str, Curve | None],
    problems: Mapping[str, int],
    gates: tuple[Mapping[str, str], Mapping[str, str], Mapping[str, str]],
) -> Measures:
    """The measures of the stretch `units` with the line's M0 `m0` (its windows' as tried), the
    problems found on each of its windows and its gates' verdicts (G2, G3, G4)."""
    first, last = order.index(units[0]), order.index(units[-1])
    edges: dict[str, float] = {}
    for side, inside, outside in (("left", first, first - 1), ("right", last, last + 1)):
        if 0 <= outside < len(order):
            d = _apart(m0.get(order[inside]), m0.get(order[outside]))
            if d is not None:
                edges[side] = d
    pairs = [d for x, y in pairwise(units) if (d := _apart(m0.get(x), m0.get(y))) is not None]
    held = [
        resolved
        for unit in units
        if (curve := m0.get(unit)) is not None and (resolved := _resolved(curve))[0].size
    ]
    g2, g3, g4 = gates
    return Measures(
        edges=edges,
        along=float(np.median(pairs)) if pairs else None,
        fmin=float(np.median([fs.min() for fs, _ in held])) if held else None,
        depth=float(np.median([(vs / fs).max() for fs, vs in held])) if held else None,
        flags=sum(problems.get(unit, 0) for unit in units),
        g2={unit: g2.get(unit, "none") for unit in units},
        g3={unit: g3.get(unit, "none") for unit in units},
        g4={unit: g4.get(unit, "none") for unit in _around(order, units)},
    )


def _problems(
    order: Sequence[str],
    units: Sequence[str],
    m0: Mapping[str, Curve | None],
    gates: tuple[Mapping[str, str], Mapping[str, str]],
    modes: Mapping[str, Mapping[str, Any]],
    rules: BoundedRules,
) -> dict[str, int]:
    """The problems the finder counts on each window of `units`, its curves `m0` and G3's and
    G4's verdicts as tried: a gate not passing, a label left open, M0 far or past its reach (a
    review's relabelling is not one: it is no candidate's)."""
    g3, g4 = gates
    found: dict[str, int] = {}
    for unit in units:
        i = order.index(unit)
        count = sum(gate.get(unit, "pass") not in ("pass", "none") for gate in (g3, g4))
        count += len(_open(modes.get(unit, {}), rules)) + len(_curve_flags(order, m0, i, rules))
        found[unit] = count
    return found


def _score(measures: Measures) -> float:
    """How far the stretch's M0 lies from its neighbours: its edges' and along it, the mean."""
    values = [*measures.edges.values(), *([measures.along] if measures.along is not None else [])]
    return float(np.mean(values)) if values else float("inf")


def _count(found: Mapping[str, str], verdict: str) -> int:
    return sum(one == verdict for one in found.values())


def _no_worse(now: Mapping[str, str], then: Mapping[str, str]) -> bool:
    passed = _count(now, "pass") >= _count(then, "pass")
    return passed and _count(now, "reject") <= _count(then, "reject")


def referee(current: Measures, candidate: Measures, rules: BoundedRules) -> tuple[bool, str]:
    """Whether a candidate is better than the stretch as it is, and why (the first rule it
    fails, or what it does better)."""
    for gate in ("g2", "g3", "g4"):
        if not _no_worse(getattr(candidate, gate), getattr(current, gate)):
            return False, f"{gate.upper()} worse"
    for side, old in current.edges.items():
        new = candidate.edges.get(side)
        if new is None:
            return False, f"M0 no longer compared with its {side} neighbour"
        if new > max(old, rules.jump) + 1e-9:
            return False, (
                f"M0 farther from its {side} neighbour ({100 * old:.1f} % to {100 * new:.1f} %)"
            )
    if current.fmin and candidate.fmin and candidate.fmin > current.fmin * (1 + rules.band_loss):
        return False, f"M0's band shrank (from {current.fmin:.1f} to {candidate.fmin:.1f} Hz)"
    if (
        current.depth
        and candidate.depth
        and candidate.depth < current.depth * (1 - rules.depth_loss)
    ):
        return False, f"M0's depth shrank ({current.depth:.0f} to {candidate.depth:.0f} m)"
    before, after = _score(current), _score(candidate)
    said = f"{100 * before:.1f} % to {100 * after:.1f} %" if np.isfinite(before + after) else ""
    if after < before * (1 - rules.better) and candidate.flags <= current.flags:
        return True, f"M0 closer to its neighbours ({said})"
    if candidate.flags > current.flags:
        return False, f"more problems ({current.flags} to {candidate.flags})"
    if candidate.flags < current.flags:
        # Fewer problems never bought with M0 farther from its neighbours: continuity first.
        if after <= before * (1 + rules.better):
            return True, (
                f"fewer problems ({current.flags} to {candidate.flags})"
                + (f", M0 as close to its neighbours ({said})" if said else "")
            )
        return False, f"fewer problems, but M0 farther from its neighbours ({said})"
    return False, f"M0 not closer enough to its neighbours ({said or 'not compared'})"


def improve_line(
    run_id: str, settings: Settings, config: QCConfig, chooser: Chooser | None = None
) -> list[dict[str, Any]]:
    """The run's flagged stretches worked on (see the module): the whole line first when most
    of it is flagged (its window length the problem), then its stretches; `chooser` the model
    choosing among the candidates the referee takes (none: the referee's best). What was done,
    as agent.json keeps it."""
    run_folder = find_run(run_id, settings)
    manifest = load_manifest(run_id, settings)
    rules = config.bounded
    order = sorted(
        (w.folder for w in manifest.windows if (run_folder / w.folder / IMAGE_FILES[0]).exists()),
        key=xmid_of,
    )
    path = run_folder / AGENT_FILE
    earlier = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    agent = _Agent(
        run_folder=run_folder,
        manifest=manifest,
        settings=settings,
        config=config,
        picking=PickingParameters.model_validate(config.picking.model_dump()),
        order=order,
        chooser=chooser,
        answers=dict(earlier.get("answers", {})),
        attempts=read_attempts(run_folder),
    )
    work = run_work(run_folder, manifest, agent.attempts)
    frozen = [unit for unit in order if unit in work and work[unit].frozen]
    flags = window_flags(run_folder, order, agent.attempts, rules)
    done: list[dict[str, Any]] = []
    free = [unit for unit in order if unit not in frozen]
    flagged = [unit for unit in free if flags.get(unit)]
    if (
        rules.stretches
        and free
        and rules.line_share
        and len(flagged) >= rules.line_share * len(free)
    ):
        whole = Stretch(units=tuple(free), reasons={u: tuple(flags[u]) for u in flagged})
        done.append(agent.work(0, whole, whole=True))
        if done[-1]["kept"] is not None:
            flags = window_flags(run_folder, order, agent.attempts, rules)
    for stretch in stretches_of(order, flags, frozen, rules)[: rules.stretches - len(done)]:
        done.append(agent.work(len(done), stretch, whole=False))
    shutil.rmtree(run_folder / SCRATCH, ignore_errors=True)
    summary: dict[str, Any] = {"at": datetime.now(UTC).isoformat(), "stretches": done}
    if chooser is not None:
        summary["model"] = chooser.model
        summary["spent"] = {**agent.spent, "dollars": round(agent.spent["dollars"], 4)}
        summary["budget"] = {"calls": rules.calls, "dollars": chooser.dollars}
    summary["answers"] = agent.answers
    write_atomic(path, json.dumps(summary, indent=1))
    return done


@dataclass
class _Agent:
    """The agent at work on a run: what it reads, the model's answers kept, what it spent."""

    run_folder: Path
    manifest: RunManifest
    settings: Settings
    config: QCConfig
    picking: PickingParameters
    order: list[str]
    chooser: Chooser | None
    answers: dict[str, Any]
    attempts: Sequence[Attempt]
    spent: dict[str, Any] = field(
        default_factory=lambda: {
            "calls": 0,
            "dollars": 0.0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
        }
    )

    def work(self, k: int, stretch: Stretch, whole: bool) -> dict[str, Any]:
        """Stretch `stretch` (the whole line: `whole`) worked on: its candidates tried, the
        referee's and the model's choice written into the run; its record."""
        rules = self.config.bounded
        record: dict[str, Any] = {
            "units": list(stretch.units),
            "xmids": [xmid_of(stretch.units[0]), xmid_of(stretch.units[-1])],
            "line": whole,
            "reasons": {u: list(r) for u, r in stretch.reasons.items() if r},
            "candidates": [],
            "kept": None,
        }
        chooser = self.chooser
        if chooser is not None and (
            self.spent["calls"] >= rules.calls or self.spent["dollars"] >= chooser.dollars
        ):
            record["why"] = "the model's budget for the line spent"
            return record
        line = _Line.of(self.run_folder, self.manifest, self.order, self.attempts, self.config,
                        rules)  # fmt: skip
        record["current"] = line.measures(stretch.units).said()
        finalists: list[dict[str, Any]] = []
        lengths = menu(self.run_folder, self.manifest, stretch, rules,
                       self.config.coherence.lengths)  # fmt: skip
        if not lengths:
            record["why"] = "no window length to try: a composite keeps each frequency's window"
            return record
        for length in lengths:
            scratch = self.run_folder / SCRATCH / f"s{k}_{length}"
            folders = _candidate(self.run_folder, self.manifest, self.settings, self.config,
                                 stretch, length, scratch)  # fmt: skip
            if folders is None:
                record["candidates"].append(
                    {"length": length, "kept": False, "why": "does not fit"}
                )
                continue
            tried = _tried(self.run_folder, self.order, folders, self.config, self.picking,
                           self.manifest)  # fmt: skip
            units = list(folders)
            measures = line.measures(units, tried)
            kept, why = referee(line.measures(units), measures, rules)
            record["candidates"].append(
                {
                    "length": length,
                    "units": units,
                    "measures": measures.said(),
                    "kept": kept,
                    "why": why,
                }
            )
            if kept:
                finalists.append({**tried, "length": length, "units": units,
                                  "measures": measures, "why": why})  # fmt: skip
        what = "the line" if whole else "the stretch"
        if not finalists:
            record["why"] = "no candidate better"
            return record
        if chooser is None:
            best = min(finalists, key=lambda one: _score(one["measures"]))
            low_ends: dict[str, float] = {}
            record["why"] = f"{what} imaged with {best['length']} receivers: {best['why']}"
        else:
            playing = [u for u in stretch.units if any(u in one["units"] for one in finalists)]
            columns = _sample(playing, rules.longest) if whole else _around(self.order, playing)
            chosen, low_ends, said = _choose(chooser, self.run_folder, columns, playing, stretch,
                                             finalists, self.answers, self.spent)  # fmt: skip
            record["model"] = said
            if chosen is None:
                record["why"] = f"the model kept {what} as it is: {said['why']}"
                return record
            best = chosen
            record["why"] = (
                f"{what} imaged with {best['length']} receivers: {best['why']}; the model "
                f"chose it: {said['why']}"
            )
        _apply(self.run_folder, best, low_ends, self.config, self.picking, self.manifest,
               self.attempts, record)  # fmt: skip
        record["kept"] = best["length"]
        self.attempts = read_attempts(self.run_folder)
        return record


def _sample(units: Sequence[str], most: int) -> list[str]:
    """At most `most` of `units`, spread evenly along them, the ends included."""
    if len(units) <= most:
        return list(units)
    picks = np.unique(np.round(np.linspace(0, len(units) - 1, most)).astype(int))
    return [units[int(i)] for i in picks]


@dataclass
class _Line:
    """The line as it is: its windows' M0, G2's, G3's and G4's verdicts, its labels' modes."""

    order: Sequence[str]
    m0: dict[str, Curve | None]
    g2: dict[str, str]
    g3: dict[str, str]
    g4: dict[str, str]
    modes: dict[str, dict[str, Any]]
    rules: BoundedRules
    g4_with: Callable[[Mapping[str, tuple[DispersionCurve | None, str]]], dict[str, str]]

    @classmethod
    def of(
        cls,
        run_folder: Path,
        manifest: RunManifest,
        order: Sequence[str],
        attempts: Sequence[Attempt],
        config: QCConfig,
        rules: BoundedRules,
    ) -> _Line:
        picks = {unit: _latest(attempts, unit, "picking") for unit in order}

        def g4_with(replaced: Mapping[str, tuple[DispersionCurve | None, str]]) -> dict[str, str]:
            return _g4(run_folder, manifest, attempts, config, replaced)

        return cls(
            order=order,
            m0={unit: _m0(run_folder / unit) for unit in order},
            g2={u: _verdict(_latest(attempts, u, "phase_shift"), "G2") for u in order},
            g3={u: _verdict(picks[u], "G3") for u in order},
            g4=g4_with({}),
            modes={
                u: dict((pick.inputs.get("modes") or {}) if (pick := picks[u]) else {})
                for u in order
            },
            rules=rules,
            g4_with=g4_with,
        )

    def measures(self, units: Sequence[str], tried: Mapping[str, Any] | None = None) -> Measures:
        """The stretch `units` measured as it is, or with the candidate `tried` in place."""
        if tried is None:
            m0, g2, g3, g4, modes = self.m0, self.g2, self.g3, self.g4, self.modes
        else:
            m0 = {**self.m0, **tried["m0"]}
            g2, g3 = {**self.g2, **tried["g2"]}, {**self.g3, **tried["g3"]}
            modes = {**self.modes, **{u: said["modes"] for u, said in tried["labels"].items()}}
            g4 = self.g4_with(
                {u: (_m0_curve(tried["curves"][u]), tried["g3"][u]) for u in tried["curves"]}
            )
        problems = _problems(self.order, units, m0, (g3, g4), modes, self.rules)
        return _measured(self.order, units, m0, problems, (g2, g3, g4))


def _m0_curve(curves: Sequence[DispersionCurve]) -> DispersionCurve | None:
    return next((one for one in curves if one.mode.number == 0), None)


def _verdict(attempt: Attempt | None, gate: str) -> str:
    result = attempt.results.get(gate) if attempt is not None else None
    return result.verdict if result is not None else "none"


def _judged(
    unit: str,
    folder: Path,
    labels: WindowLabels,
    config: QCConfig,
    picking: PickingParameters,
    mode: str,
    low_end: float | None = None,
) -> tuple[list[DispersionCurve], GateResult, GateResult]:
    """A candidate window's curves from its labels (M0 from `low_end` up), G2 on its image and
    G3 on its M0."""
    image = load_image(folder)
    curves = mode_curves(
        folder, labels, picking.wavelength_step, (picking.fmin, picking.fmax),
        {0: low_end} if low_end is not None else None,
    )  # fmt: skip
    g2 = judge_image(unit, image, config.image, None, mode)
    m0 = _m0_curve(curves)
    g3 = unretried(
        judge_curve(unit, image, pick_of(m0, image) if m0 is not None else None, config.curve,
                    g2.kept.band_hz, picking, nearest_offset(folder), mutable=False,
                    labelled=True)
    )  # fmt: skip
    return curves, g2, g3


def _tried(
    run_folder: Path,
    order: Sequence[str],
    folders: Mapping[str, Path],
    config: QCConfig,
    picking: PickingParameters,
    manifest: RunManifest,
) -> dict[str, Any]:
    """A candidate labelled with the line (its windows in place of the stretch's) and judged:
    its windows' labels, curves, M0, G2 and G3."""
    anchors = {unit: hand_curves(run_folder / unit, None) for unit in order}
    paths = [folders.get(unit, run_folder / unit) for unit in order]
    labels = label_run(paths, config.modes, anchors)
    found: dict[str, Any] = {key: {} for key in
                             ("window_labels", "labels", "curves", "m0", "g2", "g3", "results")}  # fmt: skip
    found["folders"] = dict(folders)
    mode = str(manifest.preset.mode)
    for unit, folder in folders.items():
        curves, g2, g3 = _judged(unit, folder, labels[unit], config, picking, mode)
        found["window_labels"][unit] = labels[unit]
        found["labels"][unit] = labels_said(labels[unit])
        found["curves"][unit] = curves
        found["m0"][unit] = _m0_of(curves)
        found["g2"][unit], found["g3"][unit] = g2.verdict, g3.verdict
        found["results"][unit] = (g2, g3)
    return found


def _key(stretch: Stretch, rows: Sequence[Mapping[str, Any] | None]) -> str:
    """What the model's choice of a stretch rests on: its windows and every row's M0 curves."""
    said = [
        {"length": None if row is None else row["length"],
         "m0": {} if row is None else {u: [np.round(m0[0], 2).tolist(), np.round(m0[1], 1).tolist()]
                                       for u, m0 in row["m0"].items() if m0 is not None}}
        for row in rows
    ]  # fmt: skip
    text = json.dumps({"units": list(stretch.units), "rows": said}, sort_keys=True)
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def _choose(
    chooser: Chooser,
    run_folder: Path,
    columns: Sequence[str],
    units: Sequence[str],
    stretch: Stretch,
    finalists: Sequence[dict[str, Any]],
    answers: dict[str, Any],
    spent: dict[str, Any],
) -> tuple[dict[str, Any] | None, dict[str, float], dict[str, Any]]:
    """The model's choice between the stretch as it is and the candidates `finalists`, shown
    unlabelled in an order the stretch sets, its windows `columns` (those of `units` the
    candidates change, those beside them as they are): the candidate chosen (None: as it is),
    M0's low ends on it by window, and what was asked and said. An answer kept for the same rows
    is taken again (nothing paid); a new one counted in `spent`."""
    rows: list[dict[str, Any] | None] = [None, *finalists]
    key = _key(stretch, rows)
    shuffled = list(range(len(rows)))
    random.Random(key).shuffle(shuffled)
    kept = answers.get(key)
    if kept is not None:
        form = StretchForm.model_validate(kept["form"])
        replayed = True
    else:
        png = _strip(run_folder, columns, units, [rows[i] for i in shuffled])
        form, fills = anyio.run(_ask, chooser, png, len(rows))
        prompt_tokens = sum(one.prompt_tokens or 0 for one in fills)
        completion_tokens = sum(one.completion_tokens or 0 for one in fills)
        dollars = (prompt_tokens * chooser.prices[0] + completion_tokens * chooser.prices[1]) / 1e6
        spent["calls"] += len(fills)
        spent["dollars"] += dollars
        spent["prompt_tokens"] += prompt_tokens
        spent["completion_tokens"] += completion_tokens
        kept = {"at": datetime.now(UTC).isoformat(), "model": chooser.model,
                "form": form.model_dump(mode="json"),
                "tokens": {"prompt": prompt_tokens, "completion": completion_tokens},
                "dollars": round(dollars, 5)}  # fmt: skip
        answers[key] = kept
        replayed = False
    shown = {ROWS[j]: rows[i] for j, i in enumerate(shuffled)}
    chosen = shown.get(form.best)
    said: dict[str, Any] = {
        "rows": {letter: "as it is" if row is None else row["length"] for letter, row in shown.items()},
        "best": form.best,
        "why": form.why,
        "low_ends": [one.model_dump(mode="json") for one in form.low_ends],
        "tokens": kept["tokens"],
        "dollars": kept["dollars"],
        "replayed": replayed,
    }  # fmt: skip
    if chosen is None:
        return None, {}, said
    by_xmid = {round(xmid_of(u), 2): u for u in chosen["units"] if u in columns}
    low_ends = {
        unit: float(one.m0_from_hz)
        for one in form.low_ends
        if (unit := by_xmid.get(round(one.xmid, 2))) is not None
    }
    return chosen, low_ends, said


def _strip(
    run_folder: Path,
    columns: Sequence[str],
    units: Sequence[str],
    rows: Sequence[Mapping[str, Any] | None],
) -> bytes:
    """The stretch's versions, a row each (the stretch as it is: None), its windows `columns`
    along the line, those not of `units` (its neighbours) the same in every row; the picks as
    PAC draws them; a PNG."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    outside = set(columns) - set(units)
    shown = [
        [
            (row["folders"][unit], row["curves"][unit])
            if row is not None and unit in row["folders"]
            else (run_folder / unit, list(load_curves(run_folder / unit) or ()))
            for unit in columns
        ]
        for row in rows
    ]
    # The picks' band, the same on every image: M0's lobe large enough to read.
    highest = [float(np.max(one.fs)) for line in shown for _, curves in line for one in curves]
    fmax = min(100.0, 1.15 * max(highest)) if highest else 100.0
    figure, axes = plt.subplots(
        len(rows), len(columns), figsize=(1.9 * len(columns), 1.7 * len(rows) + 0.4), dpi=80,
        squeeze=False,
    )  # fmt: skip
    for r, line in enumerate(shown):
        for c, (unit, (folder, curves)) in enumerate(zip(columns, line, strict=True)):
            ax = axes[r][c]
            picks = {one.mode.number: (np.asarray(one.fs), np.asarray(one.vs)) for one in curves}
            draw(ax, folder, picks, fmax)
            ax.tick_params(labelsize=5, length=2)
            if r == 0:
                ax.set_title(f"xmid {xmid_of(unit):g} m" + (" (neighbour)" if unit in outside
                             else ""), fontsize=6)  # fmt: skip
            if c == 0:
                ax.annotate(ROWS[r], (-0.5, 0.5), xycoords="axes fraction", fontsize=14,
                            fontweight="bold", va="center", ha="center")  # fmt: skip
    figure.supxlabel("Frequency (Hz)", fontsize=7)
    figure.supylabel("Phase velocity (m/s)", fontsize=7, x=0.002)
    figure.tight_layout(rect=(0.03, 0, 1, 1))
    buffer = io.BytesIO()
    figure.savefig(buffer, format="png")
    plt.close(figure)
    return buffer.getvalue()


async def _ask(chooser: Chooser, png: bytes, rows: int) -> tuple[StretchForm, tuple[Filled, ...]]:
    """The model's choice of a strip's rows; a form that does not parse, or names a row not
    shown, sent back once with its error."""
    letters = ", ".join(ROWS[:rows])
    url = f"data:image/png;base64,{base64.b64encode(png).decode()}"
    messages: list[ChatCompletionMessageParam] = [
        {"role": "system", "content": prompts.prompt("stretch")},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": f"{chooser.facts}\n\nThe rows: {letters}."},
                {"type": "image_url", "image_url": {"url": url}},
            ],
        },
    ]
    model = chooser.chat()
    fills: list[Filled] = []
    said = ""
    for _ in range(2):
        filled = await model.fill(messages, SCHEMA)
        fills.append(filled)
        try:
            form = StretchForm.model_validate_json(filled.content)
        except ValidationError as error:
            said = "; ".join(str(item["msg"]) for item in error.errors())
        else:
            if ROWS.index(form.best) < rows:
                return form, tuple(fills)
            said = f"row {form.best} is not shown: choose among {letters}"
        messages.append({"role": "assistant", "content": filled.content})
        messages.append({"role": "user", "content": f"Not valid: {said}. Fill it again."})
    raise ReviewError(said)


def _apply(
    run_folder: Path,
    best: Mapping[str, Any],
    low_ends: Mapping[str, float],
    config: QCConfig,
    picking: PickingParameters,
    manifest: RunManifest,
    attempts: Sequence[Attempt],
    record: Mapping[str, Any],
) -> None:
    """The kept candidate written into the run: each window's image, window and curves (M0
    from the model's low end up where G3 finds that no worse, a person's modes kept), its
    earlier image and what was made of it archived, its attempts logged."""
    now = datetime.now(UTC)
    length = int(best["length"])
    decision = {"stretch": record["xmids"], "length": length, "why": record["why"],
                "measures": best["measures"].said(), "before": record["current"]}  # fmt: skip
    mode = str(manifest.preset.mode)
    for unit in best["units"]:
        folder = run_folder / unit
        source = best["folders"][unit]
        curves, results = best["curves"][unit], best["results"][unit]
        given: dict[str, Any] = {}
        if unit in low_ends:
            cut, *gates = _judged(unit, source, best["window_labels"][unit], config, picking,
                                  mode, low_ends[unit])  # fmt: skip
            # The model's cut refereed as the review's is: kept only when G3 finds it no worse.
            if RANK[gates[1].verdict] >= RANK[results[1].verdict]:
                curves, results = cut, tuple(gates)
                given = {"m0_from_hz": low_ends[unit]}
            else:
                given = {"low_end_set_aside": f"M0 from {low_ends[unit]:g} Hz: G3 "
                         f"{gates[1].verdict} where the uncut pick {results[1].verdict}"}  # fmt: skip
        imaged = len(attempts_of(attempts, unit, "phase_shift"))
        picked = len(attempts_of(attempts, unit, "picking"))
        if imaged:
            invalidate(folder, "phase_shift", imaged)
        for name in IMAGE_FILES:
            if (source / name).exists():
                shutil.copy2(source / name, folder / name)
        (folder / COMPOSITE).unlink(missing_ok=True)
        hand = {Mode(WAVE, n) for n in hand_curves(folder, None)}
        save_modes(folder, curves, hand)
        g2, g3 = results
        inputs = {**best["labels"][unit], "agent": {**decision, **given}}
        steps: list[tuple[Stage, int, dict[str, GateResult], str, dict[str, Any]]] = [
            ("phase_shift", imaged + 1, {"G2": g2}, AGENT, {"agent": decision}),
            ("picking", picked + 1, {"G3": g3}, "modes", inputs),
        ]
        for stage, number, gate_results, how, given in steps:
            append_attempt(
                run_folder,
                Attempt(
                    unit=unit,
                    stage=stage,
                    attempt=number,
                    parameters={"masw": {"length": length}} if stage == "phase_shift" else {},
                    triggered_by=AGENT,
                    started_at=now,
                    finished_at=datetime.now(UTC),
                    status="succeeded",
                    results=gate_results,
                    how=how,
                    inputs=given,
                ),
            )

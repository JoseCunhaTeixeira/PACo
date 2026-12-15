"""The line loop, as the original workflow ran it: the line's settings, one set for every record
and window, changed while a change gives more windows a curve G3 passes. The gates judge each
record (G1) and each window (G2, and G3 on a trial pick of its image); the changes they ask of the
records or of the images are the line's to make (`candidates`): grouped by what they change (the
records' trigger delays as their median), tried in the order of PAC's page (the records', then
the images'), in each the one the most failing windows ask first, on the sample windows spread
along the line and on those asking it (`try_change`), and kept when more of those asking it give
a curve G3 passes without fewer of the sample windows doing so. The run makes the whole line again
with each change kept, MAX_CHANGES at most; the picking of each window, after it, is the
window's own."""

import json
import shutil
import statistics
import threading
from collections import Counter
from collections.abc import Callable, Collection, Mapping, Sequence
from functools import partial
from pathlib import Path

from sigpipe.applications.line.folder import RECORDS_FOLDER
from sigpipe.applications.line.manifest import RecordOutcome, WindowOutcome
from sigpipe.applications.line.measuring import record_reports
from sigpipe.applications.line.processing import LineProcessing, ProcessingMode
from sigpipe.applications.line.runner import preprocess_records
from sigpipe.objects.acquisition.profile import Profile
from sigpipe.objects.acquisition.window import Exclusions, Window
from sigpipe.objects.model import Model
from sigpipe.running.tasks import check

from paco.workflow.gates import LINE, GateResult, Keep, Override, Stage
from paco.workflow.judging import Settled
from paco.workflow.muting import MUTE_PULSE_DURATION_S, MUTE_TAPER_S
from paco.workflow.picking import each_window
from paco.workflow.record import LineTrial
from paco.workflow.settings import applied
from paco.workflow.trials import TRIAL_COUNT, trial_indices, trial_pick, try_windows

# Inside the run's folder: a change's trial, while it runs.
LINE_TRIALS_FOLDER = "line_trials"
# Changes of the line's settings kept, at most: each makes the whole line again.
MAX_CHANGES = 4
# The stages whose settings are the line's, in the order of PAC's page: the records', then the
# images'.
STAGES: tuple[Stage, ...] = ("preprocessing", "phase_shift")
# A records' change asking the trigger alone: the records' delays go as one change, their median.
TRIGGER_SETTING = "Shift.trigger_time_s"
# The settings of a mute a gate may leave out: the line's pulse, the mute trial's taper.
PULSE_SETTING = "Mute.pulse_duration_s"
TAPER_SETTING = "Mute.taper_sample_count"


class Ask(Model):
    """A change of the line's settings the gates asked (`settings`, flat, at `stage`: of the
    records or of the images): the flag most of its windows raised (<gate>:<flag>), the windows
    asking it (for a record's flag, the windows using the record), in the line's order, and how
    many of them have a trial curve G3 did not pass."""

    stage: Stage
    settings: dict[str, float | None]
    flag: str
    windows: tuple[str, ...]
    failing: int

    @property
    def key(self) -> str:
        return _key(self.stage, self.settings)


class LineState(Model):
    """The line as its run stands: its settings (`processing`, every record's and window's), its
    records' outcomes, G1's settling of them, its windows' outcomes and G2's results on their
    images (by folder)."""

    processing: LineProcessing
    records: tuple[RecordOutcome, ...]
    settled: Settled
    outcomes: tuple[WindowOutcome, ...]
    images: dict[str, GateResult]


# The line made again with a change of its settings kept (the run's): its records preprocessed
# again and judged by G1 for a change of the records, every window imaged again and judged by G2.
type Remake = Callable[[LineState, Ask], LineState]


def settle_line(
    state: LineState,
    profile: Profile,
    profile_folder: Path,
    run_folder: Path,
    windows: Mapping[str, Window],
    given: Collection[str],
    workers: int,
    *,
    remake: Remake,
    stop: threading.Event | None = None,
) -> tuple[LineState, tuple[LineTrial, ...]]:
    """The line loop on the run in `run_folder` (`profile`'s files in `profile_folder`), its
    windows (`windows`, by folder, in the line's order) imaged and judged by G2 (`state`): each
    window's image picked on trial; the changes of the line's settings the gates ask (candidates)
    tried in turn (try_change) until one is kept, made on the whole line (`remake`), the asks then
    read again; MAX_CHANGES kept at most. The line as the loop leaves it, and the changes tried,
    in order."""
    trials: list[LineTrial] = []
    tried: set[str] = set()
    while sum(trial.kept for trial in trials) < MAX_CHANGES:
        check(stop)
        imaged = [outcome.folder for outcome in state.outcomes if outcome.status == "succeeded"]
        picks = trial_picks(run_folder, imaged, state.processing, workers, stop)
        exclusions = state.settled.exclusions
        records = {
            name: result
            for name, result in state.settled.results.items()
            if name != LINE and name not in exclusions.records
        }
        uses = {
            unit: frozenset(window.records) - set(exclusions.records)
            for unit, window in windows.items()
        }
        pulses_s = [
            report.pulse_duration_s
            for name, report in record_reports(run_folder, state.records).items()
            if name in records and report.pulse_duration_s is not None
        ]
        adopted: Ask | None = None
        for ask in candidates(records, state.images, picks, uses, state.processing, given, tried):
            tried.add(ask.key)
            asked = line_mute(ask, pulses_s, profile.sampling_frequency_hz)
            trial = try_change(
                asked, state.processing, profile, profile_folder, run_folder, windows, picks,
                state.records, exclusions, workers, stop,
            )  # fmt: skip
            trials.append(trial)
            if trial.kept:
                adopted = asked
                break
        if adopted is None:
            break
        state = remake(state, adopted)
    return state, tuple(trials)


def settled_asks(
    results: Mapping[str, GateResult], given: Collection[str]
) -> dict[str, GateResult]:
    """G1's or G2's `results`, the line settled: each still asking a change of the line's settings
    kept as a note (kept_on_line), the line's settings staying the same for every unit; one asking
    a setting the user gave left as it is, the change it asks said."""
    settled: dict[str, GateResult] = {}
    for unit, result in results.items():
        asked = [name for _, settings, _ in line_change(result) for name in settings]
        theirs = any(_users(name, given) for name in asked)
        settled[unit] = (
            kept_on_line(result) if result.verdict == "retry" and asked and not theirs else result
        )
    return settled


def line_change(result: GateResult) -> list[tuple[Stage, dict[str, float | None], str]]:
    """The changes of the line's settings `result`'s flags ask, of the records or of the images,
    each with its flag (<gate>:<flag>); never the windows themselves (windowing)."""
    return [
        (flag.action.stage, dict(flag.action.settings), f"{result.gate}:{flag.name}")
        for flag in result.flags
        if isinstance(flag.action, Override)
        and flag.action.stage in STAGES
        and flag.action.settings
        and not any(name.startswith("windowing.") for name in flag.action.settings)
    ]


def candidates(
    records: Mapping[str, GateResult],
    images: Mapping[str, GateResult],
    picks: Mapping[str, GateResult],
    uses: Mapping[str, frozenset[str]],
    processing: LineProcessing,
    given: Collection[str],
    tried: Collection[str],
) -> list[Ask]:
    """The changes of the line's settings the gates ask (G1's of each record, for the windows using
    it in `uses`; G2's and the trial picks' G3 of each window), those a window whose trial curve
    failed asks, in the order of PAC's page (the records', then the images'), and in each the one
    the most failing windows ask first: none that would leave `processing` as it is, touch a
    setting the user gave (`given`, their names: a trigger or a mute given, the whole step), or
    was `tried` (by key). The records' trigger delays go as one change, their median."""
    failing = {unit for unit in uses if unit not in picks or picks[unit].verdict != "pass"}
    users: dict[str, set[str]] = {}
    for unit, names in uses.items():
        for name in names:
            users.setdefault(name, set()).add(unit)
    asks: dict[str, tuple[Stage, dict[str, float | None], Counter[str], set[str]]] = {}

    def add(stage: Stage, settings: dict[str, float | None], flag: str, units: set[str]) -> None:
        _, _, flags, windows = asks.setdefault(
            _key(stage, settings), (stage, settings, Counter(), set())
        )
        flags[flag] += len(units)
        windows |= units

    for results in (images, picks):
        for unit, result in results.items():
            for stage, settings, flag in line_change(result):
                add(stage, settings, flag, {unit})
    delays_s: list[float] = []
    delayed: set[str] = set()
    delay_flags: Counter[str] = Counter()
    for name, result in records.items():
        units = users.get(name, set())
        for stage, settings, flag in line_change(result):
            delay_s = settings.get(TRIGGER_SETTING) if set(settings) == {TRIGGER_SETTING} else None
            if delay_s is not None:
                delays_s.append(delay_s)
                delayed |= units
                delay_flags[flag] += 1
            elif units:
                add(stage, settings, flag, units)
    if delays_s and delayed:
        settings: dict[str, float | None] = {TRIGGER_SETTING: round(statistics.median(delays_s), 4)}
        asks[_key("preprocessing", settings)] = ("preprocessing", settings, delay_flags, delayed)
    order = list(uses)
    found: list[Ask] = []
    for key, (stage, settings, flags, windows) in asks.items():
        failed = len(windows & failing)
        if not failed or key in tried or applied(processing, settings) == processing:
            continue
        if any(_users(name, given) for name in settings):
            continue  # a setting the user gave: theirs
        found.append(
            Ask(
                stage=stage,
                settings=settings,
                flag=flags.most_common(1)[0][0],
                windows=tuple(unit for unit in order if unit in windows),
                failing=failed,
            )
        )
    return sorted(
        found,
        key=lambda one: (STAGES.index(one.stage), -one.failing, -len(one.windows), one.key),
    )


def trial_picks(
    run_folder: Path,
    units: Sequence[str],
    processing: LineProcessing,
    workers: int,
    stop: threading.Event | None = None,
) -> dict[str, GateResult]:
    """G3 on a trial pick of each window of `units` in run `run_folder` (trial_pick: the curves
    kept in memory, the run's picks untouched), on up to `workers` processes."""
    passive = processing.mode == ProcessingMode.PASSIVE
    return each_window(
        run_folder,
        {
            unit: partial(trial_pick, run_folder / unit, mutable=not passive, passive=passive)
            for unit in units
        },
        workers,
        stop,
    )


def try_change(
    ask: Ask,
    processing: LineProcessing,
    profile: Profile,
    profile_folder: Path,
    run_folder: Path,
    windows: Mapping[str, Window],
    picks: Mapping[str, GateResult],
    records: tuple[RecordOutcome, ...],
    exclusions: Exclusions | None,
    workers: int,
    stop: threading.Event | None = None,
) -> LineTrial:
    """`ask` tried on the run's windows (`windows`, by folder, in the line's order): TRIAL_COUNT
    sample windows spread along the line, and those asking it, as many at most, spread; made from
    the records it needs preprocessed with it (a change of the records) or from the run's (of the
    images), picked and judged by G3 as the run's own were (`picks`). Kept when more of those
    asking it pass, without fewer of the sample windows passing. Its trial files, in
    LINE_TRIALS_FOLDER, removed after."""
    order = list(windows)
    sample = [order[index] for index in trial_indices(len(order), TRIAL_COUNT)]
    asking = [unit for unit in order if unit in ask.windows]
    asked = [asking[index] for index in trial_indices(len(asking), TRIAL_COUNT)]
    chosen = [unit for unit in order if unit in {*sample, *asked}]
    tried_processing = applied(processing, ask.settings)
    folder = run_folder / LINE_TRIALS_FOLDER
    shutil.rmtree(folder, ignore_errors=True)
    try:
        records_folder = run_folder / RECORDS_FOLDER
        tried_records = records
        if ask.stage == "preprocessing":
            left_out = set(exclusions.records) if exclusions is not None else set()
            needed = {name for unit in chosen for name in windows[unit].records} - left_out
            tried_records = preprocess_records(
                tried_processing,
                profile.replace(
                    records=tuple(one for one in profile.records if one.name in needed)
                ),
                profile_folder,
                folder,
                workers,
                stop=stop,
            )
            records_folder = folder / RECORDS_FOLDER
        tried = try_windows(
            tried_processing,
            profile,
            [windows[unit] for unit in chosen],
            tried_records,
            records_folder,
            folder / "windows",
            workers,
            exclusions,
            fix_grids=False,
            stop=stop,
        )
    finally:
        shutil.rmtree(folder, ignore_errors=True)
    verdicts = dict(zip(tried.windows, tried.verdicts, strict=True))

    def passing(units: Sequence[str], changed: bool) -> int:
        if changed:
            return sum(verdicts.get(unit) == "pass" for unit in units)
        return sum(unit in picks and picks[unit].verdict == "pass" for unit in units)

    before, after = passing(sample, False), passing(sample, True)
    asked_before, asked_after = passing(asked, False), passing(asked, True)
    kept = asked_after > asked_before and after >= before
    what = said(ask.settings)
    count = len(ask.windows)
    by = f"asked by {count} window{'s' if count != 1 else ''} ({ask.flag})"
    scores = f"{after} of {len(sample)} trial windows passing G3 against {before}"
    if set(asked) != set(sample):
        scores += f", {asked_after} of the {len(asked)} asking it against {asked_before}"
    why = (
        f"{what}: the line loop, {by}: {scores} with the line's settings before it."
        if kept
        else f"Tried for the line, not kept: {what}, {by}: {scores}."
    )
    return LineTrial(
        stage=ask.stage, settings=ask.settings, flag=ask.flag, asked_by=count, kept=kept, why=why
    )


def line_mute(ask: Ask, pulses_s: Collection[float], sampling_frequency_hz: float) -> Ask:
    """`ask`, a mute missing its pulse or its taper, made as the mute trial makes its own: the
    line's pulse (the median of the records' `pulses_s`, as sigpipe measured them; the mute
    trial's without one), the mute trial's taper; one mute for every record."""
    if not any(name.startswith("Mute.") for name in ask.settings):
        return ask
    settings = dict(ask.settings)
    if PULSE_SETTING not in settings:
        pulse_s = statistics.median(pulses_s) if pulses_s else MUTE_PULSE_DURATION_S
        settings[PULSE_SETTING] = round(pulse_s, 4)
    if TAPER_SETTING not in settings:
        settings[TAPER_SETTING] = max(0, round(MUTE_TAPER_S * sampling_frequency_hz))
    return ask.replace(settings=settings)


def kept_on_line(result: GateResult) -> GateResult:
    """`result`, its unit's line settled: the changes of the line's settings its flags ask, which
    the line loop did not keep, turned into kept notes (the line's settings stay the same for
    every unit); its verdict what its other flags make it, a pass when none acts."""
    asked = {flag for _, _, flag in line_change(result)}
    flags = tuple(
        flag.replace(action=Keep(note="a change of the line's settings, which stay as they are"))
        if f"{result.gate}:{flag.name}" in asked
        and isinstance(flag.action, Override)
        and flag.action.stage in STAGES
        else flag
        for flag in result.flags
    )
    acted = [flag for flag in flags if not isinstance(flag.action, Keep)]
    verdict = "pass" if not acted and result.verdict == "retry" else result.verdict
    return result.replace(verdict=verdict, flags=flags)


def said(settings: Mapping[str, float | None]) -> str:
    """A change in words: "Mute.min_velocity_m_per_s 80, Mute.max_velocity_m_per_s 1500"."""
    return ", ".join(
        f"{name} {'none' if value is None else f'{value:g}'}" for name, value in settings.items()
    )


def _users(name: str, given: Collection[str]) -> bool:
    """Whether the setting `name` (<holder>.<field>) is the user's: given, or a field of a trigger
    or a mute whose settings they gave (a step the user set is theirs whole)."""
    holder = name.partition(".")[0]
    return name in given or (
        holder in ("Shift", "Mute") and any(one.partition(".")[0] == holder for one in given)
    )


def _key(stage: Stage, settings: Mapping[str, float | None]) -> str:
    return json.dumps([stage, dict(settings)], sort_keys=True)

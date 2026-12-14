"""PAC's folders as the chat's tools read them, laid out as PAC lays them (PACo's settings name
them): its profiles, the field ones then the synthetic ones its Modeling app made (PAC's listing,
its refusal of a name both hold), its runs and each one's summary, its Silex models (those sigpipe
bundles and those a site imported), and a run's soils inverted."""

import contextlib
import logging
import threading
from collections.abc import Mapping
from datetime import datetime
from pathlib import Path
from typing import Literal, cast

from sigpipe.algorithms.inversion.dispersion.petro.catalog import (
    MODEL_FILES,
    bundled_silex_model_folder,
    check_silex_model,
    list_bundled_silex_models,
)
from sigpipe.algorithms.measures.model import informed_depth_or_bottom
from sigpipe.applications.line.folder import (
    being_computed,
    computing,
    list_runs,
    window_folders,
)
from sigpipe.applications.line.inversion import is_inverted, load_inversion_measures
from sigpipe.applications.line.manifest import (
    MANIFEST_FILE,
    PetroOutcome,
    RunEnd,
    RunManifest,
    window_length,
)
from sigpipe.applications.line.modeling import DESCRIPTION_FILE
from sigpipe.applications.line.petro import invert_line_petro, silex_model_coverage
from sigpipe.applications.line.picking import load_curves
from sigpipe.applications.line.processing import MODES, ProcessingMode
from sigpipe.applications.line.products import save_line, save_line_figures
from sigpipe.io.profile_folder import profile_names, read_profile
from sigpipe.objects.acquisition.profile import ProfileKind
from sigpipe.objects.inversion.silex import RangeGap, SilexCard
from sigpipe.objects.model import Model
from sigpipe.running.tasks import Stopped

from paco.settings import Settings
from paco.workflow.inversion import covering_silex_model
from paco.workflow.record import Failure, read_workflow_record
from paco.workflow.run import PACKAGES, OnProgress

logger = logging.getLogger(__name__)

# A drawing's folder holds the records it made of its line here, a synthetic profile, once made
# (the line's description among them): PAC's pac.io.drawings.
RECORDS_FOLDER = "records"
# The failures a summary says: the first, of all it counts.
FIRST_FAILURES = 3

# Where a profile's records come from: the field, or a drawing of PAC's Modeling app.
type RecordKind = Literal["field", "synthetic"]
# How a run stands: being computed, or how it ended; "ended unexpectedly" where its end was never
# written, its process killed.
type RunState = Literal["running", "completed", "stopped", "failed", "ended unexpectedly"]
# Who made a run: PACo's workflow, or a person on PAC's pages.
type Maker = Literal["workflow", "PAC's pages"]
# Why a run's soils are inverted with a Silex model.
type SilexChosen = Literal["named by the user", "covering the most windows"]


class ListedProfile(Model):
    """A profile as the chat lists it: its `name`, where its records come from (`record_kind`),
    and, as sigpipe reads it, its kind (active or passive), the modes it runs in, its receivers
    and records; `error` in their place where it does not read."""

    name: str
    record_kind: RecordKind
    kind: ProfileKind | None = None
    modes: tuple[ProcessingMode, ...] = ()
    receiver_count: int | None = None
    receiver_spacing_m: float | None = None
    record_count: int | None = None
    error: str | None = None


class ListedRun(Model):
    """A run as the chat lists it: its id, who made it, when it started, how it stands and its
    windows finished."""

    run_id: str
    made_by: Maker
    started_at: datetime
    state: RunState
    window_count: int


class RunSummary(Model):
    """A run as the chat says it: its id, profile and mode, how it stands (a failed run's
    `error`), who made it, its windows' length (receivers, m) and the workflow's reason for it
    (None where its record does not say it: a run of PAC's pages, or one the workflow did not
    finish), the settings the user gave it as given (None in a run of PAC's pages), its windows
    finished, those holding mode 0 and those inverted, its failures (their count, the first
    FIRST_FAILURES), the depth its inversions inform and the Vs of their layered medians (each a
    range over its windows; None: none inverted), and where PAC shows it."""

    run_id: str
    profile: str
    mode: ProcessingMode
    state: RunState
    error: str | None
    made_by: Maker
    window_receiver_count: int
    window_length_m: float
    window_length_why: str | None
    given: dict[str, str] | None
    window_count: int
    mode_0_window_count: int
    inverted_window_count: int
    failure_count: int
    failures: tuple[Failure, ...]
    informed_depth_range_m: tuple[float, float] | None
    shear_velocity_range_m_per_s: tuple[float, float] | None
    shown_in: str


class SilexChoice(Model):
    """The Silex model a run's soils are inverted with: its `name` and `folder`, why it was
    `chosen`, and how the mode 0 of each window holding one falls outside the range it was trained
    on (`coverage`, sigpipe's silex_model_coverage: none where it covers it)."""

    name: str
    folder: Path
    chosen: SilexChosen
    coverage: dict[str, tuple[RangeGap, ...]]


class SoilsSummary(Model):
    """A run's soils as the chat says them: the Silex model they were inverted with and why, how
    the inversion ended (stopped: the windows that finished kept), the windows holding mode 0,
    those the model covers and those inverted, the failures (their count, the first
    FIRST_FAILURES), and where PAC shows them."""

    run_id: str
    silex_model: str
    chosen: SilexChosen
    state: Literal["completed", "stopped"]
    mode_0_window_count: int
    covered_window_count: int
    inverted_window_count: int
    failure_count: int
    failures: tuple[Failure, ...]
    shown_in: str


def profiles(settings: Settings) -> list[ListedProfile]:
    """The profiles, as PAC lists them (_profile_folders), each read by sigpipe."""
    return [_listed(name, kind, folder) for name, kind, folder in _profile_folders(settings)]


def profile_folder(settings: Settings, name: str) -> Path:
    """The folder of profile `name`: a field profile's, or the records folder of the drawing that
    made it. ValueError, as PAC says it, where no profile has the name, or where a field profile
    and a drawing both have it."""
    held = _profile_folders(settings)
    found = [folder for listed, _, folder in held if listed == name]
    if not found:
        available = ", ".join(dict.fromkeys(listed for listed, _, _ in held)) or "none"
        raise ValueError(f"Unknown profile '{name}'. Available profiles: {available}.")
    if len(found) > 1:
        raise ValueError(
            f"Profile '{name}' exists as a field profile and as a drawing's synthetic records. "
            "Rename one of them."
        )
    return found[0]


def runs(settings: Settings, profile: str) -> list[ListedRun]:
    """The runs of `profile`, the newest first (sigpipe's list_runs), each as its manifest says
    it; one whose manifest does not read (a run starting, before it writes it; an earlier PAC's,
    to convert) left out. ValueError for a profile with no run that no profile has the name of
    (profile_folder)."""
    root = settings.processing_dir
    listed: list[ListedRun] = []
    for folder in list_runs(root) if root.is_dir() else []:
        name, _, run_id = folder.partition("/")
        if name != profile:
            continue
        # Its lock before its manifest: a run ending meanwhile reads as being computed, never as
        # one whose process was killed (PAC's order).
        computed = being_computed(root / folder)
        try:
            manifest = RunManifest.load(root / folder / MANIFEST_FILE)
        except (OSError, ValueError) as error:
            logger.info("Run %s left out: %s", folder, error)
            continue
        listed.append(
            ListedRun(
                run_id=run_id,
                made_by=run_maker(manifest),
                started_at=manifest.started_at,
                state=run_state(manifest.ended, computed),
                window_count=len(manifest.windows),
            )
        )
    if not listed:
        profile_folder(settings, profile)
    return listed


def run_maker(manifest: RunManifest) -> Maker:
    """Who made the run of `manifest`: PACo's workflow where its versions name the workflow's
    packages (PACKAGES), as PAC's run card says it, else a person on PAC's pages."""
    return "workflow" if set(PACKAGES) <= manifest.versions.keys() else "PAC's pages"


def run_state(ended: RunEnd | None, computed: bool) -> RunState:
    """How a run stands: being computed (`computed`), else as its manifest says it `ended`; its end
    never written, its process killed."""
    if computed:
        return "running"
    return "ended unexpectedly" if ended is None else ended


def run_summary(run_folder: Path) -> RunSummary:
    """The summary of the run in `run_folder`, read from what it saved: its manifest, the
    workflow's record where it holds one (read_workflow_record), its windows' curves and their
    inversions' reports; nothing computed again."""
    computed = being_computed(run_folder)
    manifest = RunManifest.load(run_folder / MANIFEST_FILE)
    record = read_workflow_record(run_folder)
    windows = [run_folder / window.folder for window in manifest.windows]
    measured = [one for window in windows if (one := load_inversion_measures(window)) is not None]
    length_m = window_length(run_folder)
    assert length_m is not None  # its manifest read above
    # Its record says the inversions' too, once the run completed; its run.json, as it stands.
    if record is not None and manifest.ended == "completed":
        failures = record.failures
    else:
        failures = _failures(manifest)
    why = None
    if record is not None:
        why = next(
            (one.why for one in record.line if one.setting == "windowing.receiver_count"), None
        )
    # Its profile as PAC files its runs: <profile>/<run_id>.
    profile = run_folder.parent.name
    return RunSummary(
        run_id=manifest.run_id,
        profile=profile,
        mode=manifest.processing.mode,
        state=run_state(manifest.ended, computed),
        error=manifest.error,
        made_by=run_maker(manifest),
        window_receiver_count=manifest.processing.windowing.receiver_count,
        window_length_m=round(length_m, 2),
        window_length_why=why,
        given=None if record is None else record.given,
        window_count=len(windows),
        mode_0_window_count=sum(_holds_mode_0(window) for window in windows),
        inverted_window_count=sum(is_inverted(window) for window in windows),
        failure_count=len(failures),
        failures=failures[:FIRST_FAILURES],
        # To the decimetre and to the metre a second: what a summary needs say.
        informed_depth_range_m=_range([informed_depth_or_bottom(one) for one in measured], 1),
        shear_velocity_range_m_per_s=_range(
            [vs for one in measured for vs in one.layered_shear_velocities_m_per_s], 0
        ),
        shown_in=_shown(profile, manifest.run_id),
    )


def silex_models(settings: Settings) -> dict[str, tuple[Path, SilexCard]]:
    """The Silex models a run's soils may be inverted with, by name, as PAC's petro page lists
    them: those sigpipe bundles, then those a site imported (a folder of silex_models_dir holding
    a model's files, not named as a bundled one), each with its folder and its card
    (check_silex_model); one sigpipe refuses logged and left out."""
    folders = {name: bundled_silex_model_folder(name) for name in list_bundled_silex_models()}
    root = settings.silex_models_dir
    for folder in sorted(root.iterdir()) if root.is_dir() else []:
        if all((folder / file).is_file() for file in MODEL_FILES):
            folders.setdefault(folder.name, folder)
    models: dict[str, tuple[Path, SilexCard]] = {}
    for name, folder in folders.items():
        try:
            models[name] = (folder, check_silex_model(folder))
        except ValueError as error:
            logger.warning("Silex model %s left out: %s", name, error)
    return models


def choose_silex_model(
    run_folder: Path, models: Mapping[str, tuple[Path, SilexCard]], name: str | None
) -> SilexChoice:
    """The Silex model of `models` (silex_models) the soils of run `run_folder` are inverted with:
    the one named `name`, else the one covering the most windows' mode 0 (covering_silex_model).
    ValueError where no window holds mode 0; naming the models there are, for a name none has or
    where none covers a window's mode 0."""
    if not any(_holds_mode_0(run_folder / unit) for unit in window_folders(run_folder)):
        raise ValueError(f"Run {run_folder.name} holds no window with mode 0: nothing to invert.")
    available = ", ".join(models) or "none"
    chosen: SilexChosen = "named by the user"
    if name is None:
        card = covering_silex_model(run_folder, [card for _, card in models.values()])
        if card is None:
            raise ValueError(
                f"No Silex model covers the mode 0 of a window of run {run_folder.name} (models: "
                f"{available}). Name one to invert the soils with it anyway."
            )
        name = next(one for one, (_, held) in models.items() if held is card)
        chosen = "covering the most windows"
    elif name not in models:
        raise ValueError(f"Unknown Silex model {name!r}. Available: {available}.")
    folder, card = models[name]
    coverage = silex_model_coverage(run_folder, card)
    return SilexChoice(name=name, folder=folder, chosen=chosen, coverage=coverage)


def invert_soils(
    run_folder: Path,
    model: SilexChoice,
    workers: int,
    stop: threading.Event,
    on_progress: OnProgress,
) -> SoilsSummary:
    """The mode 0 of each window of run `run_folder` holding one inverted into a soil column by
    the Silex `model` (sigpipe's invert_line_petro, on `workers` processes, as PAC's petro page
    has it), `on_progress` told the windows inverted, of those to do, as each finishes; the run
    held meanwhile as sigpipe's line runner holds it (computing: PAC's pages read it as being
    computed) and, stopped or not, its line saved again with the model, with its figures. Its
    summary; once `stop` is set, the windows that finished kept, said stopped. ValueError for a
    run being computed or in use on PAC's pages (none waited for), and for a model sigpipe
    refuses."""
    if being_computed(run_folder):
        raise ValueError(f"Run {run_folder.name} is being computed: invert its soils once it ends.")
    units = list(model.coverage)
    state: Literal["completed", "stopped"] = "completed"

    def told(done: int, total: int, _: PetroOutcome) -> None:
        on_progress(f"inverting the windows for soils: {done} of {total}")

    with contextlib.ExitStack() as held:
        try:
            held.enter_context(computing(run_folder, wait=False))
        except BlockingIOError:
            raise ValueError(
                f"Run {run_folder.name} is in use on PAC's pages: invert its soils once it is free."
            ) from None
        on_progress(f"inverting the windows for soils: 0 of {len(units)}")
        try:
            outcomes = invert_line_petro(run_folder, units, model.folder, workers, told, stop)
        except Stopped as stopped:
            # invert_line_petro's: the outcomes of the windows that finished.
            outcomes = cast(tuple[PetroOutcome, ...], stopped.kept or ())
            state = "stopped"
        finally:
            try:
                save_line_figures(run_folder, save_line(run_folder, model.folder))
            except Exception:
                logger.exception("The line of run %s could not be saved", run_folder.name)
    failures = tuple(
        Failure(where=one.unit, error=f"{one.error_type}: {one.message}")
        for one in outcomes
        if one.model is None
    )
    return SoilsSummary(
        run_id=run_folder.name,
        silex_model=model.name,
        chosen=model.chosen,
        state=state,
        mode_0_window_count=len(units),
        covered_window_count=sum(not gaps for gaps in model.coverage.values()),
        inverted_window_count=len(outcomes) - len(failures),
        failure_count=len(failures),
        failures=failures[:FIRST_FAILURES],
        shown_in=_shown(run_folder.parent.name, run_folder.name),
    )


def _profile_folders(settings: Settings) -> list[tuple[str, RecordKind, Path]]:
    """The profiles as PAC lists them, each with its records' kind and its folder: the field
    profiles (a folder each of records_dir, as sigpipe's profile_names lists them), then the
    synthetic ones (each drawing of modeling_dir that made its line: its records folder holding
    the line's description)."""
    fields, drawings = settings.records_dir, settings.modeling_dir
    return [
        *((name, "field", fields / name) for name in _names(fields)),
        *(
            (name, "synthetic", drawings / name / RECORDS_FOLDER)
            for name in _names(drawings)
            if (drawings / name / RECORDS_FOLDER / DESCRIPTION_FILE).is_file()
        ),
    ]


def _names(folder: Path) -> list[str]:
    """The folders `folder` holds, as sigpipe's profile_names lists them; none where it is none."""
    return profile_names(folder) if folder.is_dir() else []


def _listed(name: str, record_kind: RecordKind, folder: Path) -> ListedProfile:
    """Profile `name` in `folder`, as sigpipe reads it (named so: a drawing's records folder is
    named for what it holds); its error where it does not read."""
    try:
        profile = read_profile(folder, name)
    except ValueError as error:
        return ListedProfile(name=name, record_kind=record_kind, error=str(error))
    return ListedProfile(
        name=name,
        record_kind=record_kind,
        kind=profile.kind,
        modes=MODES[profile.kind],
        receiver_count=len(profile.receivers),
        receiver_spacing_m=round(profile.receiver_spacing_m, 3),
        record_count=len(profile.records),
    )


def _holds_mode_0(window: Path) -> bool:
    """Whether window folder `window` holds a curve of mode 0."""
    return any(curve.mode == 0 for curve in load_curves(window))


def _failures(manifest: RunManifest) -> tuple[Failure, ...]:
    """The failed records (by file name) and windows (by folder) of the run of `manifest`, with
    their errors."""
    records = (
        Failure(where=one.name, error=one.error or "")
        for one in manifest.records
        if one.status == "failed"
    )
    windows = (
        Failure(where=one.folder, error=one.error or "")
        for one in manifest.windows
        if one.status == "failed"
    )
    return (*records, *windows)


def _range(values: list[float], digits: int) -> tuple[float, float] | None:
    """The least and the greatest of `values`, rounded to `digits`; None without any."""
    return (round(min(values), digits), round(max(values), digits)) if values else None


def _shown(profile: str, run_id: str) -> str:
    """Where PAC shows run `run_id` of `profile`."""
    return f"Processing's Visualization: profile {profile}, run {run_id}"

"""A session's end: the line computed with the rows kept (compute_line), its picks asked, every
window's (picks_question), stretches of the line picked again within a band or left out
(fix_picks), and mode 0 inverted alone on every window with a curve not left out (invert), its
choices recorded (assistant.json). Hand picks PAC's picking page saved are the windows' curves, so
the inversion takes them as they are."""

import contextlib
import shutil
import threading
from collections.abc import Callable, Generator, Sequence
from functools import partial
from pathlib import Path

from sigpipe.applications.line.folder import XMID_MARGIN_M, computing, load_image
from sigpipe.applications.line.manifest import MANIFEST_FILE, RunManifest, WindowOutcome
from sigpipe.applications.line.picking import load_curves
from sigpipe.applications.line.products import save_line, save_line_figures
from sigpipe.objects.acquisition.profile import Profile

from paco.assistant.inversion import invert_windows
from paco.assistant.line import PICKING
from paco.assistant.line_run import OnProgress, run_chosen
from paco.assistant.picking import each_window, pick_window
from paco.assistant.questions import Question, given_view, kept_views
from paco.assistant.record import (
    AssistantRun,
    Choice,
    Origin,
    update_assistant_record,
    write_assistant_record,
    written,
)
from paco.assistant.session import (
    SESSIONS_FOLDER,
    AssistantSession,
    PickFix,
    happened,
    processing,
    session_folder,
    settings_of,
)
from paco.assistant.sets import PICTURES_FOLDER, RECORDS_FOLDER, Picture, SetRow, draw_picture
from paco.assistant.settings import with_settings
from paco.assistant.steps import STEP_TITLES, STEPS

# The setting whose value the user gives makes the chains' iterations theirs: none run again.
ITERATIONS_SETTING = "sampling.iteration_count"


def compute_line(
    session: AssistantSession,
    profile: Profile,
    profile_folder: Path,
    processing_folder: Path,
    *,
    workers: int,
    stop: threading.Event | None = None,
    on_started: Callable[[str], None] | None = None,
    on_progress: OnProgress | None = None,
) -> AssistantSession:
    """`session`'s line computed with the rows kept and the settings given (run_chosen), the usual
    rules applied to the rest, the records the user keeps in its windows, in a new run of
    `profile`'s in `processing_folder`, its record started (assistant.json: the line's settings
    with their origins and the session's history): `session` with its run, its earlier picks'
    fixes gone."""
    run_folder = run_chosen(
        processing(session),
        profile,
        profile_folder,
        processing_folder / session.profile,
        workers=workers,
        given=set(settings_of(session)),
        kept_records=session.records_kept,
        stop=stop,
        on_started=on_started,
        on_progress=on_progress,
    )
    manifest = RunManifest.load(run_folder / MANIFEST_FILE)
    said = f"The line computed: run {run_folder.name}, {len(manifest.windows)} windows."
    record = AssistantRun(
        settings=line_settings(session),
        history=happened(session, "line", said).history,
        session=f"{session.profile}/{SESSIONS_FOLDER}/{session.id}",
    )
    write_assistant_record(record, run_folder)
    return session.replace(run=run_folder.name, fixes=(), left_out_m=())


def line_settings(session: AssistantSession) -> tuple[Choice, ...]:
    """Each setting of `session`'s line (settings_of) with its origin: the user's own, or the
    row kept that sets it (why: the step and the row)."""
    origins: dict[str, tuple[Origin, str]] = {}
    for kept in session.kept:
        for name in kept.row.settings:
            origins[name] = ("row", f"{STEP_TITLES[kept.step]}: {kept.row.label}")
    for name in session.given:
        origins[name] = ("you", "your setting")
    return tuple(
        Choice(setting=name, value=written(value), why=origins[name][1], origin=origins[name][0])
        for name, value in settings_of(session).items()
    )


def picks_question(session: AssistantSession, processing_folder: Path) -> Question:
    """`session`'s next question: the picks of its run, every window's picture in order along the
    line (None for a window that failed), each drawn once (PAC draws the curves over it), and the
    windows whose mode 0 is picked."""
    run_folder = line_run_folder(session, processing_folder)
    folder = session_folder(session, processing_folder)
    windows = _windows(run_folder)
    steps = STEPS[session.mode]
    return Question(
        number=session.question_count + 1,
        kind="picks",
        session=f"{session.profile}/{SESSIONS_FOLDER}/{session.id}",
        step=None,
        step_number=len(steps) + 1,
        step_count=len(steps) + 1,
        title="Picks",
        kept=kept_views(session),
        given=given_view(session),
        places_m=tuple(window.xmid_m for window in windows),
        rows=(
            SetRow(
                label="Every window",
                detail=f"{len(windows)} windows",
                settings={},
                pictures=tuple(_window_picture(run_folder, window, folder) for window in windows),
            ),
        ),
        run=f"{session.profile}/{session.run}",
        picked_m=tuple(window.xmid_m for window in windows if _picked(run_folder, window)),
        left_out_m=session.left_out_m,
    )


def fix_picks(
    session: AssistantSession, fixes: Sequence[PickFix], processing_folder: Path, *, workers: int
) -> AssistantSession:
    """`session`'s run with `fixes` applied, on `workers` processes: a stretch's windows picked
    again below its `max_frequency_hz`, or left out of the inversion (None); the line then saved
    with its figures. The run held meanwhile (computing). ValueError for a stretch holding no
    window (the nearest named), a run being computed or in use on PAC's pages."""
    run_folder = line_run_folder(session, processing_folder)
    windows = [window for window in _windows(run_folder) if window.status == "succeeded"]
    left_out = list(session.left_out_m)
    repicks: dict[str, Callable[[], bool]] = {}
    for fix in fixes:
        within = [window for window in windows if in_stretch(window.xmid_m, fix)]
        if not within:
            low_m, high_m = sorted((fix.from_m, fix.to_m))
            nearest = _nearest_said([window.xmid_m for window in windows], (low_m + high_m) / 2)
            raise ValueError(f"No window's middle lies from {low_m:g} to {high_m:g} m: {nearest}.")
        if fix.max_frequency_hz is None:
            left_out += [window.xmid_m for window in within]
        else:
            picking = PICKING.replace(min_frequency_hz=0.0, max_frequency_hz=fix.max_frequency_hz)
            for window in within:
                repicks[window.folder] = partial(pick_window, run_folder / window.folder, picking)
    with _held(run_folder):
        each_window(run_folder, repicks, workers)
        save_line_figures(run_folder, save_line(run_folder))
    return session.replace(fixes=(*session.fixes, *fixes), left_out_m=tuple(sorted(set(left_out))))


def in_stretch(xmid_m: float, fix: PickFix) -> bool:
    """Whether a window's middle `xmid_m` lies in `fix`'s stretch, given either way."""
    low_m, high_m = sorted((fix.from_m, fix.to_m))
    return low_m - XMID_MARGIN_M <= xmid_m <= high_m + XMID_MARGIN_M


def invert(
    session: AssistantSession,
    processing_folder: Path,
    left_out_m: Sequence[float] | None = None,
    *,
    workers: int,
    stop: threading.Event | None = None,
    on_progress: OnProgress | None = None,
) -> AssistantSession:
    """Mode 0 of every window of `session`'s run with a curve inverted, but those left out (by
    xmid: `left_out_m`, every one, in place of the session's; None, the session's), on `workers`
    processes, with the inversion's prior and sampling as the user gave them (invert_windows: the
    bounds a window's curve gives where they are not given, its chains run again where they do not
    converge unless the iterations are given); the line then saved with its figures, the
    inversion's choices, the windows left out and the inversions that failed added to the run's
    record (assistant.json): `session` ended, its sets' records removed (the run keeps its own; an ended session is never asked again). The run held
    meanwhile (computing). ValueError for a window left out that the run has not (the nearest
    named), nothing left to invert, a run being computed or in use on PAC's pages; once `stop` is
    set, Stopped, the windows inverted kept and the session not ended."""
    run_folder = line_run_folder(session, processing_folder)
    windows = _windows(run_folder)
    xmids_m = [window.xmid_m for window in windows]
    left = sorted(set(session.left_out_m if left_out_m is None else left_out_m))
    for xmid_m in left:
        if not any(abs(one - xmid_m) <= XMID_MARGIN_M for one in xmids_m):
            raise ValueError(
                f"No window's middle is at {xmid_m:g} m: {_nearest_said(xmids_m, xmid_m)}."
            )
    left_out = tuple(
        window.folder
        for window in windows
        if any(abs(window.xmid_m - xmid_m) <= XMID_MARGIN_M for xmid_m in left)
    )
    picked = [window for window in windows if _picked(run_folder, window)]
    units = [window.folder for window in picked if window.folder not in left_out]
    if not units:
        raise ValueError(
            "Nothing to invert: "
            + ("every window picked is left out." if picked else "no window has mode 0 picked.")
        )
    settings = with_settings(session.mode, settings_of(session))

    def told(done: int, total: int) -> None:
        if on_progress is not None:
            on_progress(f"inverting the windows for Vs: {done} of {total}")

    with _held(run_folder):
        try:
            choices, failures = invert_windows(
                run_folder,
                units,
                workers,
                stop,
                settings.prior,
                settings.sampling,
                retry=ITERATIONS_SETTING not in session.given,
                on_progress=told,
            )
        finally:
            save_line_figures(run_folder, save_line(run_folder))
    update_assistant_record(run_folder, windows=choices, left_out=left_out, failures=failures)
    shutil.rmtree(session_folder(session, processing_folder) / RECORDS_FOLDER, ignore_errors=True)
    return session.replace(left_out_m=tuple(left), ended=True)


def line_run_folder(session: AssistantSession, processing_folder: Path) -> Path:
    """`session`'s run's folder. ValueError before the line is computed, or once its run was
    deleted (on PAC's pages: asked again, the line is computed again)."""
    if session.run is None:
        raise ValueError("The line is not computed yet: keep a row at every step first.")
    folder = processing_folder / session.profile / session.run
    if not folder.is_dir():
        raise ValueError(
            f"The line's run {session.run} was deleted: ask the picks again (ask_again) to "
            "compute the line again."
        )
    return folder


def _windows(run_folder: Path) -> list[WindowOutcome]:
    """The run's windows, in order along the line."""
    manifest = RunManifest.load(run_folder / MANIFEST_FILE)
    return sorted(manifest.windows, key=lambda window: window.xmid_m)


def _picked(run_folder: Path, window: WindowOutcome) -> bool:
    """Whether `window` of the run succeeded with its mode 0 picked."""
    return window.status == "succeeded" and any(
        curve.mode == 0 for curve in load_curves(run_folder / window.folder)
    )


def _nearest_said(xmids_m: Sequence[float], place_m: float) -> str:
    """The two windows' middles nearest `place_m` along the line, in a few words."""
    nearest = sorted(sorted(xmids_m, key=lambda xmid_m: abs(xmid_m - place_m))[:2])
    return f"the nearest windows are at {' and '.join(f'{xmid_m:g} m' for xmid_m in nearest)}"


def _window_picture(run_folder: Path, window: WindowOutcome, folder: Path) -> Picture | None:
    """The picture of `window`'s image in its run, drawn in the session's `folder` once
    (pictures/<run id>/<window folder>.png, its Picture beside); None for a window that failed."""
    if window.status != "succeeded":
        return None
    name = f"{PICTURES_FOLDER}/{run_folder.name}/{window.folder}"
    known = folder / f"{name}.json"
    if known.exists():
        return Picture.load(known)
    image = load_image(run_folder / window.folder)
    picture = draw_picture(image, folder, f"{name}.png", xmid_m=window.xmid_m)
    picture.save(known)
    return picture


@contextlib.contextmanager
def _held(run_folder: Path) -> Generator[None]:
    """The run held as sigpipe's runner holds one (computing: PAC's pages read it as being
    computed). ValueError for a run being computed or in use on PAC's pages, none waited for."""
    with contextlib.ExitStack() as held:
        try:
            held.enter_context(computing(run_folder, wait=False))
        except BlockingIOError:
            raise ValueError(
                f"Run {run_folder.name} is in use on PAC's pages: try again once it is free."
            ) from None
        yield

"""A session's end: the profile computed with the rows kept (compute_profile), each window's curve
checked after the Auto-pick (paco.assistant.checks: re-picked, marked or refused, the refused left
out until the user takes them back), its picks asked, every window's (picks_question), stretches
of the profile picked again within a band, and checked again, or left out (fix_picks), and mode 0
inverted alone on every window with a curve not left out (invert), its choices recorded
(assistant.json). Hand picks PAC's picking page saved are the windows' curves, so the inversion
takes them as they are; one changed since PACo's checks passes as the user's."""

import contextlib
import hashlib
import shutil
import threading
import time
from collections.abc import Callable, Collection, Generator, Iterable, Mapping, Sequence
from functools import partial
from pathlib import Path
from typing import cast

from sigpipe.applications.profile.folder import XMID_MARGIN_M, computing, load_image
from sigpipe.applications.profile.inversion import (
    RESULT_FILE,
    is_inverted,
    load_section_left_out,
    save_section_left_out,
)
from sigpipe.applications.profile.manifest import MANIFEST_FILE, RunManifest, WindowOutcome
from sigpipe.applications.profile.picking import CURVES_FILE, load_curves
from sigpipe.applications.profile.products import save_profile_figures, save_profile_products
from sigpipe.objects.acquisition.profile import Profile
from sigpipe.objects.dispersion.picking import Picking
from sigpipe.objects.model import Model
from sigpipe.running.tasks import Stopped

from paco.assistant.checks.curves import check_window
from paco.assistant.checks.profile import check_profile_curves
from paco.assistant.inversion import Inverted, invert_windows
from paco.assistant.picking import each_window, pick_window
from paco.assistant.profile import PICKING
from paco.assistant.profile_run import OnProgress, run_chosen
from paco.assistant.questions import Question, WindowState, given_view, kept_views
from paco.assistant.record import (
    AssistantRun,
    Choice,
    Failure,
    Mark,
    Origin,
    WindowCheck,
    event_now,
    read_assistant_record,
    update_assistant_record,
    write_assistant_record,
    written,
)
from paco.assistant.session import (
    AssistantSession,
    PickFix,
    processing,
    session_folder,
    session_name,
    settings_of,
)
from paco.assistant.sets import (
    PICTURES_FOLDER,
    RECORDS_FOLDER,
    Picture,
    SetRow,
    draw_picture,
    failure_said,
)
from paco.assistant.settings import with_settings
from paco.assistant.steps import STEP_TITLES, STEPS


class StoppedInversion(Model):
    """What a stopped inversion kept: the windows it inverted (`windows`, by folder), each
    recorded with its check."""

    windows: tuple[str, ...]


# How long a run held by another is waited for before refusing (s): a page's probe holds it a
# moment (sigpipe's being_computed); a page saving to it, or a job computing it, much longer.
HOLD_WAIT_S = 2.0
# How often the hold is asked again meanwhile (s).
HOLD_POLL_S = 0.05
# The digits of a window's middle (m) the questions write: the micrometre, the float noise of its
# arc length off, far under the centimetre its folder names.
XMID_DIGITS = 6
# A typed fix's band, the user's: no check's re-pick changes it.
BAND = frozenset({"min_frequency_hz", "max_frequency_hz"})
# A curve changed since PACo's checks (PAC's picking page, the picking popup): the user's, passed.
BY_HAND = WindowCheck(verdict="passed", marks=(Mark(check="by_hand", said="Picked by you"),))
INVERTED_BY_HAND = WindowCheck(
    verdict="passed", marks=(Mark(check="by_hand", said="Inverted by you"),)
)


def compute_profile(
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
    """`session`'s profile computed with the rows kept and the settings given (run_chosen), the
    usual rules applied to the rest, the records the user keeps in its windows, in a new run of
    `profile`'s in `processing_folder`; each window's curve then checked (check_window, then
    check_profile_curves along the profile, the run held meanwhile) and its record started
    (assistant.json: the profile's settings with their origins, each window's check and when PACo
    saved its curve, the session's history): `session` with its run, its earlier picks' fixes and
    windows left out gone. Once `stop` is set, Stopped, the session as it was: a run kept records
    the choices that made it and its stop (_stopped_record), no window checked."""
    try:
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
    except Stopped as stopped:
        if isinstance(stopped.kept, RunManifest):  # its windows that had finished kept
            _stopped_record(session, processing_folder / session.profile / stopped.kept.run_id)
        raise
    if on_progress is not None:
        on_progress("checking the curves")
    windows = _windows(run_folder)
    with held(run_folder):
        try:
            checks = each_window(
                run_folder,
                {
                    window.folder: partial(
                        check_window, run_folder / window.folder, PICKING, frozenset()
                    )
                    for window in windows
                    if window.status == "succeeded"
                },
                workers,
                stop,
            )
            checks = check_profile_curves(run_folder, checks, workers, stop)
        except Stopped:
            # The profile computed whole, its checks stopped: the run keeps its windows.
            _stopped_record(session, run_folder)
            raise Stopped(RunManifest.load(run_folder / MANIFEST_FILE)) from None
        if any(check.retries for check in checks.values()):
            save_profile_figures(run_folder, save_profile_products(run_folder))
        failed = sum(window.status == "failed" for window in windows)
        computed = f"The profile computed: run {run_folder.name}, {len(windows)} windows" + (
            f", {failed} failed." if failed else "."
        )
        record = AssistantRun(
            settings=profile_settings(session),
            curves=checks,
            curve_digests=_digests(run_folder, checks),
            history=(
                *session.history,
                event_now("profile", computed, "paco"),
                event_now("picks", _said(checks), "paco"),
            ),
            session=session_name(session),
        )
        write_assistant_record(record, run_folder)
    return session.replace(run=run_folder.name, fixes=(), left_out_m=())


def _stopped_record(session: AssistantSession, run_folder: Path) -> None:
    """The record of `session`'s profile stopped by the user, its run in `run_folder`: the profile's
    settings, the session's history (the choices that made it), then the stop, with the windows
    that had finished; no window checked (PAC's pages read it unchecked)."""
    finished = sum(
        window.status == "succeeded"
        for window in RunManifest.load(run_folder / MANIFEST_FILE).windows
    )
    said = f"The profile stopped: run {run_folder.name}, {finished} windows finished."
    record = AssistantRun(
        settings=profile_settings(session),
        history=(*session.history, event_now("profile", said, "user")),
        session=session_name(session),
    )
    write_assistant_record(record, run_folder)


def profile_settings(session: AssistantSession) -> tuple[Choice, ...]:
    """Each setting of `session`'s profile (settings_of) with its origin: the user's own, or the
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
    profile (None for a window that failed, its error saying why), each drawn once (PAC draws the
    curves over it), the windows whose mode 0 is picked, each window's check as it stands
    (standing_checks), and the windows left out (left_out_now)."""
    run_folder = profile_run_folder(session, processing_folder)
    folder = session_folder(session, processing_folder)
    windows = _windows(run_folder)
    standing = standing_checks(run_folder, read_assistant_record(run_folder))
    steps = STEPS[session.mode]
    return Question(
        number=session.question_count + 1,
        kind="picks",
        session=session_name(session),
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
                errors=tuple(
                    failure_said(window.error)
                    if window.status == "failed" and window.error is not None
                    else None
                    for window in windows
                ),
            ),
        ),
        run=f"{session.profile}/{session.run}",
        picked_m=tuple(window.xmid_m for window in windows if _picked(run_folder, window)),
        left_out_m=left_out_now(session, windows, standing),
        windows=tuple(
            WindowState(
                xmid_m=window.xmid_m,
                verdict=check.verdict,
                marks=check.marks,
                repicked=bool(check.retries),
            )
            for window in windows
            if (check := standing.get(window.folder)) is not None
        ),
    )


def left_out_now(
    session: AssistantSession, windows: Sequence[WindowOutcome], standing: Mapping[str, WindowCheck]
) -> tuple[float, ...]:
    """The xmids of the windows left out, in order: the user's (`session`'s) and those of
    `windows` (the run's) whose check refuses them as it stands (`standing`: standing_checks; a
    curve picked by hand since passes)."""
    refused_m = [
        window.xmid_m
        for window in windows
        if (check := standing.get(window.folder)) is not None
        and check.verdict == "refused"
        and not any(abs(window.xmid_m - one) <= XMID_MARGIN_M for one in session.left_out_m)
    ]
    return tuple(sorted((*session.left_out_m, *refused_m)))


def standing_checks(
    run_folder: Path, record: AssistantRun | None, folders: Collection[str] | None = None
) -> dict[str, WindowCheck]:
    """Each window's check as it stands (of `folders` alone where given), by folder: its
    `record`'s (`curves`) while its curves are as PACo saved them (`curve_digests`, their
    content's); else, changed by the user (PAC's picking page), BY_HAND where mode 0 is picked,
    nothing where it is not."""
    record = record or AssistantRun()
    return _standing(
        run_folder,
        (record.curves, record.curve_digests, CURVES_FILE),
        (BY_HAND, partial(_picked, run_folder)),
        folders,
    )


def standing_models(
    run_folder: Path, record: AssistantRun | None, folders: Collection[str] | None = None
) -> dict[str, WindowCheck]:
    """Each window's model check as it stands (of `folders` alone where given), by folder: its
    `record`'s (`models`) while its model is as PACo saved it (`model_digests`, its content's);
    else, inverted again by the user (PAC's Seismic inversion page), INVERTED_BY_HAND where it
    holds a model, nothing where it holds none."""
    record = record or AssistantRun()
    return _standing(
        run_folder,
        (record.models, record.model_digests, RESULT_FILE),
        (INVERTED_BY_HAND, lambda window: is_inverted(run_folder / window.folder)),
        folders,
    )


def _standing(
    run_folder: Path,
    saved: tuple[Mapping[str, WindowCheck], Mapping[str, str], str],
    by_hand: tuple[WindowCheck, Callable[[WindowOutcome], bool]],
    folders: Collection[str] | None,
) -> dict[str, WindowCheck]:
    """Each window of `run_folder`'s check as it stands (of `folders` alone where given), by
    folder: of `saved` (the record's checks, their files' digests and the file they are of), the
    check while its file is as PACo saved it; else `by_hand`'s check where the window holds one
    (its test), the user's."""
    checks, digests, file = saved
    user_check, holds = by_hand
    standing: dict[str, WindowCheck] = {}
    for window in _windows(run_folder):
        if folders is not None and window.folder not in folders:
            continue
        digest = _digest(run_folder / window.folder / file)
        if window.folder in checks and digest == digests.get(window.folder):
            standing[window.folder] = checks[window.folder]
        elif holds(window):
            standing[window.folder] = user_check
    return standing


def fix_picks(
    session: AssistantSession, fixes: Sequence[PickFix], processing_folder: Path, *, workers: int
) -> AssistantSession:
    """`session`'s run with `fixes` applied, on `workers` processes: a stretch's windows picked
    again below its `max_frequency_hz` and checked again within that band, the user's (BAND),
    their checks noting it (your_band), no longer left out by the user; a window whose band holds
    nothing to pick keeps its curve, noted so; or left out of the inversion (None). The profile then
    saved with its figures, the checks and the fixes added to the run's record. The run held
    meanwhile (computing). ValueError for no stretch, a stretch holding no window (the nearest
    named), a run being computed or in use on PAC's pages."""
    if not fixes:
        raise ValueError(
            "No stretch given: name one, from_m to to_m, picked again below max_frequency_hz or "
            "left out (null)."
        )
    run_folder = profile_run_folder(session, processing_folder)
    windows = [window for window in _windows(run_folder) if window.status == "succeeded"]
    left_out: list[float] = []
    repicks: dict[str, Callable[[], WindowCheck | None]] = {}
    bands_hz: dict[str, float] = {}
    said: list[str] = []
    for fix in fixes:
        within = [window for window in windows if in_stretch(window.xmid_m, fix)]
        low_m, high_m = sorted((fix.from_m, fix.to_m))
        if not within:
            nearest = _nearest_said([window.xmid_m for window in windows], (low_m + high_m) / 2)
            raise ValueError(f"No window's middle lies from {low_m:g} to {high_m:g} m: {nearest}.")
        if fix.max_frequency_hz is None:
            left_out += [window.xmid_m for window in within]
            said.append(f"{low_m:g}-{high_m:g} m left out")
        else:
            picking = PICKING.replace(min_frequency_hz=0.0, max_frequency_hz=fix.max_frequency_hz)
            for window in within:
                repicks[window.folder] = partial(_fixed, run_folder / window.folder, picking)
                bands_hz[window.folder] = fix.max_frequency_hz
            said.append(f"{low_m:g}-{high_m:g} m picked again below {fix.max_frequency_hz:g} Hz")
    repicked_m = [window.xmid_m for window in windows if window.folder in repicks]
    left_out += [
        xmid_m
        for xmid_m in session.left_out_m
        if not any(abs(xmid_m - one) <= XMID_MARGIN_M for one in repicked_m)
    ]
    with held(run_folder):
        fixed = each_window(run_folder, repicks, workers)
        save_profile_figures(run_folder, save_profile_products(run_folder))
        record = read_assistant_record(run_folder) or AssistantRun()
        standing = standing_checks(run_folder, record, fixed)
        repicked = {folder: check for folder, check in fixed.items() if check is not None}
        kept = {
            folder: _noted(
                standing.get(folder, WindowCheck(verdict="passed")),
                f"Nothing below {bands_hz[folder]:g} Hz to pick again, its curve kept.",
            )
            for folder, check in fixed.items()
            if check is None
        }
        if kept:
            said.append(f"nothing to pick again in {len(kept)} windows: their curves kept")
        digests = {
            folder: digest
            for folder, digest in record.curve_digests.items()
            if folder not in repicked
        }
        update_assistant_record(
            run_folder,
            event_now("picks", f"Fixed: {'; '.join(said)}.", "user"),
            curves={**record.curves, **repicked, **kept},
            curve_digests={**digests, **_digests(run_folder, repicked)},
        )
    return session.replace(fixes=(*session.fixes, *fixes), left_out_m=tuple(sorted(set(left_out))))


def _fixed(folder: Path, picking: Picking) -> WindowCheck | None:
    """Window folder `folder` picked again with a typed fix's `picking`, then checked, its band
    the user's (BAND), noted so; None where the band holds nothing to pick: its curve kept."""
    if not pick_window(folder, picking, removing=False):
        return None
    band = f"Picked again below {picking.max_frequency_hz:g} Hz, your band."
    return _noted(check_window(folder, picking, BAND), band)


def _noted(check: WindowCheck, said: str) -> WindowCheck:
    """`check` with the note `said` of the user's band (your_band), in place of any it held."""
    marks = (
        *(mark for mark in check.marks if mark.check != "your_band"),
        Mark(check="your_band", said=said),
    )
    return check.replace(marks=marks)


def _digests(run_folder: Path, folders: Iterable[str], file: str = CURVES_FILE) -> dict[str, str]:
    """The curves (or the `file` of another stage) of `folders`, run `run_folder`'s windows, as
    PACo saved them: their file's digest (_digest), those holding one."""
    return {
        folder: digest
        for folder in folders
        if (digest := _digest(run_folder / folder / file)) is not None
    }


def _digest(path: Path) -> str | None:
    """The SHA-256 of the file at `path`'s content (a copy of it the same), None where there is
    none."""
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else None


def _said(
    checks: Mapping[str, WindowCheck], kind: str = "curves", redone: str = "picked again"
) -> str:
    """What the checks of the `kind` found, in a line, those `redone` (retried) counted."""
    verdicts = [check.verdict for check in checks.values()]
    retried = sum(bool(check.retries) for check in checks.values())
    return (
        f"The {kind} checked: {verdicts.count('passed')} passed, {verdicts.count('marked')} "
        f"marked, {verdicts.count('refused')} refused, {retried} {redone}."
    )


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
    xmid: `left_out_m`, every one; None, as the picks start: left_out_now), on `workers`
    processes, with the inversion's prior and sampling as the user gave them (invert_windows: the
    bounds a window's curve gives where they are not given; each model checked, inverted again as
    its checks ask, never changing a setting the user gave, then along the profile); the profile
    then saved with its figures, the models the checks refuse left out of its section (sigpipe's
    save_section_left_out: each keeps its inversion, and one inverted again by hand on PAC's pages
    comes back in), the inversion's choices, the models' checks and their files' digests, the
    windows left out, the refused ones inverted anyway (taken back) and the inversions that failed
    added to the run's record (assistant.json): `session` ended, its sets' records removed (the
    run keeps its own; an ended session is never asked again). The run held meanwhile
    (computing). ValueError for a window left out that the run has not (the nearest
    named), nothing left to invert, a run being computed or in use on PAC's pages; once `stop` is
    set, Stopped with the windows inverted (StoppedInversion), each kept and recorded with its
    check (_record_stopped), the session not ended."""
    run_folder = profile_run_folder(session, processing_folder)
    windows = _windows(run_folder)
    standing = standing_checks(run_folder, read_assistant_record(run_folder))
    xmids_m = [window.xmid_m for window in windows]
    left = sorted(
        left_out_now(session, windows, standing) if left_out_m is None else set(left_out_m)
    )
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
    taken_back = tuple(
        unit for unit in units if unit in standing and standing[unit].verdict == "refused"
    )
    settings = with_settings(session.mode, settings_of(session))
    with held(run_folder):
        try:
            try:
                choices, models, failures = invert_windows(
                    run_folder,
                    units,
                    workers,
                    stop,
                    settings.prior,
                    settings.sampling,
                    frozenset(session.given),
                    on_progress=on_progress,
                )
            except Stopped as stopped:
                inverted = cast(Inverted, stopped.kept)
                _record_stopped(run_folder, len(units), *inverted)
                raise Stopped(StoppedInversion(windows=tuple(inverted[1]))) from None
            # The models an earlier inversion made of windows not inverted now (a stopped one's)
            # kept, each with its check: a refused one stays out of the section.
            record = read_assistant_record(run_folder) or AssistantRun()
            ended = {*models, *(failure.where for failure in failures)}
            kept = {unit: check for unit, check in record.models.items() if unit not in ended}
            refused = [unit for unit, check in models.items() if check.verdict == "refused"]
            save_section_left_out(
                run_folder,
                [*refused, *(unit for unit, check in kept.items() if check.verdict == "refused")],
            )
        finally:
            save_profile_figures(run_folder, save_profile_products(run_folder))
        said = f"The profile inverted: {len(units)} windows" + "".join(
            f", {count} {what}"
            for count, what in (
                (len(failures), "failed"),
                (len(left_out), "left out"),
                (len(taken_back), "refused taken back"),
                (len(kept), "inverted before kept"),
            )
            if count
        )
        out = f" The {len(refused)} refused left out of the profile's section." if refused else ""
        update_assistant_record(
            run_folder,
            event_now(
                "inversion", f"{said}. {_said(models, 'models', 'inverted again')}{out}", "paco"
            ),
            windows={
                **{unit: record.windows[unit] for unit in kept if unit in record.windows},
                **choices,
            },
            models={**kept, **models},
            model_digests={
                **{
                    unit: record.model_digests[unit]
                    for unit in kept
                    if unit in record.model_digests
                },
                **_digests(run_folder, models, RESULT_FILE),
            },
            left_out=left_out,
            taken_back=taken_back,
            failures=failures,
        )
    shutil.rmtree(session_folder(session, processing_folder) / RECORDS_FOLDER, ignore_errors=True)
    return session.replace(left_out_m=tuple(left), ended=True)


def _record_stopped(
    run_folder: Path,
    unit_count: int,
    choices: Mapping[str, tuple[Choice, ...]],
    models: Mapping[str, WindowCheck],
    failures: Sequence[Failure],
) -> None:
    """An inversion of `unit_count` windows of `run_folder` stopped, said in its record with the
    windows it inverted before (their `choices`, their `models`' checks and digests, the
    `failures`) over those the record held, the refused left out of the profile's section."""
    record = read_assistant_record(run_folder) or AssistantRun()
    refused = {unit for unit, check in models.items() if check.verdict == "refused"}
    save_section_left_out(run_folder, load_section_left_out(run_folder) | refused)
    ended = {*models, *(failure.where for failure in failures)}
    said = f"The inversion stopped: {len(models)} of {unit_count} windows inverted. "
    update_assistant_record(
        run_folder,
        event_now("inversion", said + _said(models, "models", "inverted again"), "paco"),
        windows={**record.windows, **choices},
        models={**record.models, **models},
        model_digests={**record.model_digests, **_digests(run_folder, models, RESULT_FILE)},
        failures=(*(one for one in record.failures if one.where not in ended), *failures),
    )


def profile_run_folder(session: AssistantSession, processing_folder: Path) -> Path:
    """`session`'s run's folder. ValueError before the profile is computed, or once its run was
    deleted (on PAC's pages: asked again, the profile is computed again)."""
    if session.run is None:
        raise ValueError("The profile is not computed yet: keep a row at every step first.")
    folder = processing_folder / session.profile / session.run
    if not folder.is_dir():
        raise ValueError(
            f"The profile's run {session.run} was deleted: ask the picks again (ask_again) to "
            "compute the profile again."
        )
    return folder


def _windows(run_folder: Path) -> list[WindowOutcome]:
    """The run's windows, in order along the profile, each middle to the micrometre
    (XMID_DIGITS)."""
    manifest = RunManifest.load(run_folder / MANIFEST_FILE)
    return sorted(
        (window.replace(xmid_m=round(window.xmid_m, XMID_DIGITS)) for window in manifest.windows),
        key=lambda window: window.xmid_m,
    )


def _picked(run_folder: Path, window: WindowOutcome) -> bool:
    """Whether `window` of the run succeeded with its mode 0 picked."""
    return window.status == "succeeded" and any(
        curve.mode == 0 for curve in load_curves(run_folder / window.folder)
    )


def _nearest_said(xmids_m: Sequence[float], place_m: float) -> str:
    """The two windows' middles nearest `place_m` along the profile, in a few words."""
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
def held(run_folder: Path) -> Generator[None]:
    """The run held as sigpipe's runner holds one (computing: PAC's pages read it as being
    computed), a hold of a moment (a page asking whether it is being computed) waited for up to
    HOLD_WAIT_S. ValueError for a run being computed or in use on PAC's pages longer."""
    deadline_s = time.monotonic() + HOLD_WAIT_S
    with contextlib.ExitStack() as held:
        while True:
            try:
                held.enter_context(computing(run_folder, wait=False))
                break
            except BlockingIOError:
                if time.monotonic() >= deadline_s:
                    raise ValueError(
                        f"Run {run_folder.name} is in use on PAC's pages: try again once it is "
                        "free."
                    ) from None
                time.sleep(HOLD_POLL_S)
        yield

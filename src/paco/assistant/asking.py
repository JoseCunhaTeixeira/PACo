"""The assistant's asking, which PACo's asking tools run: a session's next question asked
(next_question): its next step's set made at the places the kept length holds, a step left with a
single row, or one whose settings the user gave, kept without asking; every step kept, its profile
computed and its picks asked. And the user's answers that change the session first: a row kept
(keep_row), a step asked again (ask_step), settings given or records kept (give_profile). What was
done is said in a line."""

import itertools
import threading
from collections import Counter
from collections.abc import Callable, Collection, Mapping, Sequence
from pathlib import Path

from sigpipe.applications.profile.processing import ProfileProcessing
from sigpipe.objects.acquisition.profile import Profile
from sigpipe.objects.coordinate import POSITION_MARGIN_M
from sigpipe.pipelines.steps.records import SelectionFK

from paco.assistant.choices import MAX_PLACE_COUNT, MIN_PLACE_COUNT
from paco.assistant.cleaning import LeftOut
from paco.assistant.finishing import compute_profile, picks_question, profile_run_folder
from paco.assistant.profile_run import OnProgress
from paco.assistant.questions import (
    Asked,
    Question,
    ask,
    asked_question,
    question_file,
    set_question,
)
from paco.assistant.session import (
    AssistantSession,
    asked_place_count,
    back,
    drop_run,
    give,
    happened,
    keep,
    keep_records,
    next_step,
    processing,
    session_folder,
    set_places,
    settings_of,
)
from paco.assistant.sets import ImageSet, Lowered, SetRow, make_set, window_count
from paco.assistant.settings import INVERSION_HOLDERS, in_receivers, with_settings
from paco.assistant.steps import (
    SELECTION_THRESHOLD_SETTING,
    STEP_TITLES,
    STEPS,
    ProfileFacts,
    Row,
    StepName,
    given_row,
    own_rows,
    profile_facts,
    rows,
    step_of,
)

# How far two segment selection thresholds may differ and be the same.
THRESHOLD_MARGIN = 1e-9
# Why the cleaning leaves a record or traces out, in a few words, by G1's flag.
WHY: Mapping[str, str] = {
    "record_too_short": "too short for a noise window",
    "no_usable_band": "no usable band",
    "low_snr": "too little signal",
    "low_coherence": "noisy or scattered traces",
    "inconsistent_trigger": "its trigger differs from trace to trace",
    "dead_traces": "dead",
    "clipped_traces": "clipped",
    "nan_traces": "with NaN samples",
}


def next_question(
    session: AssistantSession,
    profile: Profile,
    profile_folder: Path,
    processing_folder: Path,
    *,
    values: Sequence[float | str] | None = None,
    cleaning: bool = False,
    workers: int,
    stop: threading.Event | None = None,
    on_started: Callable[[str], None] | None = None,
    on_progress: OnProgress | None = None,
) -> tuple[AssistantSession, Asked]:
    """`session`'s next question asked on `profile` (its records' files in
    `profile_folder`), on `workers` processes: its next step's set, of the rows at the user's own
    `values` (own_rows) or of the step's, rows the settings given make the same shown once, and a
    step left with a single row, or one whose settings the user gave, kept without asking; every
    step kept, its profile computed unless it is (compute_profile; again where its run was deleted),
    then its picks. Saved, the session
    and the question's file (ask), with what was done in a line: first what the records' cleaning
    left out (cleaning_said), where `cleaning` or once it changed, and where `cleaning` the
    trigger it moved. `on_started` is told a profile's run once it starts, `on_progress` where the
    work stands; `stop`, once set, stops it (Stopped). ValueError for `values` at the picks, or
    values that do not fit."""
    facts = profile_facts(profile, profile_folder, session.mode)
    session, found, kept_alone = rows_to_ask(session, facts, values)
    step = next_step(session)
    trigger_s: float | None = None
    # At the picks, the cleaning as last said, the records the user keeps since taken out.
    cleaned, told = session.cleaning_said, session.cleaning_left_out
    if told is not None:
        told = cleaning_told(told, session.records_kept)
        cleaned = cleaning_said(told, ())
    deleted = False
    if step is not None:
        image_set = make_set(
            session_folder(session, processing_folder),
            step,
            found,
            lambda row: processing(session, row),
            set_places(session, facts),
            profile,
            profile_folder,
            workers=workers,
            given=set(settings_of(session)),
            kept_records=session.records_kept,
            selection_fallbacks=selection_fallbacks(session, step, facts),
            stop=stop,
            on_progress=on_progress,
        )
        session = session.replace(records_left_out=tuple(image_set.left_out.records))
        trigger_s = image_set.trigger_s
        told = cleaning_told(image_set.left_out, session.records_kept)
        cleaned = cleaning_said(told, ())
        question = set_question(session, rows_cleaning(image_set, told, session.records_kept))
    else:
        if session.run is not None:
            try:
                profile_run_folder(session, processing_folder)
            except ValueError:  # its run deleted on PAC's pages
                deleted = True
        if session.run is None or deleted:
            session = compute_profile(
                session,
                profile,
                profile_folder,
                processing_folder,
                workers=workers,
                stop=stop,
                on_started=on_started,
                on_progress=on_progress,
            )
        question = picks_question(session, processing_folder)
    before = session.cleaning_left_out
    if before is not None and told is not None:
        # What it holds against what was said of it, as cleaning_change_said compares them: its
        # records in any order, its receivers' positions within their margin.
        change = cleaning_change_said(before, told)
        changed = bool(change)
    else:  # a session saved before what the cleaning held was kept: its profile compared
        changed = cleaned != session.cleaning_said
        change = cleaned if changed else ""
    said = [
        # The profile started or resumed: whole; else its change alone, never the whole again as
        # new.
        cleaned if cleaning else change,
        trigger_said(trigger_s) if cleaning and trigger_s is not None else "",
        *kept_alone,
        "The profile's run was deleted: computed again." if deleted else "",
        lowered_said(question.lowered) if question.lowered is not None else "",
        question_said(question, asked_place_count(session)),
    ]
    if changed:
        session = happened(
            session, "cleaning", cleaned or "The cleaning leaves nothing out.", "paco"
        )
    session, path = ask(
        session.replace(cleaning_said=cleaned, cleaning_left_out=told), question, processing_folder
    )
    asked = Asked(
        question=path.relative_to(processing_folder).as_posix(),
        said=" ".join(one for one in said if one),
    )
    return session, asked


def rows_to_ask(
    session: AssistantSession, facts: ProfileFacts, values: Sequence[float | str] | None = None
) -> tuple[AssistantSession, tuple[Row, ...], tuple[str, ...]]:
    """The rows to ask of `session`'s next step on `facts`, at the user's own `values` (own_rows)
    or the step's, rows the settings given make the same once (distinct_rows); each step left with
    a single row, or whose settings the user gave (given_row), kept without asking: the session,
    the rows (none once every step is kept), and each row kept so, said. ValueError for `values`
    once every step is kept, or values that do not fit."""
    if values is not None and next_step(session) is None:
        raise ValueError("Every step's row is kept: values are for a step's set, so name the step.")
    said: list[str] = []
    while (step := next_step(session)) is not None:
        kept = settings_of(session)
        if any(step_of(name) == step for name in session.given):
            yours = given_row(step, facts, kept)
            session = keep(session, yours, "user")
            detail = f" ({yours.detail})" if yours.detail else ""
            said.append(f"{STEP_TITLES[step]}: {yours.label}{detail}.")
            continue
        own = values is not None  # the user's, for this step alone
        found = distinct_rows(
            session,
            own_rows(step, values, facts, kept) if values is not None else rows(step, facts, kept),
        )
        values = None
        if len(found) > 1:
            return session, found, tuple(said)
        if not found:  # values given, none
            raise ValueError(f"The {STEP_TITLES[step]} set needs a row: give its values.")
        (only,) = found
        session = keep(session, only, "user" if own else "paco")
        said.append(f"{STEP_TITLES[step]} kept: {only.label}.")
    return session, (), tuple(said)


def keep_row(session: AssistantSession, row: int, processing_folder: Path) -> AssistantSession:
    """`session` with row `row` (from 1) of the set it asked last kept. ValueError before a set is
    asked, at the picks, for a row the set has not or one that images no place, or a set no
    longer the one to answer."""
    question = asked_question(session, processing_folder)
    step = next_step(session)
    if question.kind == "picks" or step is None:
        raise ValueError(
            "The picks are asked: fix them (fix_picks), invert (invert), or go back to a step "
            "(ask_again)."
        )
    if question.step != step:
        raise ValueError(f"The {STEP_TITLES[step]} set is not asked yet: ask it (ask_again).")
    if not 1 <= row <= len(question.rows):
        raise ValueError(f"Row {row}: the set has rows 1 to {len(question.rows)}.")
    chosen = question.rows[row - 1]
    if not any(chosen.pictures):
        why = next((error.rstrip(".") for error in chosen.errors if error), None)
        raise ValueError(
            f"Row {row} images no place{f' ({why})' if why else ''}: keep another row, or ask the "
            "step again at other values (ask_again)."
        )
    kept = Row(label=chosen.label, detail=chosen.detail, settings=chosen.settings)
    return keep(session, kept, "user", question_file(question))


def ask_step(
    session: AssistantSession, step: StepName | None, place_count: int | None
) -> AssistantSession:
    """`session` to ask `step` again (None: the step it asks), its row and every later step's
    dropped (back) and the settings the user gave of it taken back, its sets `place_count` places
    wide where given. ValueError for a step not asked yet, one not the method's, or places out of
    the choices' bounds."""
    if place_count is not None:
        if not MIN_PLACE_COUNT <= place_count <= MAX_PLACE_COUNT:
            raise ValueError(
                f"A set has between {MIN_PLACE_COUNT} and {MAX_PLACE_COUNT} places, not "
                f"{place_count}."
            )
        session = session.replace(place_count=place_count)
    if step is None:
        return session
    steps = STEPS[session.mode]
    asked = next_step(session)
    if step in steps and asked is not None and steps.index(step) > steps.index(asked):
        raise ValueError(
            f"{STEP_TITLES[step]} comes after {STEP_TITLES[asked]}: keep a row of "
            f"{STEP_TITLES[asked]} first."
        )
    given = {name: value for name, value in session.given.items() if step_of(name) != step}
    return back(session.replace(given=given), step)


def give_profile(
    session: AssistantSession,
    settings: Mapping[str, object],
    records_kept: Sequence[str],
    receiver_spacing_m: float,
) -> AssistantSession:
    """`session` with `settings` given over every row (a window in metres as the receivers it
    spans `receiver_spacing_m` apart: in_receivers), back at the first step kept whose settings
    they give (back: theirs now, the later steps asked again), and `records_kept` kept though the
    cleaning left them out, its profile's run dropped where they change its processing (computed
    again). ValueError for a setting sigpipe refuses, or a record the cleaning did not leave
    out."""
    before = _profile_of(session)
    if settings:
        given = in_receivers(settings, receiver_spacing_m)
        session = give(session, given)
        steps = {step_of(name) for name in given}
        again: StepName | None = next((one.step for one in session.kept if one.step in steps), None)
        if again is not None:
            session = back(session, again)
    if records_kept:
        session = keep_records(session, records_kept)
    if _profile_of(session) != before:
        session = drop_run(session)
    return session


def distinct_rows(session: AssistantSession, found: Sequence[Row]) -> tuple[Row, ...]:
    """`found` but each row whose processing in `session`, with the names it sets (the usual rules
    leave them alone), an earlier row's already is, and each row sigpipe refuses with the settings
    given over every row (a nearest shot beyond its farthest): they can make rows the same, or
    impossible. ValueError, the first's, where sigpipe refuses every row."""
    distinct: list[Row] = []
    seen: list[tuple[ProfileProcessing, frozenset[str]]] = []
    refused: ValueError | None = None
    for row in found:
        try:
            computed_from = (processing(session, row), frozenset(settings_of(session, row)))
        except ValueError as error:
            refused = refused or error
            continue
        if computed_from not in seen:
            seen.append(computed_from)
            distinct.append(row)
    if not distinct and refused is not None:
        raise refused
    return tuple(distinct)


def rows_cleaning(image_set: ImageSet, told: LeftOut, records_kept: Collection[str]) -> ImageSet:
    """`image_set` with what keeping each row changes in what the set says its cleaning leaves
    out (`told`), on the rows whose own cleaning differs (SetRow.cleaning, cleaning_change_said's),
    the records the user keeps (`records_kept`) not said."""
    return image_set.replace(
        rows=tuple(
            row
            if row.left_out is None
            else row.replace(
                cleaning=cleaning_change_said(told, cleaning_told(row.left_out, records_kept))
            )
            for row in image_set.rows
        )
    )


def cleaning_told(left_out: LeftOut, records_kept: Collection[str]) -> LeftOut:
    """What of the records' cleaning (`left_out`) is said: the records the user keeps
    (`records_kept`) taken out."""
    return left_out.replace(
        records={name: why for name, why in left_out.records.items() if name not in records_kept}
    )


def cleaning_said(left_out: LeftOut, records_kept: Collection[str]) -> str:
    """What the records' cleaning left out of the windows (`left_out`), in a line, each with why
    (WHY), the records the user keeps (`records_kept`) not among them; empty where nothing."""
    said = _left_out_parts(cleaning_told(left_out, records_kept))
    return f"The cleaning left out {'; '.join(said)}." if said else ""


def cleaning_change_said(before: LeftOut | None, after: LeftOut) -> str:
    """What the records' cleaning leaves out (`after`, as cleaning_told says it) against what was
    said of it (`before`, None where nothing was): whole where nothing was left out before, else
    what it now leaves out too and what no longer, in a line; empty where nothing changed. A fact
    is said once: never the whole again as if new."""
    if before is None or before == LeftOut():
        return cleaning_said(after, ())
    now = LeftOut(
        records={
            name: why for name, why in after.records.items() if before.records.get(name) != why
        },
        traces={
            name: counts
            for name, counts in after.traces.items()
            if before.traces.get(name) != counts
        },
        receivers_m=tuple(one for one in after.receivers_m if not _among(one, before.receivers_m)),
    )
    back = [
        *(name for name in before.records if name not in after.records),
        *(f"the traces of {name}" for name in before.traces if name not in after.traces),
    ]
    receivers_back = [one for one in before.receivers_m if not _among(one, after.receivers_m)]
    if receivers_back:
        back.append(f"the receivers at {_listed([f'{one:g} m' for one in receivers_back])}")
    said_now = "; ".join(_left_out_parts(now))
    no_longer = _listed(back, conjunction="or") if back else ""
    if said_now and no_longer:
        return f"The cleaning now leaves out {said_now} too, and no longer {no_longer}."
    if said_now:
        return f"The cleaning now leaves out {said_now} too."
    return f"The cleaning no longer leaves out {no_longer}." if no_longer else ""


def _left_out_parts(left_out: LeftOut) -> list[str]:
    """What `left_out` holds, a part each kind (its records, their traces, the receivers), each
    with why (WHY)."""
    records = [f"{name} ({WHY[why]})" for name, why in left_out.records.items()]
    traces = [
        f"{name} ({', '.join(f'{count} {WHY[why]}' for why, count in counts.items())})"
        for name, counts in left_out.traces.items()
    ]
    parts: list[str] = []
    if records:
        parts.append(_listed(records))
    if traces:
        parts.append(f"the traces of {_listed(traces)}")
    if left_out.receivers_m:
        positions = _listed([f"{position_m:g} m" for position_m in left_out.receivers_m])
        parts.append(f"the receivers at {positions} (off the amplitude decay)")
    return parts


def _among(position_m: float, positions_m: Sequence[float]) -> bool:
    """Whether `position_m` is one of `positions_m`, within POSITION_MARGIN_M."""
    return any(abs(position_m - one) <= POSITION_MARGIN_M for one in positions_m)


def trigger_said(trigger_s: float) -> str:
    """The trigger the mutes run with, the files' not standing, in a line."""
    return f"The shots' trigger is moved to {trigger_s:g} s, where their first breaks are."


def question_said(question: Question, place_count: int | None = None) -> str:
    """A question in a line as the choosing page shows it: its step, its rows' words and its
    windows' middles (a set at fewer than the `place_count` places asked: every window the profile
    holds); at the picks, in how many windows mode 0 is picked, which the checks refused, how many
    they picked again, what the user's fixes standing did (their checks' your_band notes), and
    the windows left out; how many windows failed, and why."""
    head = f"{question.title}, step {question.step_number} of {question.step_count}"
    places = f", {_places_said(question.places_m)}" if question.places_m else ""
    if question.kind == "set":
        rows = "; ".join(
            f"{number}. {row.label}" + (f", {row.detail}" if row.detail else "")
            for number, row in enumerate(question.rows, 1)
        )
        every = (
            " (every window the profile holds)"
            if place_count is not None and len(question.places_m) < place_count
            else ""
        )
        said = (
            f"{head}: {len(question.rows)} rows at {len(question.places_m)} places{every}"
            f"{places}: {rows}."
        )
        return f"{said} {failed}" if (failed := _failures_said(question.rows)) else said
    (row,) = question.rows
    said = [
        f"the profile is computed, mode 0 picked in {len(question.picked_m)} of "
        f"{len(row.pictures)} windows{places}"
    ]
    refused_m = [window.xmid_m for window in question.windows if window.verdict == "refused"]
    repicked = sum(window.repicked for window in question.windows)
    if refused_m:
        said.append(f"{len(refused_m)} refused by the checks, {_places_said(refused_m)}")
    if repicked:
        said.append(f"{repicked} picked again by the checks")
    bands = Counter(
        mark.said.rstrip(".")
        for window in question.windows
        for mark in window.marks
        if mark.check == "your_band"
    )
    for band, count in bands.items():
        said.append(f"{band}: {count} {'window' if count == 1 else 'windows'}")
    if question.left_out_m:
        said.append(f"left out: {_listed([f'{xmid_m:g} m' for xmid_m in question.left_out_m])}")
    said_all = f"{head}: {'; '.join(said)}."
    return f"{said_all} {failed}" if (failed := _failures_said(question.rows)) else said_all


def _places_said(places_m: Sequence[float]) -> str:
    """Windows by their middles: "xmid 4 to 16 m every 6 m" where three or more lie evenly
    spaced, else each: "xmid 4 and 8 m"."""
    gaps_m = [after_m - before_m for before_m, after_m in itertools.pairwise(places_m)]
    if len(gaps_m) >= 2 and all(abs(gap_m - gaps_m[0]) <= POSITION_MARGIN_M for gap_m in gaps_m):
        return f"xmid {places_m[0]:g} to {places_m[-1]:g} m every {gaps_m[0]:g} m"
    return f"xmid {_listed([f'{xmid_m:g}' for xmid_m in places_m])} m"


def _failures_said(rows: Sequence[SetRow]) -> str:
    """How many of a question's windows (`rows`' places holding a picture or an error) failed,
    and why: "1 of 4 windows failed: <why>."; for several reasons, each with how many windows it
    stopped, in the order met: "3 of 6 windows failed. 2: <why> 1: <why>"; "" where none did."""
    failed = [
        error if error.endswith(".") else f"{error}."
        for row in rows
        for error in row.errors
        if error is not None
    ]
    if not failed:
        return ""
    reasons = Counter(failed)
    said = f"{len(failed)} of {window_count(rows)} windows failed"
    if len(reasons) == 1:
        return f"{said}: {failed[0]}"
    return f"{said}. " + " ".join(f"{count}: {why}" for why, count in reasons.items())


def selection_fallbacks(
    session: AssistantSession, step: StepName, facts: ProfileFacts
) -> tuple[Row, ...]:
    """The Segment selection rows `step`'s set on `facts` falls back to where the profile's
    selection keeps no segment in some window (make_set): none unless the method selects segments
    after `step` and nothing of that step is set (kept or given: with_settings refuses a selection's
    setting beside the selection off); else the step's rows below the profile's threshold, highest
    first, Off last."""
    steps = STEPS[session.mode]
    settings = settings_of(session)
    if "segment_selection" not in steps[steps.index(step) + 1 :] or any(
        step_of(name) == "segment_selection" for name in settings
    ):
        return ()
    selection = with_settings(session.mode, settings).processing.windows.first(SelectionFK)
    assert selection is not None  # the method's preset selects segments
    lower: list[tuple[float, Row]] = []
    off: list[Row] = []
    for row in rows("segment_selection", facts, settings):
        threshold = row.settings.get(SELECTION_THRESHOLD_SETTING)
        if threshold is None:
            off.append(row)
        elif isinstance(threshold, float) and threshold < selection.threshold - THRESHOLD_MARGIN:
            lower.append((threshold, row))
    return (*(row for _, row in sorted(lower, key=lambda one: -one[0])), *off)


def lowered_said(lowered: Lowered) -> str:
    """A set made with a lower segment selection than its profile's (Lowered), said, with the
    places where the profile's kept none."""
    places = [f"{place_m:g} m" for place_m in lowered.failed_m]
    at = f" (at {_listed(places)})" if places else ""
    return (
        f"Segment selection {lowered.row.label.lower()} for this set: threshold "
        f"{lowered.threshold:g} kept no segment in {lowered.failed_count} of "
        f"{lowered.window_count} windows{at}."
    )


def _listed(items: Sequence[str], *, conjunction: str = "and") -> str:
    """ "a", "a and b", "a, b and c" (`conjunction` in place of "and")."""
    *others, last = items
    return f"{', '.join(others)} {conjunction} {last}" if others else last


def _profile_of(
    session: AssistantSession,
) -> tuple[ProfileProcessing, frozenset[str], tuple[str, ...]]:
    """What `session`'s profile is computed from: its processing, the names the usual rules leave
    alone (the inversion's apart) and the records the user keeps."""
    names = frozenset(
        name for name in settings_of(session) if name.partition(".")[0] not in INVERSION_HOLDERS
    )
    return processing(session), names, session.records_kept

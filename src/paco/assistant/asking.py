"""The assistant's asking, which PACo's asking tools run: a session's next question asked
(next_question): its next step's set made at the places the kept length holds, a step left with a
single row kept without asking; every step kept, its line computed and its picks asked. And the
user's answers that change the session first: a row kept (keep_row), a step asked again
(ask_step), settings given or records kept (give_line). What was done is said in a line."""

import threading
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

from sigpipe.applications.line.processing import LineProcessing
from sigpipe.objects.acquisition.profile import Profile

from paco.assistant.finishing import compute_line, picks_question
from paco.assistant.line_run import OnProgress
from paco.assistant.questions import Asked, Question, ask, asked_question, set_question
from paco.assistant.session import (
    AssistantSession,
    back,
    give,
    keep,
    keep_records,
    next_step,
    processing,
    session_folder,
    set_places,
    settings_of,
)
from paco.assistant.sets import MIN_PLACE_COUNT, make_set
from paco.assistant.settings import INVERSION_HOLDERS, in_receivers
from paco.assistant.steps import (
    STEP_TITLES,
    STEPS,
    LineFacts,
    Row,
    StepName,
    line_facts,
    own_rows,
    rows,
)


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
    """`session`'s next question asked on `profile`'s line (its records' files in
    `profile_folder`), on `workers` processes: its next step's set, of the rows at the user's own
    `values` (own_rows) or of the step's, rows the settings given make the same shown once, and a
    step left with a single row kept without asking; every step kept, its line computed unless it
    is (compute_line), then its picks. Saved, the session and the question's file (ask), with what
    was done in a line, the records' cleaning first where `cleaning` (cleaning_said). `on_started`
    is told a line's run once it starts, `on_progress` where the work stands; `stop`, once set,
    stops it (Stopped). ValueError for `values` at the picks, or values that do not fit."""
    line = line_facts(profile, profile_folder, session.mode)
    session, found, kept_alone = rows_to_ask(session, line, values)
    said = list(kept_alone)
    step = next_step(session)
    trigger_s: float | None = None
    if step is not None:
        image_set = make_set(
            session_folder(session, processing_folder),
            step,
            found,
            lambda row: processing(session, row),
            set_places(session, line),
            profile,
            profile_folder,
            workers=workers,
            given=set(settings_of(session)),
            kept_records=session.records_kept,
            stop=stop,
            on_progress=on_progress,
        )
        session = session.replace(records_left_out=image_set.records_left_out)
        trigger_s = image_set.trigger_s
        question = set_question(session, image_set)
    else:
        if session.run is None:
            session = compute_line(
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
    if cleaning:
        left_out = [name for name in session.records_left_out if name not in session.records_kept]
        said.insert(0, cleaning_said(left_out, trigger_s))
    session, path = ask(session, question, processing_folder)
    said.append(question_said(question))
    asked = Asked(
        question=path.relative_to(processing_folder).as_posix(),
        said=" ".join(one for one in said if one),
    )
    return session, asked


def rows_to_ask(
    session: AssistantSession, line: LineFacts, values: Sequence[float | str] | None = None
) -> tuple[AssistantSession, tuple[Row, ...], tuple[str, ...]]:
    """The rows to ask of `session`'s next step on `line`, at the user's own `values` (own_rows)
    or the step's, rows the settings given make the same once (distinct_rows); each step left with
    a single row kept without asking: the session, the rows (none once every step is kept), and
    each row kept so, said. ValueError for `values` once every step is kept, or values that do not
    fit."""
    if values is not None and next_step(session) is None:
        raise ValueError("Every step's row is kept: values are for a step's set, so name the step.")
    said: list[str] = []
    while (step := next_step(session)) is not None:
        kept = settings_of(session)
        found = distinct_rows(
            session,
            rows(step, line, kept) if values is None else own_rows(step, values, line, kept),
        )
        values = None  # the user's, for this step alone
        if len(found) > 1:
            return session, found, tuple(said)
        if not found:  # values given, none
            raise ValueError(f"The {STEP_TITLES[step]} set needs a row: give its values.")
        (only,) = found
        session = keep(session, only)
        said.append(f"{STEP_TITLES[step]} kept: {only.label}.")
    return session, (), tuple(said)


def keep_row(session: AssistantSession, row: int, processing_folder: Path) -> AssistantSession:
    """`session` with row `row` (from 1) of the set it asked last kept. ValueError before a set is
    asked, at the picks, for a row the set has not, or a set no longer the one to answer."""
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
    return keep(session, Row(label=chosen.label, detail=chosen.detail, settings=chosen.settings))


def ask_step(
    session: AssistantSession, step: StepName | None, place_count: int | None
) -> AssistantSession:
    """`session` to ask `step` again (None: the step it asks), its row and every later step's
    dropped (back), its sets `place_count` places wide where given. ValueError for a step not
    asked yet, one not the method's, or too few places."""
    if place_count is not None:
        if place_count < MIN_PLACE_COUNT:
            raise ValueError(f"A set has {MIN_PLACE_COUNT} places or more, not {place_count}.")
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
    return back(session, step)


def give_line(
    session: AssistantSession,
    settings: Mapping[str, object],
    records_kept: Sequence[str],
    receiver_spacing_m: float,
) -> AssistantSession:
    """`session` with `settings` given over every row (a window in metres as the receivers it
    spans `receiver_spacing_m` apart: in_receivers) and `records_kept` kept though the cleaning
    left them out, its line's run dropped where they change its processing (computed again).
    ValueError for a setting sigpipe refuses, or a record the cleaning did not leave out."""
    before = _line_of(session)
    if settings:
        session = give(session, in_receivers(settings, receiver_spacing_m))
    if records_kept:
        session = keep_records(session, records_kept)
    if session.run is not None and _line_of(session) != before:
        session = session.replace(run=None, fixes=(), left_out_m=())
    return session


def distinct_rows(session: AssistantSession, found: Sequence[Row]) -> tuple[Row, ...]:
    """`found` but each row whose processing in `session`, with the names it sets (the usual rules
    leave them alone), an earlier row's already is, and each row sigpipe refuses with the settings
    given over every row (a nearest shot beyond its farthest): they can make rows the same, or
    impossible. ValueError, the first's, where sigpipe refuses every row."""
    distinct: list[Row] = []
    seen: list[tuple[LineProcessing, frozenset[str]]] = []
    refused: ValueError | None = None
    for row in found:
        try:
            line = (processing(session, row), frozenset(settings_of(session, row)))
        except ValueError as error:
            refused = refused or error
            continue
        if line not in seen:
            seen.append(line)
            distinct.append(row)
    if not distinct and refused is not None:
        raise refused
    return tuple(distinct)


def cleaning_said(records_left_out: Sequence[str], trigger_s: float | None) -> str:
    """What the records' cleaning did, in a line: the records it left out, and the trigger the
    mutes run with where the files' triggers do not stand; empty where neither."""
    said: list[str] = []
    if records_left_out:
        *others, last = records_left_out
        named = f"{', '.join(others)} and {last}" if others else last
        said.append(f"The cleaning left out {named}: too little signal.")
    if trigger_s is not None:
        said.append(
            f"The shots' trigger is moved to {trigger_s:g} s, where their first breaks are."
        )
    return " ".join(said)


def question_said(question: Question) -> str:
    """A question in a line: its step and what it shows."""
    head = f"{question.title}, step {question.step_number} of {question.step_count}"
    if question.kind == "picks":
        (row,) = question.rows
        return f"{head}: the line is computed, {len(row.pictures)} windows picked."
    return f"{head}: {len(question.rows)} rows at {len(question.places_m)} places."


def _line_of(session: AssistantSession) -> tuple[LineProcessing, frozenset[str], tuple[str, ...]]:
    """What `session`'s line is computed from: its processing, the names the usual rules leave
    alone (the inversion's apart) and the records the user keeps."""
    names = frozenset(
        name for name in settings_of(session) if name.partition(".")[0] not in INVERSION_HOLDERS
    )
    return processing(session), names, session.records_kept

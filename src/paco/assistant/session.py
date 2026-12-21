"""The assistant's session with a profile: the rows the user kept at each step of the method's
(STEPS), the settings they gave, the records they keep though the cleaning left them out, the picks
they fixed and the windows they left out, the profile's run once computed, and its history. On disk
in the profile's processing folder (<processing>/<profile>/assistant/<id>/session.json, its sets and
questions beside), resumed by profile and method until it ends."""

import shutil
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path

from pydantic import Field
from sigpipe.applications.profile.processing import ProcessingMode, ProfileProcessing
from sigpipe.objects.model import Model

from paco.assistant.choices import choices
from paco.assistant.cleaning import LeftOut
from paco.assistant.record import Event, EventKind, Who, event_now, written
from paco.assistant.sets import RECORDS_FOLDER, places
from paco.assistant.settings import RECEIVER_COUNT_SETTING, with_settings
from paco.assistant.steps import STEP_TITLES, STEPS, ProfileFacts, Row, StepName, rows

# In a profile's processing folder, its sessions, a folder each; in a session's, its file.
SESSIONS_FOLDER = "assistant"
SESSION_FILE = "session.json"


class Kept(Model):
    """The row the user kept at a step."""

    step: StepName
    row: Row


class PickFix(Model):
    """A stretch of the profile, `from_m` to `to_m` (m), whose windows' picks the user cut above
    `max_frequency_hz` (picked again within it); None: its windows left out."""

    from_m: float
    to_m: float
    max_frequency_hz: float | None


class AssistantSession(Model):
    """A profile's session (`profile`, processed in `mode`): the places its sets show where the user
    asked (`place_count`; None, the choices'), the rows kept at each step, in order (`kept`), the
    settings the user gave over every row (`given`: with_settings' names), the picks fixed (`fixes`)
    and the windows left out (`left_out_m`, their middles), the records the cleaning left out
    (`records_left_out`) and those the user keeps (`records_kept`), what the cleaning left out as
    last said (`cleaning_said`, its line; `cleaning_left_out`, what it held, None where not known),
    the questions asked (`question_count`), the profile's run once computed (`run`, its id) and
    those it computed then dropped (`replaced_runs`: kept, PAC's run selector marks them), whether
    it ended, and its history (`history`: the cleaning said, the rows kept, the settings given),
    which the run's record takes."""

    id: str
    profile: str
    mode: ProcessingMode
    place_count: int | None = None
    kept: tuple[Kept, ...] = ()
    given: dict[str, object] = Field(default_factory=dict)
    fixes: tuple[PickFix, ...] = ()
    left_out_m: tuple[float, ...] = ()
    records_left_out: tuple[str, ...] = ()
    records_kept: tuple[str, ...] = ()
    cleaning_said: str = ""
    cleaning_left_out: LeftOut | None = None
    question_count: int = 0
    run: str | None = None
    replaced_runs: tuple[str, ...] = ()
    ended: bool = False
    history: tuple[Event, ...] = ()


def sessions_folder(profile: str, processing_folder: Path) -> Path:
    """The folder of `profile`'s sessions, in `processing_folder` (PAC's runs, by profile)."""
    return processing_folder / profile / SESSIONS_FOLDER


def session_folder(session: AssistantSession, processing_folder: Path) -> Path:
    """`session`'s folder: its file, its sets' records and pictures, its questions."""
    return sessions_folder(session.profile, processing_folder) / session.id


def session_name(session: AssistantSession) -> str:
    """`session`'s folder in the processing folder, as its questions name it:
    <profile>/assistant/<id>."""
    return f"{session.profile}/{SESSIONS_FOLDER}/{session.id}"


def start(
    profile: str, mode: ProcessingMode, processing_folder: Path, *, afresh: bool = False
) -> AssistantSession:
    """The latest session of `profile` in `mode` not ended (unfinished), unless `afresh`; else a
    new one (new; those it replaces end with end_replaced)."""
    resumed = None if afresh else unfinished(profile, mode, processing_folder)
    return resumed if resumed is not None else new(profile, mode, processing_folder)


def unfinished(
    profile: str, mode: ProcessingMode, processing_folder: Path
) -> AssistantSession | None:
    """The latest session of `profile` in `mode` not ended; None without one."""
    return next(_unended(profile, mode, processing_folder), None)


def new(profile: str, mode: ProcessingMode, processing_folder: Path) -> AssistantSession:
    """A new session of `profile` in `mode`, saved in a folder of its own."""
    folder = sessions_folder(profile, processing_folder)
    while True:
        session_id = str(max(map(int, _session_ids(folder)), default=0) + 1)
        try:
            (folder / session_id).mkdir(parents=True)
        except FileExistsError:
            continue  # another session started meanwhile
        break
    session = AssistantSession(id=session_id, profile=profile, mode=mode)
    save(session, processing_folder)
    return session


def discard(session: AssistantSession, processing_folder: Path) -> None:
    """`session`, made for a start refused before it asked anything: its folder removed."""
    shutil.rmtree(session_folder(session, processing_folder), ignore_errors=True)


def end_replaced(session: AssistantSession, processing_folder: Path) -> AssistantSession:
    """`session`, started afresh: the other sessions of its profile in its method not ended, ended,
    their sets' records removed."""
    for replaced in _unended(session.profile, session.mode, processing_folder):
        if replaced.id != session.id:
            save(replaced.replace(ended=True), processing_folder)
            shutil.rmtree(
                session_folder(replaced, processing_folder) / RECORDS_FOLDER, ignore_errors=True
            )
    return session


def save(session: AssistantSession, processing_folder: Path) -> None:
    """`session` written in its folder."""
    session.save(session_folder(session, processing_folder) / SESSION_FILE)


def load(profile: str, session_id: str, processing_folder: Path) -> AssistantSession:
    """Session `session_id` of `profile`, as last saved."""
    return AssistantSession.load(
        sessions_folder(profile, processing_folder) / session_id / SESSION_FILE
    )


def next_step(session: AssistantSession) -> StepName | None:
    """The first of the method's steps with no row kept; None once every step is."""
    kept = {one.step for one in session.kept}
    return next((step for step in STEPS[session.mode] if step not in kept), None)


def keep(
    session: AssistantSession, row: Row, by: Who, question: str | None = None
) -> AssistantSession:
    """`session` with `row` kept at its next step, its history saying so and who kept it (`by`;
    `question`: the step's question file, in the processing folder, where its set was asked).
    ValueError once every step is kept."""
    step = next_step(session)
    if step is None:
        raise ValueError("Every step's row is kept: go back to a step to choose it again.")
    kept = session.replace(kept=(*session.kept, Kept(step=step, row=row)))
    return happened(kept, "step", f"{STEP_TITLES[step]}: {row.label}", by, question)


def back(session: AssistantSession, step: StepName) -> AssistantSession:
    """`session` back at `step`: its row and those of every later step dropped, with the profile's
    run and what was fixed on its picks. ValueError for a step not the method's."""
    steps = STEPS[session.mode]
    if step not in steps:
        raise ValueError(
            f"{step} is no step of the {session.mode} profile: one of {', '.join(steps)}."
        )
    later = steps[steps.index(step) :]
    return drop_run(
        session.replace(kept=tuple(one for one in session.kept if one.step not in later))
    )


def drop_run(session: AssistantSession) -> AssistantSession:
    """`session` without its profile's run (computed again once its steps are kept), kept among
    those it replaced (replaced_runs), its fixes and left-out windows dropped with it."""
    if session.run is None:
        return session
    return session.replace(
        run=None,
        fixes=(),
        left_out_m=(),
        replaced_runs=(*session.replaced_runs, session.run),
    )


def replaced_runs(profile: str, processing_folder: Path) -> frozenset[str]:
    """The runs of `profile` (in `processing_folder`) its sessions computed then dropped, by id:
    every session's replaced_runs, one that cannot be read left out."""
    folder = sessions_folder(profile, processing_folder)
    replaced: set[str] = set()
    for session_id in _session_ids(folder):
        try:
            replaced.update(load(profile, session_id, processing_folder).replaced_runs)
        except OSError, ValueError:  # pydantic's ValidationError a ValueError
            continue
    return frozenset(replaced)


def give(session: AssistantSession, settings: Mapping[str, object]) -> AssistantSession:
    """`session` with `settings` (with_settings' names) given, over every row. ValueError, every
    problem on a line of its own, for a setting sigpipe refuses."""
    given = {**session.given, **settings}
    with_settings(session.mode, settings_of(session.replace(given=given)))
    said = ", ".join(f"{name} {written(value)}" for name, value in settings.items())
    return happened(session.replace(given=given), "given", said, "user")


def happened(
    session: AssistantSession, kind: EventKind, said: str, by: Who, question: str | None = None
) -> AssistantSession:
    """`session` with what happens now in its history, decided `by` (event_now)."""
    return session.replace(history=(*session.history, event_now(kind, said, by, question)))


def keep_records(session: AssistantSession, names: Sequence[str]) -> AssistantSession:
    """`session` with the records `names` kept though the cleaning left them out. ValueError for
    a name the cleaning did not leave out, saying which it did."""
    refused = [name for name in names if name not in session.records_left_out]
    if refused:
        left_out = ", ".join(session.records_left_out) or "none"
        raise ValueError(
            f"The cleaning did not leave out {', '.join(refused)}; it left out: {left_out}."
        )
    return session.replace(records_kept=tuple(sorted({*session.records_kept, *names})))


def settings_of(session: AssistantSession, row: Row | None = None) -> dict[str, object]:
    """The settings of `session`'s profile: the kept rows', `row`'s, then those given over them."""
    settings: dict[str, object] = {}
    for one in session.kept:
        settings |= one.row.settings
    if row is not None:
        settings |= row.settings
    return settings | session.given


def processing(session: AssistantSession, row: Row | None = None) -> ProfileProcessing:
    """The processing of `session`'s profile: the method's preset with the kept rows' settings,
    `row`'s and those given; a step not kept yet, the preset's."""
    return with_settings(session.mode, settings_of(session, row)).processing


def set_places(session: AssistantSession, facts: ProfileFacts) -> tuple[float, ...]:
    """The places of `session`'s next set on `facts`: the window lengths' at the shortest length's
    places (a longer window that does not fit one, hatched there); every later set's at the kept
    length's."""
    if next_step(session) == "window_length":
        shortest = rows("window_length", facts, settings_of(session))[0]
        count = shortest.settings[RECEIVER_COUNT_SETTING]
    else:
        count = processing(session).windowing.receiver_count
    assert isinstance(count, int)
    return places(facts, count, asked_place_count(session))


def asked_place_count(session: AssistantSession) -> int:
    """The places `session`'s sets are asked at: the user's, else the choices'."""
    return choices().place_count if session.place_count is None else session.place_count


def _unended(
    profile: str, mode: ProcessingMode, processing_folder: Path
) -> Iterator[AssistantSession]:
    """The sessions of `profile` in `mode` not ended, the latest first; one that cannot be read
    (its file broken or missing) never resumed."""
    folder = sessions_folder(profile, processing_folder)
    for session_id in sorted(_session_ids(folder), key=int, reverse=True):
        try:
            session = load(profile, session_id, processing_folder)
        except OSError, ValueError:  # pydantic's ValidationError a ValueError
            continue
        if session.mode == mode and not session.ended:
            yield session


def _session_ids(folder: Path) -> list[str]:
    """The ids of the sessions in `folder`."""
    if not folder.is_dir():
        return []
    return [path.name for path in folder.iterdir() if path.name.isdigit()]

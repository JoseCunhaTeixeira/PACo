"""The assistant's questions as files (ask): a set to choose a row of, or the profile's picks; each
in its session's folder (questions/<number>.json), which PAC's choosing page reads. What a tool that
asks answers (Asked): the question's file and a line said to the user. What the user's answer on
the choosing page names (Answering): its question, and the row kept or the windows left out."""

from pathlib import Path
from typing import Literal

from pydantic import Field
from sigpipe.objects.model import Model

from paco.assistant.record import Mark, WindowVerdict
from paco.assistant.session import (
    AssistantSession,
    save,
    session_folder,
    session_name,
)
from paco.assistant.sets import ImageSet, Lowered, SetRow
from paco.assistant.steps import STEP_TITLES, STEPS, StepName, step_of

# In a session's folder, its questions, a file each by number.
QUESTIONS_FOLDER = "questions"


class KeptView(Model):
    """A row kept at a step, as the choosing page lists it: the step's title, the row's label."""

    title: str
    label: str


class Asked(Model):
    """What a tool that asks the user answers: the question's file (`question`, in the processing
    folder) and a line said to the user (`said`), the turn's answer."""

    question: str
    said: str


class Answering(Model):
    """What the user's answer on the choosing page names, which a turn carries to the tools: the
    question it answers (`question`, its file as question_file names it), and the row kept (from
    1) or the windows left out at the picks (`left_out_m`, their middles); neither for a remark."""

    question: str
    row: int | None = None
    left_out_m: tuple[float, ...] | None = None


class WindowState(Model):
    """A window at the picks as PACo's checks judged its curve (a WindowCheck), by its middle
    (`xmid_m`): its verdict, what they found (`marks`, why), and whether they picked it again
    (`repicked`). A curve picked by hand passes, marked by_hand."""

    xmid_m: float
    verdict: WindowVerdict
    marks: tuple[Mark, ...] = ()
    repicked: bool = False


class Question(Model):
    """A question to the user, the `number`-th of its session (`session`: its folder, in the
    processing folder): a set to keep a row of (`kind` "set", at `step`), or the profile's picks
    ("picks", of run `run`: <profile>/<run id>); the step's place among the method's and the picks
    (`step_number` of `step_count`), its `title`, the rows kept before it and the settings the user
    gave over every row that no step asks (`given`, with_settings' names: given_view), its rows'
    pictures at `places_m`, and at the picks the windows whose mode 0 is picked (`picked_m`),
    those left out (`left_out_m`), by their middles, and each one's check (`windows`: the refused
    start left out). A set whose row kept computes the profile says
    so (`computes_profile`): the last step's, or one whose every later step's setting the user gave
    (rows_to_ask keeps those without asking); a set made with a lower segment selection than the
    profile's says which (`lowered`, ImageSet's)."""

    number: int
    kind: Literal["set", "picks"]
    session: str
    step: StepName | None
    step_number: int
    step_count: int
    title: str
    kept: tuple[KeptView, ...]
    given: dict[str, object] = Field(default_factory=dict)
    places_m: tuple[float, ...]
    rows: tuple[SetRow, ...]
    run: str | None
    picked_m: tuple[float, ...] = ()
    left_out_m: tuple[float, ...] = ()
    windows: tuple[WindowState, ...] = ()
    computes_profile: bool = False
    lowered: Lowered | None = None


def set_question(session: AssistantSession, image_set: ImageSet) -> Question:
    """`session`'s next question: keep a row of `image_set`."""
    steps = STEPS[session.mode]
    later = steps[steps.index(image_set.step) + 1 :]
    return Question(
        number=session.question_count + 1,
        kind="set",
        session=session_name(session),
        step=image_set.step,
        step_number=steps.index(image_set.step) + 1,
        step_count=len(steps) + 1,  # the picks last
        title=STEP_TITLES[image_set.step],
        kept=kept_views(session),
        given=given_view(session),
        places_m=image_set.places_m,
        rows=image_set.rows,
        run=None,
        computes_profile=all(
            any(step_of(name) == step for name in session.given) for step in later
        ),
        lowered=image_set.lowered,
    )


def ask(
    session: AssistantSession, question: Question, processing_folder: Path
) -> tuple[AssistantSession, Path]:
    """`question` written in `session`'s folder (questions/<number>.json), the session counting
    it, saved: the session and the question's file."""
    path = processing_folder / question_file(question)
    path.parent.mkdir(parents=True, exist_ok=True)
    question.save(path)
    session = session.replace(question_count=question.number)
    save(session, processing_folder)
    return session, path


def question_file(question: Question) -> str:
    """`question`'s file, in the processing folder: <session folder>/questions/<number>.json."""
    return _numbered_file(question.session, question.number)


def waiting_file(session: AssistantSession) -> str:
    """The file of the question `session` waits on, its last asked, as question_file names it."""
    return _numbered_file(session_name(session), session.question_count)


def _numbered_file(session: str, number: int) -> str:
    """The file of question `number` of the session whose folder is `session`."""
    return f"{session}/{QUESTIONS_FOLDER}/{number}.json"


def kept_views(session: AssistantSession) -> tuple[KeptView, ...]:
    """The rows kept at `session`'s steps, as a question lists them."""
    return tuple(KeptView(title=STEP_TITLES[one.step], label=one.row.label) for one in session.kept)


def given_view(session: AssistantSession) -> dict[str, object]:
    """The settings the user gave over every row of `session`'s profile that no step asks, as a
    question lists them: a step's shows as its row kept (step_of)."""
    return {name: value for name, value in session.given.items() if step_of(name) is None}


def asked_question(session: AssistantSession, processing_folder: Path) -> Question:
    """The question `session` asked last. ValueError before its first."""
    if session.question_count == 0:
        raise ValueError("Nothing is asked yet: start the profile (start) first.")
    path = (
        session_folder(session, processing_folder)
        / QUESTIONS_FOLDER
        / f"{session.question_count}.json"
    )
    return Question.load(path)

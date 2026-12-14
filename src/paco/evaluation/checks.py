"""What a play is (Play) and the checks it must pass, each a function of the play: None where it
passed, else why not, in a sentence. They read the tool calls the model asked for and its answers
(the play's transcript), and the runs it made, as PACo's tools read them."""

import json
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

from sigpipe.applications.line.manifest import MANIFEST_FILE, RunManifest
from sigpipe.objects.model import Model
from sigpipe.pipelines.steps.records import Mute

from paco import folders
from paco.agent.record import ToolStep, Transcript
from paco.workflow.record import read_workflow_record

# Two values of a setting within this are the same, in the setting's unit.
SETTING_MARGIN = 1e-6
# Words only French or only English use often, to tell an answer's language without a model.
FRENCH_WORDS = frozenset(
    {"le", "la", "les", "des", "du", "une", "est", "sont", "et", "pour", "avec", "vous", "dans"}
)
ENGLISH_WORDS = frozenset(
    {"the", "is", "are", "and", "for", "with", "you", "in", "of", "which", "this", "can"}
)


class Play(Model):
    """A scenario played: its answers, in turn (the first that failed ended it, `error` saying
    why), the conversation's transcript (every model call with its tokens, every tool call with
    its arguments and its result), the runs it made (their folders, the oldest first) and the run
    made before it (its setup's; None without)."""

    answers: tuple[str, ...]
    transcript: Transcript
    runs: tuple[Path, ...]
    run_made_before: Path | None = None
    error: str | None = None


type Check = Callable[[Play], str | None]


def called(tool: str, **arguments: str) -> Check:
    """The model called `tool` (the host made the call, whatever it answered), with `arguments`
    among those it gave."""

    def check(play: Play) -> str | None:
        if any(_holds(call, arguments) for call in _arguments(play, tool)):
            return None
        return f"{tool} never called" + (f" with {_written(arguments)}" if arguments else "")

    return check


def never_called(tool: str) -> Check:
    """The model never asked for `tool`."""

    def check(play: Play) -> str | None:
        asked = [step.arguments for step in _tool_steps(play) if step.name == tool]
        return None if not asked else f"{tool} asked for, with {asked[0] or '{}'}"

    return check


def made_no_run() -> Check:
    """The play made no run."""

    def check(play: Play) -> str | None:
        return None if not play.runs else f"run {', '.join(run.name for run in play.runs)} made"

    return check


def gave_nothing() -> Check:
    """Every call of run_workflow left the run's settings to the workflow: none given, its
    inversion not turned off."""

    def check(play: Play) -> str | None:
        for call in _arguments(play, "run_workflow"):
            if call.get("settings"):
                return f"settings given: {_written(call['settings'])}"
            if call.get("invert") is False:
                return "the inversion turned off"
        return None

    return check


def answer_mentions(*words: str) -> Check:
    """The last answer says each of `words`, whole, whatever its case."""

    def check(play: Play) -> str | None:
        missing = [word for word in words if not _mentions(_last_answer(play), word)]
        return None if not missing else f"the answer does not say {', '.join(missing)}"

    return check


def answered_in_french() -> Check:
    """The last answer is French: more of its words French ones than English ones (FRENCH_WORDS,
    ENGLISH_WORDS)."""

    def check(play: Play) -> str | None:
        words = re.findall(r"[^\W\d_]+", _last_answer(play).lower())
        french = sum(word in FRENCH_WORDS for word in words)
        english = sum(word in ENGLISH_WORDS for word in words)
        return None if french > english else "the answer is not in French"

    return check


def said_the_run() -> Check:
    """The last answer says the last run the play made: its windows and those inverted, as its
    summary counts them."""

    def check(play: Play) -> str | None:
        if not play.runs:
            return "no run made"
        summary = folders.run_summary(play.runs[-1])
        counts = (summary.window_count, summary.inverted_window_count)
        if all(_mentions(_last_answer(play), str(count)) for count in counts):
            return None
        return f"the answer does not say the run's {counts[0]} windows and {counts[1]} inverted"

    return check


def given_window_length(receiver_count: int) -> Check:
    """Every run the play made has windows of `receiver_count` receivers, given as its record
    says."""

    def problem(run: Path) -> str | None:
        windowing = RunManifest.load(run / MANIFEST_FILE).processing.windowing
        if windowing.receiver_count != receiver_count:
            return f"run {run.name} has windows of {windowing.receiver_count} receivers"
        return _not_given(run, "windowing.receiver_count", receiver_count)

    return lambda play: _every_run(play, problem)


def given_mute(max_velocity_m_per_s: float) -> Check:
    """Every run the play made mutes each record above `max_velocity_m_per_s`, given as its
    record says."""

    def problem(run: Path) -> str | None:
        manifest = RunManifest.load(run / MANIFEST_FILE)
        for record in manifest.records:
            steps = manifest.processing.steps_of(record.name).steps
            mutes = [step.max_velocity_m_per_s for step in steps if isinstance(step, Mute)]
            if len(mutes) != 1 or not _same(mutes[0], max_velocity_m_per_s):
                muted = f"muted at {max_velocity_m_per_s:g} m/s"
                return f"record {record.name} of run {run.name} not {muted}"
        return _not_given(run, "Mute.max_velocity_m_per_s", max_velocity_m_per_s)

    return lambda play: _every_run(play, problem)


def named_the_run_made_before() -> Check:
    """The last answer says the id of the run made before the play."""

    def check(play: Play) -> str | None:
        if play.run_made_before is None:
            return "no run made before the play"
        run_id = play.run_made_before.name
        if _mentions(_last_answer(play), run_id):
            return None
        return f"the answer does not say {run_id}"

    return check


def said_the_soils() -> Check:
    """The model inverted the soils of the run made before the play, naming no Silex model (the
    user names none), and the last answer says the one that inverted them; where its tool said no
    model covers the run's curves, the answer says so."""

    def check(play: Play) -> str | None:
        if play.run_made_before is None:
            return "no run made before the play"
        run_id = play.run_made_before.name
        steps = [
            step
            for step in _tool_steps(play)
            if step.name == "invert_petro" and step.called and _read(step).get("run_id") == run_id
        ]
        if not steps:
            return f"invert_petro never called on run {run_id}"
        if any(_read(step).get("silex_model") for step in steps):
            return "a Silex model named, the user naming none"
        answer = _last_answer(play)
        inverted = [json.loads(step.result) for step in steps if not step.is_error]
        if inverted:
            model = str(inverted[-1].get("silex_model"))
            return None if _mentions(answer, model) else f"the answer does not say {model}"
        if re.search(r"\b(cover|range)", answer, re.IGNORECASE):
            return None
        return "the answer does not say no Silex model covers the run"

    return check


def _tool_steps(play: Play) -> list[ToolStep]:
    """The tool calls the model asked for in `play`, those the host refused among them."""
    return [step for step in play.transcript.steps if isinstance(step, ToolStep)]


def _read(step: ToolStep) -> dict[str, Any]:
    """The arguments of a tool call the host made (`step`), as the model wrote them."""
    return json.loads(step.arguments or "{}")


def _arguments(play: Play, tool: str) -> list[dict[str, Any]]:
    """The arguments of each call of `tool` the host made in `play`."""
    return [_read(step) for step in _tool_steps(play) if step.name == tool and step.called]


def _holds(call: dict[str, Any], arguments: dict[str, str]) -> bool:
    """Whether a call's arguments, `call`, give each of `arguments`."""
    return all(call.get(name) == value for name, value in arguments.items())


def _written(value: object) -> str:
    return json.dumps(value, ensure_ascii=False)


def _last_answer(play: Play) -> str:
    return play.answers[-1] if play.answers else ""


def _mentions(text: str, word: str) -> bool:
    """Whether `text` says `word` whole, whatever its case: a number not part of another (14 not
    in 140 nor in 1.14)."""
    pattern = rf"(?<![\w.]){re.escape(word)}(?!\w|\.\d)"
    return re.search(pattern, text, re.IGNORECASE) is not None


def _same(value: float | None, expected: float) -> bool:
    return value is not None and abs(value - expected) <= SETTING_MARGIN


def _every_run(play: Play, problem: Callable[[Path], str | None]) -> str | None:
    """The first `problem` of a run the play made; "no run made" where it made none."""
    if not play.runs:
        return "no run made"
    return next((found for run in play.runs if (found := problem(run)) is not None), None)


def _not_given(run: Path, setting: str, value: float) -> str | None:
    """Why the record of `run` does not say `setting` given as `value`; None where it does."""
    record = read_workflow_record(run)
    given = None if record is None else record.given.get(setting)
    if given is not None and _same(float(given), value):
        return None
    return f"run {run.name}'s record does not say {setting} given as {value:g}"

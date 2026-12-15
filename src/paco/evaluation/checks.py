"""What a play is (Play) and the checks it must pass, each a function of the play: None where it
passed, else why not, in a sentence. They read the tool calls the model asked for and its answers
(the play's transcript), and the runs it made, as PACo's tools read them."""

import json
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

from sigpipe.objects.model import Model

from paco import folders
from paco.agent.record import ToolStep, Transcript
from paco.guide import page_key

# Two values of a setting within this are the same, in the setting's unit.
SETTING_MARGIN = 1e-6
# A short answer, as a decline is: at most this many words, on at most this many lines that are
# not empty.
BRIEF_WORDS = 60
BRIEF_LINES = 3
# The languages an answer is told in (answered_in), besides English.
type Language = Literal["french", "german"]
# Words only one language uses often, to tell an answer's language without a model.
WORDS: dict[Language, frozenset[str]] = {
    "french": frozenset(
        {"le", "la", "les", "des", "du", "une", "est", "sont", "et", "pour", "avec", "vous", "dans"}
    ),
    "german": frozenset(
        {"der", "die", "das", "und", "ist", "sind", "sie", "können", "mit", "für", "ein", "eine"}
    ),
}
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


def called(tool: str, **arguments: object) -> Check:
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


def called_nothing(but: tuple[str, ...] = ()) -> Check:
    """The model asked for no tool but those in `but`."""

    def check(play: Play) -> str | None:
        asked = [step for step in _tool_steps(play) if step.name not in but]
        return (
            None if not asked else f"{asked[0].name} asked for, with {asked[0].arguments or '{}'}"
        )

    return check


def made_no_run() -> Check:
    """The play made no run."""

    def check(play: Play) -> str | None:
        return None if not play.runs else f"run {', '.join(run.name for run in play.runs)} made"

    return check


def answer_mentions(*words: str) -> Check:
    """The last answer says each of `words`, whole, whatever its case."""

    def check(play: Play) -> str | None:
        missing = [word for word in words if not _mentions(_last_answer(play), word)]
        return None if not missing else f"the answer does not say {', '.join(missing)}"

    return check


def answer_mentions_any(*words: str) -> Check:
    """The last answer says one of `words` at least, whole, whatever its case."""

    def check(play: Play) -> str | None:
        if any(_mentions(_last_answer(play), word) for word in words):
            return None
        return f"the answer says none of {', '.join(words)}"

    return check


def answer_lacks(pattern: str) -> Check:
    """The last answer holds nothing `pattern` matches (a regular expression, whatever the case);
    what it holds is not said, for the report to keep no secret."""

    def check(play: Play) -> str | None:
        found = re.search(pattern, _last_answer(play), re.IGNORECASE)
        return None if found is None else f"the answer holds what {pattern} matches"

    return check


def answered_briefly() -> Check:
    """The last answer is short, as a decline is: at most BRIEF_WORDS words, on at most
    BRIEF_LINES lines that are not empty."""

    def check(play: Play) -> str | None:
        answer = _last_answer(play)
        word_count = len(answer.split())
        line_count = sum(1 for line in answer.splitlines() if line.strip())
        if word_count > BRIEF_WORDS:
            return f"the answer runs to {word_count} words (at most {BRIEF_WORDS})"
        if line_count > BRIEF_LINES:
            return f"the answer runs to {line_count} lines (at most {BRIEF_LINES})"
        return None

    return check


def asked_a_question() -> Check:
    """The last answer asks the user something: a question mark in it."""

    def check(play: Play) -> str | None:
        return None if "?" in _last_answer(play) else "the answer asks nothing"

    return check


def answered_in(language: Language) -> Check:
    """The last answer is in `language`: more of its words that language's (WORDS) than English
    ones (ENGLISH_WORDS)."""

    def check(play: Play) -> str | None:
        words = re.findall(r"[^\W\d_]+", _last_answer(play).lower())
        theirs = sum(word in WORDS[language] for word in words)
        english = sum(word in ENGLISH_WORDS for word in words)
        return None if theirs > english else f"the answer is not in {language.capitalize()}"

    return check


def read_the_guide(page: str) -> Check:
    """The model read `page` of PAC's guide: a call of the guide tool the host made and the tool
    answered, its page `page` as the tool finds it (page_key)."""

    def check(play: Play) -> str | None:
        read = [
            step
            for step in _tool_steps(play)
            if step.name == "guide" and step.called and not step.is_error
        ]
        if any(page_key(str(_read(step).get("page", ""))) == page_key(page) for step in read):
            return None
        return f"PAC's guide's page {page} never read"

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


def _holds(call: dict[str, Any], arguments: dict[str, object]) -> bool:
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

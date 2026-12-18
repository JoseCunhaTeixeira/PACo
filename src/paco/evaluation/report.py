"""The evaluation's report: each play judged (why each check it failed failed), each scenario's
pass rate against its threshold, and the model's tokens (read, from the cache, written: its cost
is told from them), written as JSON and said as text."""

from collections.abc import Sequence
from datetime import datetime
from pathlib import Path

from sigpipe.objects.model import Model

from paco.agent.record import ModelStep, Tokens, Transcript, tokens
from paco.evaluation.checks import Check, Play
from paco.evaluation.scenarios import Scenario

# Two pass rates within this are the same.
RATE_MARGIN = 1e-9


class PlayReport(Model):
    """A play judged: why each check it failed failed (none: it passed), the model's tokens over
    it (None: its API told none) and its transcript."""

    failures: tuple[str, ...]
    tokens: Tokens | None
    transcript: Transcript


class ScenarioReport(Model):
    """A scenario's plays judged: the fraction of them that passed (`pass_rate`) and the one it must
    reach (`threshold`)."""

    name: str
    pass_rate: float
    threshold: float
    plays: tuple[PlayReport, ...]


class Report(Model):
    """An evaluation: when it started, the model it played (its name; None: it has none), the
    prompts' version and each scenario's plays."""

    started_at: datetime
    model: str | None
    prompt_version: str
    scenarios: tuple[ScenarioReport, ...]


def judged(scenario: Scenario, play: Play) -> PlayReport:
    """`play` of `scenario` judged by its checks; one that ended before its last answer failed
    for it alone."""
    if play.error is not None:
        failures = (f"no answer: {play.error}",)
    else:
        failures = tuple(failed for check in scenario.checks if (failed := _ran(check, play)))
    return PlayReport(
        failures=failures, tokens=tokens(play.transcript.steps), transcript=play.transcript
    )


def scenario_report(scenario: Scenario, plays: Sequence[PlayReport]) -> ScenarioReport:
    """`scenario`'s `plays`, judged: their pass rate, and its threshold."""
    passed = sum(not play.failures for play in plays)
    return ScenarioReport(
        name=scenario.name,
        pass_rate=passed / len(plays),
        threshold=scenario.pass_rate,
        plays=tuple(plays),
    )


def write_report(report: Report, out: Path) -> Path:
    """`report` written in folder `out` as evaluation-<when it started>.json: its path."""
    path = out / f"evaluation-{report.started_at:%Y%m%d-%H%M%S}.json"
    report.save(path)
    return path


def format_report(report: Report) -> str:
    """`report` as text: each scenario passed or not, its pass rate and its threshold, why each
    failed check failed (in how many plays), then the model's tokens and calls over them all."""
    plays = [play for scenario in report.scenarios for play in scenario.plays]
    lines = [
        f"PACo's chat evaluated with {report.model or 'a model without a name'}, "
        f"{report.prompt_version}, {report.started_at:%Y-%m-%d %H:%M} UTC:"
    ]
    for scenario in report.scenarios:
        passed = scenario.pass_rate >= scenario.threshold - RATE_MARGIN
        lines.append(
            f"  {'passed' if passed else 'FAILED'}  {scenario.name}: {scenario.pass_rate:.0%} of "
            f"{len(scenario.plays)} plays (at least {scenario.threshold:.0%})"
        )
        failures = [failure for play in scenario.plays for failure in play.failures]
        lines += [
            f"      {failures.count(failure)}x {failure}" for failure in dict.fromkeys(failures)
        ]
    spent = sum((play.tokens for play in plays if play.tokens is not None), Tokens())
    calls = sum(isinstance(step, ModelStep) for play in plays for step in play.transcript.steps)
    lines.append(
        f"The model's tokens: {spent.prompt_token_count:,} read ({spent.cached_token_count:,} "
        f"from the cache), {spent.completion_token_count:,} written, over {calls:,} calls."
    )
    return "\n".join(lines)


def _ran(check: Check, play: Play) -> str | None:
    """Why `play` fails `check`, an error checking it its failure: the other checks still made,
    the plays still reported."""
    try:
        return check(play)
    except Exception as error:
        return f"not checked: {type(error).__name__}: {error}"

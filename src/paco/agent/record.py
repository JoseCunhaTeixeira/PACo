"""What happened in a conversation, step by step: for the user to review."""

import secrets
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import Field
from sigpipe.objects.model import Model


class ModelStep(Model):
    """One call to the model."""

    kind: Literal["model"] = "model"
    duration_s: float
    prompt_tokens: int | None  # the context it read: the number to watch in an 8k window
    completion_tokens: int | None
    # How many it asked for; 0 when it answered the user.
    tool_call_count: int
    # Of the prompt's tokens, those the server read from its cache (none in older transcripts).
    cached_tokens: int | None = None


class ToolStep(Model):
    """One tool call the model asked for."""

    kind: Literal["tool"] = "tool"
    name: str
    arguments: str  # as the model wrote them
    # False when the host refused it: invalid arguments, over the budget, the repeat of a call
    # made or that just failed.
    called: bool
    is_error: bool  # the call failed, or was refused
    duration_s: float
    result: str  # what the model read back
    # The arguments the host left out, which the tool does not declare, each with why.
    ignored: tuple[str, ...] = ()


type Step = Annotated[ModelStep | ToolStep, Field(discriminator="kind")]


class Tokens(Model):
    """The model's tokens over calls: those it read (`prompt_token_count`, `cached_token_count` of
    them from the provider's cache) and those it wrote (`completion_token_count`)."""

    prompt_token_count: int = 0
    cached_token_count: int = 0
    completion_token_count: int = 0

    def __add__(self, other: Tokens) -> Tokens:
        return Tokens(
            prompt_token_count=self.prompt_token_count + other.prompt_token_count,
            cached_token_count=self.cached_token_count + other.cached_token_count,
            completion_token_count=self.completion_token_count + other.completion_token_count,
        )


def tokens(steps: Sequence[Step]) -> Tokens | None:
    """The model's tokens over its calls among `steps`; None where it told none (a server that
    reports no usage, a scripted model)."""
    calls = [
        step for step in steps if isinstance(step, ModelStep) and step.prompt_tokens is not None
    ]
    if not calls:
        return None
    return Tokens(
        prompt_token_count=sum(call.prompt_tokens or 0 for call in calls),
        cached_token_count=sum(call.cached_tokens or 0 for call in calls),
        completion_token_count=sum(call.completion_tokens or 0 for call in calls),
    )


class Transcript(Model):
    """A whole conversation: the messages as the model saw them, and every step with its cost."""

    started_at: datetime
    model: str
    messages: list[dict[str, Any]]
    steps: list[Step]
    # The conversation's id, as each call carried it, and the prompts' version.
    conversation: str | None = None
    prompt_version: str | None = None


def save_transcript(transcript: Transcript, folder: Path) -> Path:
    """Write `transcript` in `folder`, named after when it started, and return its path."""
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{transcript.started_at:%Y%m%d-%H%M%S}-{secrets.token_hex(2)}.json"
    path.write_text(transcript.model_dump_json(indent=2), encoding="utf-8")
    return path

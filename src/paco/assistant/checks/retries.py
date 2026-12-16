"""A window's retries, bounded as the original's were (PACo e972a64, qc/budgets.py and
qc/loops.py): at most so many for a check and in all; none changing a setting the user gave
(held back whole), nor one whose settings the attempt before ran with already. A judgement asks
a retry a check; those tried go together, one attempt."""

from collections.abc import Collection, Mapping, Sequence
from typing import Literal

from sigpipe.objects.model import Model

from paco.assistant.record import Mark, Retry

# Whether a retry is tried: yes; no, its check's or its window's retries spent; no, it runs as
# the attempt before (nothing left to try); no, it changes a setting the user gave.
type Allowed = Literal["try", "spent", "same", "given"]
# Two values of a setting within this fraction of each other are one.
SAME_SETTING_TOLERANCE = 1e-6


class Judgement(Model):
    """A window as its checks judged it: what they found (`marks`), and the retries they ask, a
    check's each (`retries`)."""

    marks: tuple[Mark, ...]
    retries: tuple[Retry, ...] = ()


def allowed(
    retry: Retry,
    done: Sequence[Retry],
    given: Collection[str],
    per_check: int,
    per_window: int,
    before: Mapping[str, float | None] | None = None,
) -> Allowed:
    """Whether `retry` is tried after the window's retries `done`: not when it changes a setting
    the user gave (`given`); nor when each setting it changes holds its value already (`before`,
    the settings the attempt before ran with; by default as `done` set them); nor once
    `per_check` retries of one of its checks, or `per_window` in all, are done."""
    if set(retry.settings) & set(given):
        return "given"
    ran_with = merged(done) if before is None else before
    if all(same_setting(ran_with.get(name), value) for name, value in retry.settings.items()):
        return "same"
    if len(done) >= per_window or any(
        sum(check in one.checks for one in done) >= per_check for check in retry.checks
    ):
        return "spent"
    return "try"


def merged(retries: Sequence[Retry]) -> dict[str, float]:
    """The settings `retries` change, a later one's over an earlier's."""
    settings: dict[str, float] = {}
    for retry in retries:
        settings |= retry.settings
    return settings


def same_setting(value: float | None, other: float) -> bool:
    """Whether a setting's `value` (None: unset) is `other`, within SAME_SETTING_TOLERANCE."""
    return value is not None and abs(value - other) <= SAME_SETTING_TOLERANCE * max(
        abs(value), abs(other)
    )

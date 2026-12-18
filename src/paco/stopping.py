"""Stopping the agent's work on request: a person's Stop in PAC's chat, which stops the answer
running and everything it started. The host sets a Signal for its conversation in a context
variable, and gives it a new event for each answer; a tool call pins the event of the answer it
runs in (a later answer's cannot restart it).

The work reads the event where it waits on its tasks (sigpipe.running.stopping): at once,
what finished kept, nothing half-written. Without a host that sets a Signal (the MCP server alone)
nothing can stop."""

from __future__ import annotations

import contextvars
import threading
from dataclasses import dataclass, field


@dataclass
class Signal:
    """A conversation's stop: the event of the answer running. A live object, not data: a
    dataclass, not one of sigpipe's Models (PACo's one kind of data class), its event renewed for
    each answer."""

    event: threading.Event = field(default_factory=threading.Event)

    def renew(self) -> None:
        """A new answer: its own event, unset."""
        self.event = threading.Event()

    def stop(self) -> None:
        self.event.set()


SIGNAL: contextvars.ContextVar[Signal | None] = contextvars.ContextVar("paco_signal", default=None)


def current() -> threading.Event | None:
    """The event of the answer this work runs for; None when nothing can stop it."""
    signal = SIGNAL.get()
    return signal.event if signal is not None else None


def pin() -> None:
    """In a tool call's thread: the event of the answer as it is now, kept for the whole call,
    whatever answer comes next (the call runs in its own copy of the context)."""
    signal = SIGNAL.get()
    if signal is not None:
        SIGNAL.set(Signal(signal.event))

"""Stopping the agent's work on request (paco.stopping): a call keeps the stop of the answer it
runs in. An answer stopped midway is the loop's (tests/test_agent.py)."""

import contextvars
import threading

from paco import stopping


def test_a_call_keeps_the_stop_of_its_answer() -> None:
    signal = stopping.Signal()
    token = stopping.SIGNAL.set(signal)
    try:
        first = signal.event

        def call() -> threading.Event | None:
            stopping.pin()
            signal.renew()  # the next answer, while this call still runs
            return stopping.current()

        # A call pins its answer's stop: the next answer's cannot restart it.
        assert contextvars.copy_context().run(call) is first
    finally:
        stopping.SIGNAL.reset(token)
    assert stopping.current() is None  # outside any answer, nothing stops

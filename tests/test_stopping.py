"""Stopping the agent's work on request (paco.stopping): a call keeps the stop of the answer it
runs in, and work it starts in another thread takes it along. An answer stopped midway is the
loop's (tests/test_agent.py)."""

import contextvars
import threading

from paco import stopping


def test_a_call_keeps_the_stop_of_its_answer_and_its_thread_takes_it_along() -> None:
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
        signal.stop()
        work = stopping.bound(stopping.current)
        seen: list[threading.Event | None] = []
        thread = threading.Thread(target=lambda: seen.append(work()))
        thread.start()
        thread.join()
        assert seen == [signal.event] and signal.event.is_set()
    finally:
        stopping.SIGNAL.reset(token)
    assert stopping.current() is None  # outside any answer, nothing stops
    stopping.check()

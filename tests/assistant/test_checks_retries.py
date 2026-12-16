"""A window's retries bounded (paco.assistant.checks.retries): one is tried unless it changes a
setting the user gave, runs as the attempt before, or its check's or its window's are spent."""

from paco.assistant.checks.retries import allowed
from paco.assistant.record import Retry

# A mode jump's retry done: the band cut at 30 Hz.
JUMP = Retry(checks=("mode_jump",), settings={"max_frequency_hz": 30.0})


def test_a_retry_changing_a_setting_is_tried() -> None:
    corridor = Retry(checks=("mode_jump",), settings={"corridor": 0.05})

    assert allowed(corridor, (JUMP,), (), 2, 2) == "try"


def test_a_retry_running_as_the_attempt_before_is_not_tried() -> None:
    again = Retry(checks=("mode_jump",), settings={"max_frequency_hz": 30.0 * (1 + 1e-9)})

    assert allowed(again, (JUMP,), (), 2, 2) == "same"
    # Against the settings the attempt before ran with, where they are given: at the floor.
    floor = Retry(checks=("no_curve",), settings={"min_relative_coherence": 0.1})
    assert allowed(floor, (), (), 2, 2, before={"min_relative_coherence": 0.1}) == "same"
    assert allowed(floor, (), (), 2, 2, before={"min_relative_coherence": 0.3}) == "try"


def test_a_window_or_a_check_spends_its_retries() -> None:
    data = Retry(checks=("off_the_data",), settings={"min_frequency_hz": 8.0})
    corridor = Retry(checks=("mode_jump",), settings={"corridor": 0.05})

    assert allowed(data, (JUMP, JUMP), (), 2, 2) == "spent"
    # A check's own, the window's left.
    assert allowed(corridor, (JUMP,), (), 1, 3) == "spent"
    assert allowed(data, (JUMP,), (), 1, 3) == "try"


def test_a_retry_changing_a_given_setting_is_held_back() -> None:
    cut = Retry(checks=("mode_jump",), settings={"max_frequency_hz": 25.0})

    assert allowed(cut, (), {"max_frequency_hz"}, 2, 2) == "given"

"""An assistant's run's record: each inverted window's choices and their reasons, and its
failures, in assistant.json."""

from pathlib import Path

from paco.assistant.record import (
    ASSISTANT_FILE,
    AssistantRun,
    Choice,
    Failure,
    read_assistant_record,
    write_assistant_record,
)

RUN = AssistantRun(
    windows={
        "xmid_12.50": (
            Choice(setting="prior.max_depth_m", value="12.5", why="its longest wavelength / 2"),
        )
    },
    failures=(Failure(where="xmid_30.00", error="RunError: no shot"),),
)


def test_a_record_is_read_as_written(tmp_path: Path) -> None:
    write_assistant_record(RUN, tmp_path)
    assert (tmp_path / ASSISTANT_FILE).is_file()
    assert read_assistant_record(tmp_path) == RUN


def test_a_run_without_its_record_has_none(tmp_path: Path) -> None:
    assert read_assistant_record(tmp_path) is None

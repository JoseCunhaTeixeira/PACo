"""An assistant's run's record: each inverted window's choices and their reasons, and its
failures, in assistant.json."""

import json
from pathlib import Path

from paco.assistant.record import (
    ASSISTANT_FILE,
    AssistantRun,
    Choice,
    Failure,
    read_assistant_record,
    update_assistant_record,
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


def test_an_older_record_reads_with_its_new_parts_empty(tmp_path: Path) -> None:
    # As the assistant wrote it before its checks: the inversion's choices, the windows left out,
    # the failures.
    older = {
        "windows": {"xmid_12.50": [{"setting": "prior.max_depth_m", "value": "12.5", "why": "x"}]},
        "left_out": ["xmid_30.00"],
        "failures": [],
    }
    (tmp_path / ASSISTANT_FILE).write_text(json.dumps(older), encoding="utf-8")

    record = read_assistant_record(tmp_path)

    assert record is not None and record.left_out == ("xmid_30.00",)
    assert record.windows["xmid_12.50"][0].origin == "rules"
    assert record.curves == {} and record.models == {} and record.history == ()
    assert record.settings == () and record.session is None


def test_an_update_keeps_what_the_record_holds(tmp_path: Path) -> None:
    write_assistant_record(RUN, tmp_path)

    updated = update_assistant_record(tmp_path, left_out=("xmid_30.00",))

    assert updated == read_assistant_record(tmp_path)
    assert updated.windows == RUN.windows and updated.failures == RUN.failures
    assert updated.left_out == ("xmid_30.00",)
    # A run without one gets a new record.
    (tmp_path / "other").mkdir()
    new = update_assistant_record(tmp_path / "other", session="profile/assistant/1")
    assert new == AssistantRun(session="profile/assistant/1")

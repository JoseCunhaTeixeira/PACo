"""A workflow run's record: the settings the user gave, its choices and their reasons, the window
lengths it tried, and its failures, in workflow.json."""

from pathlib import Path

from sigpipe.applications.line.processing import ProcessingMode

from paco.workflow.record import (
    WORKFLOW_FILE,
    Choice,
    Failure,
    TriedLength,
    WorkflowRun,
    read_workflow_record,
    write_workflow_record,
)

RUN = WorkflowRun(
    profile="line",
    mode=ProcessingMode.ACTIVE,
    run_id="run_1",
    given={"DispersionPhaseShift.min_frequency_hz": "4"},
    line=(
        Choice(
            setting="windowing.receiver_count",
            value="13",
            why="clean at 40 of 44 windows compared, the most",
        ),
    ),
    tried_lengths=(
        TriedLength(
            window_receiver_count=13, windows=("xmid_12.50", "xmid_14.50"), passed=(True, False)
        ),
    ),
    windows={
        "xmid_12.50": (
            Choice(setting="windowing.min_distance_m", value="4.5", why="past the near field"),
        )
    },
    records={
        "1.dat": (Choice(setting="trigger.trigger_time_s", value="0.012", why="its first breaks"),)
    },
    failures=(Failure(where="xmid_30.00", error="RunError: no shot"),),
)


def test_a_record_is_read_as_written(tmp_path: Path) -> None:
    write_workflow_record(RUN, tmp_path)
    assert (tmp_path / WORKFLOW_FILE).is_file()
    assert read_workflow_record(tmp_path) == RUN


def test_a_run_without_its_record_has_none(tmp_path: Path) -> None:
    assert read_workflow_record(tmp_path) is None

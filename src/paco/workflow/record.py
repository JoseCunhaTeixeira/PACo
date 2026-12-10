"""A workflow run's record, <run folder>/WORKFLOW_FILE: each choice the workflow made, the line's,
a window's or a record's, with its reason, and what failed. sigpipe's run.json holds the run as
any run; this says why it is so."""

from pathlib import Path

from pydantic import Field
from sigpipe.applications.line.processing import ProcessingMode
from sigpipe.objects.model import Model, write_atomic

WORKFLOW_FILE = "workflow.json"


class Choice(Model):
    """A setting the workflow chose (`setting`, as PAC's pages name it: windowing.receiver_count),
    its `value` as written, and `why`."""

    setting: str
    value: str
    why: str


class Failure(Model):
    """What failed (`where`: the line, a record's file name or a window's folder) and its
    `error`."""

    where: str
    error: str


class WorkflowRun(Model):
    """The workflow's run `run_id` of `profile`, in `mode`: its choices for the whole `line`, for
    each window (by folder, xmid_<x>) and each record (by file name), and its `failures`."""

    profile: str
    mode: ProcessingMode
    run_id: str
    line: tuple[Choice, ...] = ()
    windows: dict[str, tuple[Choice, ...]] = Field(default_factory=dict)
    records: dict[str, tuple[Choice, ...]] = Field(default_factory=dict)
    failures: tuple[Failure, ...] = ()


def write_workflow_record(run: WorkflowRun, folder: Path) -> None:
    """Write `run` into the run's `folder`, in place of its record."""
    write_atomic(folder / WORKFLOW_FILE, run.model_dump_json(indent=2))


def read_workflow_record(folder: Path) -> WorkflowRun | None:
    """The record of the run in `folder`; None where the workflow did not make it."""
    path = folder / WORKFLOW_FILE
    return (
        WorkflowRun.model_validate_json(path.read_text(encoding="utf-8")) if path.exists() else None
    )

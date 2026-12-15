"""A workflow run's record, <run folder>/WORKFLOW_FILE: the settings the user gave, each choice
the workflow made with its reason, the line's (its settings, the same for every record and
window) or a window's (its inversion's), the window lengths it tried, the changes of the line's
settings the line loop tried, the gates' verdicts and flags on each unit, and what failed.
sigpipe's run.json holds the run as any run, and sigpipe's reports the measures; this says why it
is so."""

from collections.abc import Collection
from pathlib import Path

from pydantic import AliasChoices, Field
from sigpipe.applications.line.processing import ProcessingMode
from sigpipe.objects.model import Model, write_atomic

from paco.workflow.gates import GateResult, Stage

WORKFLOW_FILE = "workflow.json"
# Inside the run's folder: the images of each window length tried, <receiver count>/xmid_<x>/.
TRIALS_FOLDER = "trials"


class Choice(Model):
    """A setting the workflow chose (`setting`, as the chat's settings name it, <holder>.<field>:
    windowing.receiver_count, Mute.max_velocity_m_per_s; a holder alone where it chose none of its
    fields, as Mute: none; a mode where it picked it, as rayleigh_0), its `value` as written, and
    `why`."""

    setting: str
    value: str
    why: str


class Failure(Model):
    """What failed (`where`: the line, a record's file name or a window's folder) and its
    `error`."""

    where: str
    error: str


class TriedLength(Model):
    """A window length the workflow tried, of `window_receiver_count` receivers: its trial
    `windows`, spread along the whole line (their folders in the run's
    TRIALS_FOLDER/<window_receiver_count>/), and whether G3 `passed` each one's curve, in that
    order."""

    window_receiver_count: int
    windows: tuple[str, ...]
    # Read as `clean` in the records of runs made before the original workflow was restored.
    passed: tuple[bool, ...] = Field(validation_alias=AliasChoices("passed", "clean"))


class LineTrial(Model):
    """A change of the line's settings the line loop tried (`settings`, flat, at `stage`): the
    flag most of the windows asking it raised (<gate>:<flag>), how many windows asked it, whether
    it was kept, and `why`, in words, with the trial windows passing G3 before and after it."""

    stage: Stage
    settings: dict[str, float | None]
    flag: str
    asked_by: int
    kept: bool
    why: str


class WorkflowRun(Model):
    """The workflow's run `run_id` of `profile`, in `mode`: the settings the user gave, kept for
    the whole line (`given`: each by its name, <holder>.<field> as windowing.receiver_count, its
    value as text), its choices for the whole `line`, the window lengths it tried
    (`tried_lengths`, shortest first; the user's alone where they gave it), the changes of the
    line's settings the line loop tried (`line_trials`, in order), the gates' results on each unit
    (`judged`: a record by file name, a window by folder, xmid_<x>, the line as LINE; their
    measures in sigpipe's reports, left out here), its choices for each window (by folder: its
    inversion's), and its `failures`. `records`: each record's own choices, in the records of runs
    made before the original workflow was restored (every record now on the line's settings)."""

    profile: str
    mode: ProcessingMode
    run_id: str
    given: dict[str, str] = Field(default_factory=dict)
    line: tuple[Choice, ...] = ()
    tried_lengths: tuple[TriedLength, ...] = ()
    line_trials: tuple[LineTrial, ...] = ()
    judged: dict[str, tuple[GateResult, ...]] = Field(default_factory=dict)
    windows: dict[str, tuple[Choice, ...]] = Field(default_factory=dict)
    records: dict[str, tuple[Choice, ...]] = Field(default_factory=dict)
    failures: tuple[Failure, ...] = ()


def gives(given: Collection[str], holder: str) -> bool:
    """Whether the settings the user gave, `given` (their names, <holder>.<field>), set a field of
    `holder` (windowing, a step's kind as Mute, prior, sampling)."""
    return any(setting.partition(".")[0] == holder for setting in given)


def write_workflow_record(run: WorkflowRun, folder: Path) -> None:
    """Write `run` into the run's `folder`, in place of its record."""
    write_atomic(folder / WORKFLOW_FILE, run.model_dump_json(indent=2))


def read_workflow_record(folder: Path) -> WorkflowRun | None:
    """The record of the run in `folder`; None where the workflow did not make it."""
    path = folder / WORKFLOW_FILE
    return (
        WorkflowRun.model_validate_json(path.read_text(encoding="utf-8")) if path.exists() else None
    )

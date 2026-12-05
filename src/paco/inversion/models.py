"""What a run records of its inversion job (inversion.json), and what the agent reads back
(InversionStatus). The inversion itself is sigpipe's (sigpipe.dataio.inversion.window)."""

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict

# stopped: on request (paco.stopping), the windows that finished kept, the others as they were.
type JobState = Literal["queued", "running", "succeeded", "failed", "interrupted", "stopped"]


class WindowInversion(BaseModel):
    """One window's inversion: its median model, or why it failed."""

    model_config = ConfigDict(frozen=True)

    xmid: float
    folder: str  # xmid_<x>, inside the run folder
    status: Literal["succeeded", "failed"]
    verdict: str | None = None  # G5's latest on the window's model
    duration_s: float | None = None
    error: str | None = None  # "<type>: <message>"; the traceback is in <folder>/error.log
    vs_m_s: tuple[float, ...] | None = None  # median model, per layer, top down
    thicknesses_m: tuple[float, ...] | None = None  # median model, layers above the half-space
    # The smooth median, PAC's default view and the model monitored: its Vs at the job's depths,
    # the depth the data inform it down to (G5's depth informed: where the models' Vs spread U
    # stays under its limit, its bottom when it always does), and its fit to the curve (RMS of
    # the residuals over the uncertainties).
    vs_at_depths_m_s: tuple[float, ...] | None = None
    depth_informed_m: float | None = None
    misfit: float | None = None


class JobProgress(BaseModel):
    """What a job does now: a batch of windows, the first inversions or a gate's retries."""

    model_config = ConfigDict(frozen=True)

    done: int
    total: int
    doing: str  # "inverted", or the retries of a gate's flag: "G5:too_deep retries"

    @property
    def message(self) -> str:
        return f"{self.doing}: {self.done} of {self.total} windows"


class InversionRecord(BaseModel):
    """A run's inversion job and its results so far, written as inversion.json in the run folder."""

    model_config = ConfigDict(frozen=True)

    job_id: str
    run_id: str
    # The values the user gave (InversionParameters' fields); every window's bounds come from its
    # own curve, through the checks before S4.
    given: dict[str, Any] = {}
    state: JobState
    submitted_at: datetime
    started_at: datetime | None = None
    finished_at: datetime | None = None
    total: int  # windows to invert: the run's picked windows
    depths_m: tuple[float, ...] = ()  # where the smooth medians are reported
    windows: tuple[WindowInversion, ...] = ()  # finished so far, sorted by xmid
    error: str | None = None  # why the whole job failed, or was interrupted
    summary: str | None = None  # what the gates found, once the job has ended
    changed: tuple[str, ...] = ()  # the settings the gates and the checks changed, in words
    progress: JobProgress | None = None  # the batch under way, while the job runs
    # The settings the call gave that the tool could not take, each with why: set aside, the
    # call ran without them (paco.ignoring).
    ignored: tuple[str, ...] = ()
    # What was done before it and how the request was read: the curves judged first, the
    # positions asked and the windows they are.
    notes: tuple[str, ...] = ()


class InversionStatus(BaseModel):
    """Short description of an inversion job for the agent."""

    model_config = ConfigDict(frozen=True)

    job_id: str
    run_id: str
    state: JobState
    done: int
    total: int
    n_failed: int
    elapsed_s: float | None  # since the job started
    # The smooth median models so far (PAC's default view): per depth of depths_m, the range of
    # their Vs; the range of the depths the data inform them down to (G5's depth informed); the
    # range of their fits to the curves (RMS of the residuals over the uncertainties: about 1
    # fits within them).
    depths_m: tuple[float, ...]
    vs_m_s: tuple[tuple[float, float], ...]
    depth_informed_m: tuple[float, float] | None
    misfit: tuple[float, float] | None
    errors: tuple[str, ...]  # a few distinct failures: "xmid 12.50: <type>: <message>"
    error: str | None  # why the whole job failed, or was interrupted
    summary: str | None = None  # the gates' summary (G5, G6), once the job has ended
    changed: tuple[str, ...] = ()  # the settings the gates and the checks changed: report them
    used: tuple[str, ...] = ()  # the parameters the windows were inverted with, once ended
    notes: tuple[str, ...] = ()  # done before the job, and how the request was read
    # The settings the call gave that the tool could not take, each with why: set aside, the
    # call ran without them (paco.ignoring).
    ignored: tuple[str, ...] = ()
    # Once ended, for the answer: what the job did in one line, and the windows it left out.
    did: str = ""
    left: tuple[str, ...] = ()

"""The server's jobs: a run's work in a thread of its own (a profile's next question, its inversion,
a run's soils inverted), one at a time in the server whichever conversation asks, each with its own
stop, its run and its progress (its stage, as its work tells it). A tool waits for one up to WAIT_S
(wait), reporting its progress as it changes, the stop of the answer it runs in stopping it; a job
outliving the wait, PACo's chat follows it to its end (run_status), and stop_run stops it. A job's
thread dies with the server's process: its run then reads as any run whose process was killed (its
end never written)."""

import contextvars
import logging
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Literal

from sigpipe.objects.model import Model
from sigpipe.running.tasks import Stopped

from paco import stopping

logger = logging.getLogger(__name__)

# How long a tool waits for a job, s: under the host's 3_600 s a call (Limits.tool_duration_s), so
# that it reads where its job stands, not a timeout, and follows it (paco.agent.loop).
WAIT_S = 3_000.0
# How often a waiting tool reads its job's progress and its answer's stop, s.
POLL_S = 0.5


class Running(Model):
    """A job still going when its tool stopped waiting: its run and its progress (its stage, with
    its units done of those to do where it counts them), each None while it starts. run_status
    follows it, stop_run stops it."""

    run_id: str | None
    running: Literal[True] = True
    progress: str | None


# What a job does with its run: computes the profile (its next step), inverts its curves, or their
# soils.
type JobKind = Literal["profile", "inversion", "petro_inversion"]


class Job:
    """A run's work in the server's background, a live object (its thread's events), not data:
    `what` it is ("the inversion of profile p1"), the `conversation` that asked it, the
    `profile` whose records and runs it reads, its `kind` (what it does with its run: PAC's pages
    say it); its run once known (`run_id`, its folder: begin); its stop; `done` once it ended,
    with the work's `result` (what its tool answers) or its `error`; its `progress`, as its work
    tells it (None while it starts)."""

    def __init__(self, what: str, conversation: str, profile: str, kind: JobKind) -> None:
        self.what = what
        self.conversation = conversation
        self.profile = profile
        self.kind: JobKind = kind
        self.run_id: str | None = None
        self.run_folder: Path | None = None
        self.stop = threading.Event()
        self.done = threading.Event()
        self.result: object = None
        self.error: BaseException | None = None
        self.progress: str | None = None

    def begin(self, run_id: str, run_folder: Path) -> None:
        """Its run known: `run_id`, in `run_folder`."""
        self.run_id, self.run_folder = run_id, run_folder

    def tell(self, progress: str) -> None:
        """Where it stands, as its work tells it: its `progress`."""
        self.progress = progress

    def where(self) -> Running:
        """Where it stands, going."""
        return Running(run_id=self.run_id, progress=self.progress)

    def run(self, work: Callable[[], object]) -> None:
        """`work` run as this job (in its thread): its result or its error kept, the job done.
        Every error logged but a stop: a refusal (ValueError) too, which may come from deep in
        the work, not the request."""
        try:
            self.result = work()
        except BaseException as error:  # Stopped among them: the tool waiting says it
            if isinstance(error, ValueError):
                logger.warning("%s refused: %s", self.what.capitalize(), error, exc_info=True)
            elif not isinstance(error, Stopped):
                logger.exception("%s failed", self.what.capitalize())
            self.error = error
        finally:
            self.done.set()


class Busy(ValueError):
    """A job asked while another goes: PACo runs one at a time."""


class Jobs:
    """The server's jobs, one at a time: the last started, going or ended."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.last: Job | None = None

    def start(self, job: Job, work: Callable[[], object]) -> None:
        """`job` started, `work` in a thread of its own, in the context of the call starting it
        (its log lines the conversation's) without the answer's stop: the job outlives the
        answer, stopped by its own. Busy, naming the job going, while one goes."""
        with self._lock:
            going = self.last
            if going is not None and not going.done.is_set():
                follow = (
                    "It has no run to follow: wait for it to end, or stop it where it was asked."
                    if going.run_id is None
                    else "Follow it with run_status or stop it with stop_run."
                )
                raise Busy(
                    f"PACo runs one job at a time, and {going.what} is going{_standing(going)}. "
                    + follow
                )
            self.last = job
        context = contextvars.copy_context()
        context.run(stopping.SIGNAL.set, None)
        threading.Thread(
            target=job.run, args=(work,), name=f"paco-job-{job.what}", daemon=True, context=context
        ).start()

    def of_profile(self, profile: str) -> Job | None:
        """The job going on profile `profile` (its records, its runs), if any: for PAC, which
        changes none of them meanwhile."""
        job = self.last
        return job if job is not None and not job.done.is_set() and job.profile == profile else None

    def of_run(self, run_id: str) -> Job | None:
        """The job of run `run_id`: the last, going or ended, when it is the run's."""
        job = self.last
        return job if job is not None and job.run_id == run_id else None

    def stop(self, run_id: str) -> Job:
        """The job of run `run_id`, asked to stop: at once, what finished kept. ValueError when
        the run has no job going."""
        job = self.of_run(run_id)
        if job is None or job.done.is_set():
            raise ValueError(f"Run {run_id} has no job going: nothing to stop.")
        job.stop.set()
        return job


# The server's jobs.
JOBS = Jobs()


def _standing(job: Job) -> str:
    """Where `job` stands, as a refusal says it: its run and its progress, as far as known."""
    known = [f"run {job.run_id}"] if job.run_id is not None else []
    known += [job.progress] if job.progress is not None else []
    return f" ({', '.join(known)})" if known else ""


def wait(job: Job, report: Callable[[str], None], answer: threading.Event | None) -> None:
    """`job` waited for up to WAIT_S, `report` told its progress each time it changes; once
    `answer` (the stop of the answer waiting) is set, the job stopped and waited for to its
    end."""
    deadline_s = time.monotonic() + WAIT_S
    reported: str | None = None
    while not job.done.wait(POLL_S):
        if answer is not None and answer.is_set():
            job.stop.set()
        if time.monotonic() >= deadline_s:
            return
        progress = job.progress
        if progress is not None and progress != reported:
            report(progress)
            reported = progress

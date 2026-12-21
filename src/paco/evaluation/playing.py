"""A scenario played (play) and the scenarios evaluated (evaluate): PACo's agent and its server in
this process, as PAC's chat runs them, on PAC's folders made afresh for each play from the stored
test profiles, with the model given (the one PACo's settings name, or a test's scripted one)."""

import logging
import os
import shutil
import tempfile
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import patch

import anyio.to_thread
from mcp import Client
from sigpipe.applications.profile.folder import list_runs
from sigpipe.objects.inversion.inversion import Sampling

from paco import folders, jobs, prompts, server
from paco.agent.loop import Agent
from paco.assistant import settings as assistant_settings
from paco.evaluation.checks import Play
from paco.evaluation.report import Report, judged, scenario_report, write_report
from paco.evaluation.scenarios import BY_NAME, FIELD_PROFILE, SCENARIOS, SYNTHETIC_PROFILE, Scenario
from paco.llm.protocol import ChatModel
from paco.settings import get_settings

logger = logging.getLogger(__name__)

# The stored test profiles, in PACo's checkout (tests/profiles): the active profile and its clean
# twin.
STORED_PROFILES = Path(__file__).resolve().parents[3] / "tests" / "profiles"
# The plays' inversions: chains this short end in seconds (no scenario judges an inversion).
QUICK_SAMPLING = Sampling(iteration_count=1_500, chain_count=2)


def pac_folders(folder: Path) -> dict[str, str]:
    """PAC's folders made in `folder`, by the variables naming them to PACo's settings
    (PACO_<folder>_DIR): FIELD_PROFILE the stored active profile, a field profile, and
    SYNTHETIC_PROFILE its clean twin, a drawing's records; no run, no Silex model of a site."""
    shutil.copytree(STORED_PROFILES / "active", folder / "records" / FIELD_PROFILE)
    drawing = folder / "modeling" / SYNTHETIC_PROFILE
    shutil.copytree(STORED_PROFILES / "active_clean", drawing / folders.RECORDS_FOLDER)
    names = ("records", "modeling", "processing", "silex_models")
    return {f"PACO_{name.upper()}_DIR": str(folder / name) for name in names}


async def play(scenario: Scenario, model: ChatModel, folder: Path) -> Play:
    """`scenario` played with `model` on PAC's folders made in `folder` (pac_folders): its setup
    made, then each question answered in turn by PACo's agent on PACo's server in this process,
    its inversions quick (QUICK_SAMPLING), the first answer that fails ending it; the job it left
    going stopped and waited for."""
    answers: list[str] = []
    error: str | None = None
    with (
        patch.dict(os.environ, pac_folders(folder)),
        patch.object(assistant_settings, "SAMPLING", QUICK_SAMPLING),
    ):
        get_settings.cache_clear()
        try:
            settings = get_settings()
            made_before = None if scenario.setup is None else scenario.setup(settings)
            async with Client(server.server) as client:
                agent = await Agent.start(
                    client, model, on_event=logger.debug, asking_tools=server.ASKING_TOOLS
                )
                for question in scenario.questions:
                    try:
                        answers.append(await agent.answer(question))
                    except Exception as failed:
                        error = f"{type(failed).__name__}: {failed}"
                        break
            await _left_job_ended()
        finally:
            get_settings.cache_clear()
    processing = settings.processing_dir
    runs = [processing / run for run in (list_runs(processing) if processing.is_dir() else [])]
    made = sorted((run for run in runs if run != made_before), key=lambda run: run.name)
    return Play(
        answers=tuple(answers),
        transcript=agent.transcript(model.name or ""),
        runs=tuple(made),
        run_made_before=made_before,
        error=error,
    )


async def evaluate(names: Sequence[str], play_count: int, model: ChatModel, out: Path) -> Report:
    """The scenarios `names` names (every one where it names none), each played `play_count` times
    with `model`, a play's folders made in `out` and removed once it is judged, its verdict
    printed: the report, written in `out` (write_report)."""
    started_at = datetime.now(UTC)
    out.mkdir(parents=True, exist_ok=True)
    reports = []
    for scenario in [BY_NAME[name] for name in names] or SCENARIOS:
        plays = []
        for number in range(1, play_count + 1):
            with tempfile.TemporaryDirectory(prefix="play-", dir=out) as folder:
                plays.append(judged(scenario, await play(scenario, model, Path(folder))))
            failures = plays[-1].failures
            said = "passed" if not failures else f"failed: {'; '.join(failures)}"
            print(f"{scenario.name} {number} of {play_count}: {said}", flush=True)
        reports.append(scenario_report(scenario, plays))
    report = Report(
        started_at=started_at,
        model=model.name,
        prompt_version=prompts.version(),
        scenarios=tuple(reports),
    )
    write_report(report, out)
    return report


async def _left_job_ended() -> None:
    """The job a play left going (its answers ended while it ran) stopped, and waited for as a
    tool waits: the next play's runs alone in its folders."""
    job = jobs.JOBS.last
    if job is not None and not job.done.is_set():
        job.stop.set()
        await anyio.to_thread.run_sync(job.done.wait, jobs.WAIT_S)

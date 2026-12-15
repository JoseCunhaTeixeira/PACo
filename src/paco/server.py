"""PACo's MCP server, the chat's: the tools of PACo's assistant (paco.assistant), each an adapter
around a plain function (paco.folders, paco.jobs, paco.assistant.settings).

Its folders and workers come from its settings (PACO_* variables or .env), never from the model.
PAC's chat connects to it in its own process; `paco-server` serves it over Streamable HTTP at
http://<PACO_HOST>:<PACO_PORT>/mcp, by default http://127.0.0.1:8002/mcp, this machine only.
"""

import functools
import itertools
from collections.abc import Callable
from typing import Annotated, Any, cast

import anyio.from_thread
import matplotlib
from mcp.server import MCPServer
from mcp.server.mcpserver import Context
from mcp.server.mcpserver.exceptions import ToolError
from mcp.server.transport_security import TransportSecuritySettings
from mcp.types import ToolAnnotations
from pydantic import Field
from sigpipe.applications.line.folder import find_run
from sigpipe.applications.line.processing import ProcessingMode
from sigpipe.running.tasks import Stopped

from paco import folders, logs, prompts, stopping
from paco.assistant.settings import settings_schema
from paco.folders import RunSummary, SoilsSummary
from paco.guide import section
from paco.jobs import JOBS, Job, Running, wait
from paco.settings import Settings, get_settings

# The jobs draw the line's figures in this process, from their threads: never a GUI backend.
matplotlib.use("Agg")

server = MCPServer("paco", instructions=prompts.prompt("instructions"))

# What each tool does to PAC's folders: reads only; adds a run, changing none; or may replace what
# a run holds (its soil columns; a run stopped before it kept a window removed).
READS = ToolAnnotations(read_only_hint=True, open_world_hint=False)
ADDS = ToolAnnotations(read_only_hint=False, destructive_hint=False, open_world_hint=False)
REPLACES = ToolAnnotations(read_only_hint=False, destructive_hint=True, open_world_hint=False)

ProfileName = Annotated[str, Field(description="A profile's name, as profiles lists it.")]
RunId = Annotated[str, Field(description="A run's id, as runs gives it.")]

# What a tool waiting for a job answers: its outcome once it ended, else where it stands.
type Outcome = RunSummary | SoilsSummary | Running


def _tool_errors[**P, R](tool: Callable[P, R]) -> Callable[P, R]:
    """`tool` with the stop of the answer it runs in pinned for the call (paco.stopping), and its
    ValueErrors (a setting refused, the line's check, a name no profile, run or model has, a job
    going) sent to the model as their sentences."""

    @functools.wraps(tool)
    def wrapped(*args: P.args, **kwargs: P.kwargs) -> R:
        stopping.pin()
        try:
            return tool(*args, **kwargs)
        except ValueError as error:
            raise ToolError(str(error)) from None

    return wrapped


@server.tool(annotations=READS)
@_tool_errors
def profiles() -> list[folders.ListedProfile]:
    """The profiles, field then synthetic: each one's kind, the modes it runs in, its receivers
    and records."""
    return folders.profiles(get_settings())


@server.tool(annotations=READS)
@_tool_errors
def settings(
    mode: Annotated[ProcessingMode, Field(description="A processing mode.")],
) -> dict[str, dict[str, Any]]:
    """The settings a user may give in a mode, by name: each one's JSON Schema, its preset value
    and where it is set unless given (line or window). Only when the user gives settings."""
    return settings_schema(mode)


@server.tool(annotations=READS)
@_tool_errors
def run_status(run_id: RunId, ctx: Context) -> Outcome:
    """Where a run stands: its job waited for, else its summary."""
    job = JOBS.of_run(run_id)
    if job is None:
        return folders.run_summary(find_run(run_id, get_settings().processing_dir))
    return _waited(job, ctx)


@server.tool(annotations=REPLACES)
@_tool_errors
def stop_run(run_id: RunId, ctx: Context) -> Outcome:
    """Stop a run's job at once, what finished kept: its summary."""
    return _waited(JOBS.stop(run_id), ctx)


@server.tool(annotations=READS)
@_tool_errors
def runs(profile: ProfileName) -> list[folders.ListedRun]:
    """A profile's runs, the newest first: who made each, when it started, how it stands and its
    windows."""
    return folders.runs(get_settings(), profile)


@server.tool(annotations=REPLACES)
@_tool_errors
def invert_petro(
    run_id: RunId,
    ctx: Context,
    silex_model: Annotated[
        str | None,
        Field(
            description="Only a Silex model the user named; left out, the one covering the most "
            "windows."
        ),
    ] = None,
) -> Outcome:
    """A run's soils: each window's mode 0 inverted into a soil column by a Silex model, replacing
    those the run had. Waits for its job: its summary once it ends, else where it stands (follow
    it with run_status)."""
    configured = get_settings()
    run_folder = find_run(run_id, configured.processing_dir)
    model = folders.choose_silex_model(run_folder, folders.silex_models(configured), silex_model)
    job = Job(f"the soils' inversion of run {run_id}")
    job.begin(run_id, run_folder)
    JOBS.start(
        job,
        lambda: folders.invert_soils(run_folder, model, configured.workers, job.stop, job.tell),
    )
    return _waited(job, ctx)


@server.tool(annotations=READS)
@_tool_errors
def guide(
    page: Annotated[
        str,
        Field(
            description="A page as PAC's menu names it (one two apps share with its app's: "
            "Processing's Visualization), AI agent, or Your data."
        ),
    ],
) -> str:
    """A page of PAC's user guide: what it is for, its steps and controls, where its results go."""
    return section(get_settings().guide_file, page)


def _waited(job: Job, ctx: Context) -> Outcome:
    """`job` waited for (paco.jobs.wait), its windows reported to the caller as they finish, the
    stop of the answer this call runs in stopping it: its outcome once it ended (its work's), else
    where it stands. Its error raised: a ValueError (a setting, the line's check, a Silex model
    refused) said to the model; a run stopped before any window finished said kept nothing."""

    told = itertools.count(1)  # MCP's progress grows with each notification

    def report(progress: str) -> None:
        # The SDK runs the tool in a worker thread: progress goes out through the event loop.
        anyio.from_thread.run(ctx.report_progress, next(told), None, progress)

    wait(job, report, stopping.current())
    if not job.done.is_set():
        return job.where()
    if isinstance(job.error, Stopped):
        raise ToolError(f"{job.what.capitalize()} stopped before any window finished: none kept.")
    if job.error is not None:
        raise job.error
    return cast(RunSummary | SoilsSummary, job.result)


def transport_security(settings: Settings) -> TransportSecuritySettings | None:
    """Host checks for the settings' allowed hosts; None leaves the SDK's own rule (checks on
    127.0.0.1 only)."""
    if not settings.allowed_hosts:
        return None
    return TransportSecuritySettings(
        enable_dns_rebinding_protection=True,
        allowed_hosts=list(settings.allowed_hosts),
        allowed_origins=[f"http://{host}" for host in settings.allowed_hosts],
    )


def main() -> None:
    """paco-server: serve over Streamable HTTP where the settings say (PACO_HOST, PACO_PORT)."""
    # A wrong setting stops the server here, before any client connects.
    settings = get_settings()
    logs.setup()
    server.run(
        transport="streamable-http",
        host=settings.host,
        port=settings.port,
        transport_security=transport_security(settings),
    )


if __name__ == "__main__":
    main()

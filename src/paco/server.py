"""PACo's MCP server, the chat's: the tools of PACo's assistant (paco.assistant), each an adapter
around a plain function (paco.folders, paco.jobs, paco.assistant). Its asking tools (ASKING_TOOLS)
take a profile through its steps on the session of the conversation calling them (PROFILES), each
answering with a question to the user (Asked), which ends the chat's turn.

Its folders and workers come from its settings (PACO_* variables or .env), never from the model.
PAC's chat connects to it in its own process; `paco-server` serves it over Streamable HTTP at
http://<PACO_HOST>:<PACO_PORT>/mcp, by default http://127.0.0.1:8002/mcp, this machine only.
"""

import functools
import itertools
import logging
from collections.abc import Callable, Sequence
from typing import Annotated, Any, cast

import anyio.from_thread
import matplotlib
from mcp.server import MCPServer
from mcp.server.mcpserver import Context
from mcp.server.mcpserver.exceptions import ToolError
from mcp.server.transport_security import TransportSecuritySettings
from mcp.types import ToolAnnotations
from pydantic import Field, ValidationError
from sigpipe.applications.profile.folder import XMID_MARGIN_M, find_run
from sigpipe.applications.profile.manifest import RunManifest
from sigpipe.applications.profile.processing import MODES, ProcessingMode
from sigpipe.io.profile_folder import read_profile
from sigpipe.objects.acquisition.profile import Profile
from sigpipe.running.tasks import Stopped

from paco import folders, logs, prompts, stopping
from paco.assistant import asking, finishing, session
from paco.assistant.questions import Answering, Asked, Question, waiting_file
from paco.assistant.session import AssistantSession, PickFix, asked_place_count
from paco.assistant.settings import settings_schema
from paco.assistant.steps import StepName
from paco.folders import RunSummary, SoilsSummary
from paco.guide import section
from paco.jobs import JOBS, Busy, Job, Running, wait
from paco.settings import Settings, get_settings

# The jobs draw the profile's figures in this process, from their threads: never a GUI backend.
matplotlib.use("Agg")

server = MCPServer("paco", instructions=prompts.prompt("instructions"))
logger = logging.getLogger(__name__)

# What each tool does to PAC's folders: reads only; adds a run, changing none; or may replace what
# a run holds (its soil columns; a run stopped before it kept a window removed).
READS = ToolAnnotations(read_only_hint=True, open_world_hint=False)
ADDS = ToolAnnotations(read_only_hint=False, destructive_hint=False, open_world_hint=False)
REPLACES = ToolAnnotations(read_only_hint=False, destructive_hint=True, open_world_hint=False)

ProfileName = Annotated[str, Field(description="A profile's name, as profiles lists it.")]
RunId = Annotated[str, Field(description="A run's id, as runs gives it.")]

# What a tool waiting for a job answers: its outcome once it ended (a question asked, among them),
# else where it stands.
type Outcome = RunSummary | SoilsSummary | Asked | Running
# The tools that ask the user, each answering a question (Asked) that ends the chat's turn.
ASKING_TOOLS = frozenset({"start", "keep", "ask_again", "give", "fix_picks", "invert"})
# Each conversation's profile, by the id the chat's calls carry (their meta's "conversation"; a
# client without one, ""): its name and its session's id.
PROFILES: dict[str, tuple[str, str]] = {}
# Why a turn answering a question its profile no longer waits on changes nothing (another chat on
# the profile, or a page that showed an earlier question): said with that question, shown again.
STALE_ANSWER = "That choice was made on an earlier question: choose again on the question shown."


def _tool_errors[**P, R](tool: Callable[P, R]) -> Callable[P, R]:
    """`tool` with the stop of the answer it runs in pinned for the call (paco.stopping), its
    ValueErrors (a setting refused, the profile's check, a name no profile, run or model has, a job
    going) and ModuleNotFoundErrors (an extra not installed: how to install it) sent to the model
    as their sentences, any other error (a fault) logged and said as one."""

    @functools.wraps(tool)
    def wrapped(*args: P.args, **kwargs: P.kwargs) -> R:
        stopping.pin()
        try:
            return tool(*args, **kwargs)
        except ToolError:
            raise
        except ValidationError as error:
            raise ToolError(validation_said(error)) from None
        except (ValueError, ModuleNotFoundError) as error:
            raise ToolError(str(error)) from None
        except Exception as error:
            logger.exception("The tool %s failed", tool.__name__)
            raise ToolError(
                f"PACo failed ({error.__class__.__name__}: {error}); its log says more."
            ) from None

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
    and where it is set unless given (profile or window). Only when the user gives settings."""
    return settings_schema(mode)


@server.tool(annotations=READS)
@_tool_errors
def run_status(run_id: RunId, ctx: Context) -> Outcome:
    """Where a run stands: its job going waited for; the question its profile's last job asked;
    else its summary."""
    run_folder = find_run(run_id, get_settings().processing_dir)
    job = JOBS.of_run(run_id)
    if job is not None and not job.done.is_set():
        # Reading stops nothing: a Stop stops the job only in the conversation that asked it.
        return _waited(job, ctx, stops=job.conversation == _conversation(ctx))
    if job is not None and isinstance(job.result, Asked):
        return job.result
    # The run as it stands, whatever its job's end said (a page may have changed it since).
    return folders.run_summary(run_folder)


@server.tool(annotations=REPLACES)
@_tool_errors
def stop_run(run_id: RunId, ctx: Context) -> Outcome:
    """Stop a run's job at once, what finished kept: its summary."""
    find_run(run_id, get_settings().processing_dir)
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
    job = Job(
        f"the soils' inversion of run {run_id}",
        _conversation(ctx),
        run_folder.parent.name,
        "petro_inversion",
    )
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


# The settings the user gave, as start and give take them. Placeholders, not values: a model
# copies the values of examples.
GivenSettings = Annotated[
    dict[str, Any] | None,
    Field(
        description="Only the settings the user gave, by name, e.g. "
        '{"DispersionPhaseShift.max_frequency_hz": <Hz>}; a window in metres as '
        '"windowing.length_m": <m>; see settings.'
    ),
]
RESUMED = "Your unfinished session of this profile resumes (ask for a fresh start to begin anew)."


@server.tool(annotations=ADDS)
@_tool_errors
def start(
    profile: ProfileName,
    ctx: Context,
    mode: Annotated[
        ProcessingMode | None,
        Field(description="One of the profile's modes; left out, its only one."),
    ] = None,
    afresh: Annotated[
        bool,
        Field(
            description="True only if the user wants the profile anew: its unfinished session ended."
        ),
    ] = False,
    settings: GivenSettings = None,
) -> Outcome:
    """Start a profile, or resume its unfinished session, with the settings the user gave with it
    (their steps theirs, not asked): the user asked to keep a row of its next step's set of
    dispersion images. Waits for it: the question once asked, else where it stands."""
    configured = get_settings()
    seismic_profile = read_profile(folders.profile_folder(configured, profile), profile)
    modes = MODES[seismic_profile.kind]
    if mode is None:
        match modes:
            case (only,):
                mode = only
            case _:
                raise ValueError(
                    f"Profile '{profile}' runs in several modes ({', '.join(modes)}): say which."
                )
    elif mode not in modes:
        raise ValueError(f"Profile '{profile}' runs in {', '.join(modes)}, not in {mode}.")
    conversation = _conversation(ctx)
    taken = PROFILES.get(conversation)
    resumed = None if afresh else session.unfinished(profile, mode, configured.processing_dir)
    # The settings checked before anything is made: one refused leaves the conversation on the
    # profile it had, and the profile's sessions as they were.
    asking.give_profile(
        resumed if resumed is not None else AssistantSession(id="", profile=profile, mode=mode),
        settings or {},
        (),
        seismic_profile.receiver_spacing_m,
    )
    started = (
        resumed if resumed is not None else session.new(profile, mode, configured.processing_dir)
    )
    PROFILES[conversation] = (profile, started.id)

    def undo() -> None:
        # Its first question refused, stopped or failed, or a job going: the conversation back
        # on the profile it had, and a session made for this start gone, so that a plain start
        # resumes the one it would have.
        if taken is None:
            PROFILES.pop(conversation, None)
        else:
            PROFILES[conversation] = taken
        if resumed is None:
            session.discard(started, configured.processing_dir)

    def end_replaced(asked: AssistantSession) -> None:
        # Afresh, the sessions it replaces end once it asked.
        if afresh:
            session.end_replaced(asked, configured.processing_dir)

    # A session that asked before resumes: said first.
    return _asking(
        ctx,
        lambda current, seismic_profile: asking.give_profile(
            current, settings or {}, (), seismic_profile.receiver_spacing_m
        ),
        cleaning=True,
        said_first=RESUMED if started.question_count else "",
        taking_up=True,
        on_asked=end_replaced,
        undo=undo,
    )


@server.tool(annotations=ADDS)
@_tool_errors
def keep(
    row: Annotated[int, Field(description="The row the user keeps, from 1, of the last set.")],
    ctx: Context,
) -> Outcome:
    """Keep a row of the set asked last, for the whole profile: the next step asked; after the last,
    the profile computed and its picks asked. Waits for it: the question once asked, else where it
    stands."""
    answering = _answering(ctx)
    if answering is not None and answering.row is not None and row != answering.row:
        raise ValueError(f"Row {row} is not the user's choice: row {answering.row}.")
    configured = get_settings()
    return _asking(ctx, lambda current, _: asking.keep_row(current, row, configured.processing_dir))


@server.tool(annotations=ADDS)
@_tool_errors
def ask_again(
    ctx: Context,
    step: Annotated[
        StepName | None,
        Field(description="Only a step the user goes back to; left out, the step asked."),
    ] = None,
    values: Annotated[
        list[float | str] | None,
        Field(
            description="Only the step's values the user asked for, as its rows: receivers, "
            "metres, seconds, thresholds, or rows' names."
        ),
    ] = None,
    place_count: Annotated[
        int | None, Field(description="Only the places the user asked for along the profile.")
    ] = None,
) -> Outcome:
    """Ask a step again: an earlier one (the later steps' rows dropped), at other values, or at
    more or fewer places. Waits for it: the question once asked, else where it stands."""
    return _asking(
        ctx, lambda current, _: asking.ask_step(current, step, place_count), values=values
    )


@server.tool(annotations=ADDS)
@_tool_errors
def give(
    ctx: Context,
    settings: GivenSettings = None,
    records_kept: Annotated[
        list[str] | None,
        Field(description="Only records the cleaning left out that the user keeps, by file."),
    ] = None,
) -> Outcome:
    """Give settings for the whole profile (their steps then theirs, not asked), or keep records the
    cleaning left out. Waits for it: the question once asked, else where it stands."""
    if not settings and not records_kept:
        raise ValueError("Nothing given: name settings, or records the cleaning left out to keep.")
    return _asking(
        ctx,
        lambda current, profile: asking.give_profile(
            current, settings or {}, records_kept or (), profile.receiver_spacing_m
        ),
    )


@server.tool(annotations=REPLACES)
@_tool_errors
def fix_picks(
    stretches: Annotated[
        list[PickFix],
        Field(
            description="Stretches of the profile by their windows' middles, from_m to to_m: each "
            "picked again below max_frequency_hz, or left out of the inversion (null)."
        ),
    ],
    ctx: Context,
) -> Outcome:
    """Fix the profile's picks: stretches picked again below a frequency, or left out of the
    inversion; the picks asked again. Waits for it: the question once asked, else where it
    stands."""
    configured = get_settings()
    return _asking(
        ctx,
        lambda current, _: finishing.fix_picks(
            current, stretches, configured.processing_dir, workers=configured.workers
        ),
    )


@server.tool(annotations=REPLACES)
@_tool_errors
def invert(
    ctx: Context,
    left_out_m: Annotated[
        list[float] | None,
        Field(
            description="Only the windows the user left out, every one, by their middles (m): in "
            "place of those left out before; [] for none."
        ),
    ] = None,
) -> Outcome:
    """Invert the profile's mode 0 into Vs, alone, on every window with a curve but those left out
    (left out of the call: those the picks leave out, the refused included), each model checked
    and the refused left out of the profile's Vs section: the profile's session then ends. Waits for
    it: the run's summary once it ends, else where it stands (follow it with run_status)."""
    configured = get_settings()
    taken = _session(ctx)
    answering = _answering(ctx)
    # The windows the user left out on the choosing page: theirs where the call leaves them out.
    if answering is not None and answering.left_out_m is not None:
        if left_out_m is None:
            left_out_m = list(answering.left_out_m)
        elif not _same_windows(left_out_m, answering.left_out_m):
            raise ValueError(
                f"Leaving out {_windows_said(left_out_m)} is not the user's choice: "
                f"{_windows_said(answering.left_out_m)}."
            )
    run_folder = finishing.profile_run_folder(taken, configured.processing_dir)
    job = Job(
        f"the inversion of profile {taken.profile}",
        _conversation(ctx),
        taken.profile,
        "inversion",
    )
    job.begin(run_folder.name, run_folder)

    def work() -> RunSummary | Asked:
        current = session.load(taken.profile, taken.id, configured.processing_dir)
        if (waiting := _stale(current, answering)) is not None:
            return waiting
        # Stopped, the windows inverted kept: the session goes on.
        ended = finishing.invert(
            current,
            configured.processing_dir,
            left_out_m,
            workers=configured.workers,
            stop=job.stop,
            on_progress=job.tell,
        )
        session.save(ended, configured.processing_dir)
        return folders.run_summary(run_folder)

    JOBS.start(job, work)
    return _waited(job, ctx)


def validation_said(error: ValidationError) -> str:
    """A pydantic refusal said plainly: what it validated, then each field and why, without
    pydantic's links."""
    found = "; ".join(
        f"{'.'.join(str(part) for part in one['loc']) or 'it'}: {one['msg']}"
        for one in error.errors(include_url=False)
    )
    return f"{error.title} refused: {found}."


def _conversation(ctx: Context) -> str:
    """The conversation a call comes from, as the chat's calls carry it."""
    meta = ctx.request_context.meta or {}
    return str(meta.get("conversation", ""))


def _answering(ctx: Context) -> Answering | None:
    """What the user's answer on PAC's choosing page names, which the calling turn carries (its
    meta's "answering"); None for a message typed in the chat, or a client that sends none."""
    meta = ctx.request_context.meta or {}
    found = meta.get("answering")
    return None if found is None else Answering.model_validate(found)


def _stale(current: AssistantSession, answering: Answering | None) -> Asked | None:
    """For an answer to a question other than the one `current` waits on, that question asked again,
    said with STALE_ANSWER (ValueError where it waits on none); None for an answer to it, or a
    turn answering none."""
    if answering is None or answering.question == waiting_file(current):
        return None
    if not current.question_count:
        raise ValueError(STALE_ANSWER)
    question = Question.load(get_settings().processing_dir / waiting_file(current))
    said = asking.question_said(question, asked_place_count(current))
    return Asked(question=waiting_file(current), said=f"{STALE_ANSWER} {said}")


def _same_windows(xmids_m: Sequence[float], others_m: Sequence[float]) -> bool:
    """Whether two lists of windows' middles name the same windows, each within XMID_MARGIN_M."""

    def among(xmid_m: float, found_m: Sequence[float]) -> bool:
        return any(abs(xmid_m - one) <= XMID_MARGIN_M for one in found_m)

    return all(among(one, others_m) for one in xmids_m) and all(
        among(one, xmids_m) for one in others_m
    )


def _windows_said(xmids_m: Sequence[float]) -> str:
    """ "8, 10 m", or "none"."""
    return f"{', '.join(f'{one:g}' for one in sorted(xmids_m))} m" if xmids_m else "none"


def _session(ctx: Context) -> AssistantSession:
    """The session of the profile the calling conversation took up, as last saved. ValueError for a
    conversation that started none, or one whose session ended."""
    taken = PROFILES.get(_conversation(ctx))
    if taken is None:
        raise ValueError("No profile is started in this conversation: start one (start).")
    profile, session_id = taken
    found = session.load(profile, session_id, get_settings().processing_dir)
    if found.ended:
        raise ValueError(
            f"Profile {profile}'s session ended (inverted, or started afresh in another chat): "
            "start it again."
        )
    return found


def _asking(
    ctx: Context,
    change: Callable[[AssistantSession, Profile], AssistantSession],
    *,
    values: list[float | str] | None = None,
    cleaning: bool = False,
    said_first: str = "",
    taking_up: bool = False,
    on_asked: Callable[[AssistantSession], None] | None = None,
    undo: Callable[[], None] | None = None,
) -> Outcome:
    """The calling conversation's profile `change`d as its session last saved (`change` given the
    session and its profile), saved, then its next question asked (asking.next_question, at the
    user's own `values` where given, the cleaning said first where `cleaning`), `said_first`
    said before all, in a job: waited for, the question once asked, else where it stands. The
    change is made in the job, so that a job going refuses it (Busy) before it changes anything,
    and a turn answering a question the session no longer waits on changes nothing, that question
    shown again (_stale), unless `taking_up` (start: a profile taken up, resumed or anew, answers no
    question); a question refused, stopped or failed leaves the session as it was. `on_asked` is
    told the session once it asked; `undo`, where the question is refused, stopped or failed,
    or a job going refuses it."""
    configured = get_settings()
    taken = _session(ctx)
    answering = None if taking_up else _answering(ctx)
    profile_folder = folders.profile_folder(configured, taken.profile)
    profile = read_profile(profile_folder, taken.profile)
    job = Job(
        f"the next step of profile {taken.profile}", _conversation(ctx), taken.profile, "profile"
    )

    def begun(run_id: str) -> None:
        job.begin(run_id, configured.processing_dir / taken.profile / run_id)

    def work() -> Asked:
        current = session.load(taken.profile, taken.id, configured.processing_dir)
        if (waiting := _stale(current, answering)) is not None:
            return waiting
        changed = change(current, profile)
        session.save(changed, configured.processing_dir)
        try:
            asked_session, asked = asking.next_question(
                changed,
                profile,
                profile_folder,
                configured.processing_dir,
                values=values,
                cleaning=cleaning,
                workers=configured.workers,
                stop=job.stop,
                on_started=begun,
                on_progress=job.tell,
            )
        except BaseException:  # Stopped among them
            session.save(current, configured.processing_dir)
            if undo is not None:
                undo()
            raise
        if on_asked is not None:
            on_asked(asked_session)
        # What the change did, said first: the settings it gave, as the history keeps them, and
        # the profile computed again where it dropped the profile's run.
        first = [
            *([said_first] if said_first else []),
            *(
                f"Given: {one.said}."
                for one in changed.history[len(current.history) :]
                if one.kind == "given"
            ),
        ]
        if current.run is not None and changed.run is None and asked_session.run is not None:
            first.append(f"The profile is computed again: run {asked_session.run}.")
        return asked.replace(said=" ".join([*first, asked.said]))

    try:
        JOBS.start(job, work)
    except Busy:
        if undo is not None:
            undo()
        raise
    return _waited(job, ctx)


def _waited(job: Job, ctx: Context, stops: bool = True) -> Outcome:
    """`job` waited for (paco.jobs.wait), its windows reported to the caller as they finish, the
    stop of the answer this call runs in stopping it where it `stops`: its outcome once it ended
    (its work's), else
    where it stands. Its error raised: a ValueError (a setting, the profile's check, a Silex model
    refused) said to the model; a profile's run or an inversion stopped said with the windows it
    keeps, else that nothing was kept."""

    told = itertools.count(1)  # MCP's progress grows with each notification

    def report(progress: str) -> None:
        # The SDK runs the tool in a worker thread: progress goes out through the event loop.
        anyio.from_thread.run(ctx.report_progress, next(told), None, progress)

    wait(job, report, stopping.current() if stops else None)
    if not job.done.is_set():
        return job.where()
    if isinstance(job.error, Stopped):
        raise ToolError(stop_said(job))
    if job.error is not None:
        raise job.error
    return cast(RunSummary | SoilsSummary | Asked, job.result)


def stop_said(job: Job) -> str:
    """How `job`, ended though its stop was asked, ended, as the model and PAC's chat read it:
    stopped, with the windows its run keeps (computed, or inverted), else none, a profile's step
    taken back, the profile as it was before it (_asking); finished before the stop landed (its
    question said); refused or failed."""
    what = job.what.capitalize()
    match job.error, job.result:
        case Stopped(kept=RunManifest() as kept), _:
            finished = sum(window.status == "succeeded" for window in kept.windows)
            said = f"{what} stopped: run {kept.run_id} keeps {_windows(finished)} that had finished"
        case Stopped(kept=finishing.StoppedInversion(windows=windows)), _ if windows:
            return (
                f"{what} stopped: run {job.run_id} keeps {_windows(len(windows))} inverted, each "
                "checked; invert again to invert them all."
            )
        case Stopped(), _:
            said = f"{what} stopped before any window finished: none kept"
        case ValueError() as refusal, _:
            return f"{what} was refused: {refusal}"
        case BaseException() as error, _:
            return f"{what} failed ({type(error).__name__}: {error}); PACo's log says more."
        case None, SoilsSummary(state="stopped") as soils:
            return (
                f"{what} stopped: run {soils.run_id} keeps "
                f"{_windows(soils.inverted_window_count)} inverted; invert again to invert them all."
            )
        case None, Asked() as asked:
            return f"{what} had already finished. {asked.said}"
        case _:
            return f"{what} had already finished."
    if job.kind == "profile":
        said += "; the profile is as it was before, computed anew when asked again"
    return f"{said}."


def _windows(count: int) -> str:
    """`count` windows, said with their article: "the 1 window", "the 3 windows"."""
    return f"the {count} window{'' if count == 1 else 's'}"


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

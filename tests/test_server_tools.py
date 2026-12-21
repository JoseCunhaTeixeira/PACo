"""PACo's tools (paco.server), called in memory as PAC's chat calls them, on PAC's folders made in
a test's own folder: the stored active profile a field profile and a drawing's records. A stand-in
for a job's work where the test is about the tool (its job, its wait, its stop)."""

import hashlib
import shutil
import threading
from collections.abc import Callable, Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import anyio
import numpy as np
import pytest
from mcp import Client
from mcp.types import CallToolResult
from sigpipe.algorithms.inversion.dispersion.petro.catalog import (
    BUNDLED_MODELS_VARIABLE,
    silex_missing,
)
from sigpipe.applications.profile.folder import (
    RUN_LOCK,
    being_computed,
    computing,
    window_folder,
)
from sigpipe.applications.profile.manifest import (
    MANIFEST_FILE,
    PetroOutcome,
    RunManifest,
    WindowOutcome,
)
from sigpipe.applications.profile.picking import CURVES_FILE
from sigpipe.applications.profile.processing import ProcessingMode
from sigpipe.applications.profile.runner import write_manifest
from sigpipe.io.profile_folder import read_profile
from sigpipe.objects.coordinate import Coordinate
from sigpipe.objects.dispersion.dispersion import DispersionCurve, DispersionCurves
from sigpipe.objects.grounds.petro_model import PetroModel, SoilType
from sigpipe.objects.inversion.silex import RangeGap, SilexCard
from sigpipe.running.locking import lock_file
from sigpipe.running.tasks import Stopped
from stored_profiles import ACTIVE

from paco import folders, jobs, server, stopping
from paco.agent.conversion import result_for_model
from paco.assistant import finishing, inversion
from paco.assistant.profile_run import PACKAGES
from paco.assistant.questions import Asked
from paco.assistant.record import AssistantRun, Failure, write_assistant_record
from paco.presets import preset
from paco.settings import Settings, get_settings

# The profile the tests run, a field one; the drawing whose records are the same profile.
PROFILE, DRAWING = "profile", "drawn"
# Where the stand-in for a job's work says it stands.
PROGRESS = "inverting the windows for soils: 1 of 3"
# The cores a run takes in the tests (PACO_WORKERS).
WORKERS = 2
# How often a stand-in run looks whether it is let go or stopped, s.
STAND_IN_POLL_S = 0.01
# How long a test waits for what a thread does, s: far over what it takes.
TIMEOUT_S = 60.0
# The windows of a stand-in run, by folder: how the mode 0 of each falls outside each Silex
# model's range (sigpipe's silex_model_coverage), by model.
FOLDERS = tuple(window_folder(xmid_m) for xmid_m in (10.0, 20.0, 30.0))
COVERAGE: dict[str, dict[str, tuple[RangeGap, ...]]] = {
    "wide": dict.fromkeys(FOLDERS, ()),
    "narrow": {FOLDERS[0]: (), FOLDERS[1]: ("starts_late",), FOLDERS[2]: ("too_fast",)},
    "elsewhere": dict.fromkeys(FOLDERS, ("too_slow",)),
}
# The curve each window of a stand-in run holds: mode 0, picked.
MODE_0 = DispersionCurve(
    frequencies_hz=np.array([10.0, 20.0]),
    velocities_m_per_s=np.array([300.0, 250.0]),
    wave_type="rayleigh",
    velocity_type="phase",
    mode=0,
    acquisition=None,
    position=None,
)
# The soil column a stand-in petrophysical inversion finds: dry sand, 5 m of it.
SAND = PetroModel(
    thicknesses_m=np.array([5.0]),
    soils=(SoilType.SAND,),
    coordination_numbers=np.array([8.0]),
    non_slipping_fractions=np.array([1.0]),
    water_table_depth_m=10.0,
    position=Coordinate(x_m=0.0, y_m=0.0, z_m=0.0),
)


@pytest.fixture
def pac(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """PAC's folders in `tmp_path`, as PACo's settings name them: the stored active profile a field
    profile (PROFILE) and the records of a drawing (DRAWING), beside a drawing that modeled no
    profile yet; no run. The tools' polls quick."""
    for folder in ("records", "modeling", "processing", "silex_models"):
        monkeypatch.setenv(f"PACO_{folder.upper()}_DIR", str(tmp_path / folder))
    monkeypatch.setenv("PACO_WORKERS", str(WORKERS))
    shutil.copytree(ACTIVE, tmp_path / "records" / PROFILE)
    shutil.copytree(ACTIVE, tmp_path / "modeling" / DRAWING / folders.RECORDS_FOLDER)
    (tmp_path / "modeling" / "unmodeled").mkdir()
    monkeypatch.setattr(jobs, "POLL_S", STAND_IN_POLL_S)
    return tmp_path


@pytest.fixture(autouse=True)
def no_job_left() -> Iterator[None]:
    """Each test's job ended before the next starts (the server runs one at a time), forgotten."""
    yield
    job = jobs.JOBS.last
    if job is not None:
        job.stop.set()
        assert job.done.wait(TIMEOUT_S)
    jobs.JOBS.last = None


class StandIn:
    """Stands in for a job's work, the soils' inversion's (folders.invert_soils): tells PROGRESS,
    then waits to be let `go`, or stopped; its summary then, completed or stopped as invert_soils
    says it, or, not `kept`, Stopped raised, as a job's work raises it that kept nothing (a
    profile's run stopped before any window finished). The workers it was given kept."""

    def __init__(self, kept: bool = True) -> None:
        self.go = threading.Event()
        self.kept = kept
        self.workers: int | None = None

    def __call__(
        self,
        run_folder: Path,
        model: folders.SilexChoice,
        workers: int,
        stop: threading.Event,
        on_progress: Callable[[str], None],
    ) -> folders.SoilsSummary:
        self.workers = workers
        on_progress(PROGRESS)
        while not self.go.is_set() and not stop.wait(STAND_IN_POLL_S):
            pass
        stopped = stop.is_set()
        if stopped and not self.kept:
            raise Stopped()
        return folders.SoilsSummary(
            run_id=run_folder.name,
            profile=PROFILE,
            silex_model=model.name,
            chosen=model.chosen,
            state="stopped" if stopped else "completed",
            mode_0_window_count=len(FOLDERS),
            covered_window_count=len(FOLDERS),
            inverted_window_count=1 if stopped else len(FOLDERS),
            failure_count=0,
            failures=(),
            shown_in=f"Processing's Visualization: profile {PROFILE}, run {run_folder.name}",
        )


def _call(
    tool: str,
    arguments: dict[str, Any] | None = None,
    reported: list[tuple[float, float | None, str | None]] | None = None,
    conversation: str | None = None,
) -> CallToolResult:
    """A call of `tool` on PACo's server, in memory, as PAC's chat makes it, in a conversation of
    its own (named `conversation` where given, as the chat's calls carry it); the progress it
    reports kept in `reported`."""

    async def report(progress: float, total: float | None, message: str | None) -> None:
        if reported is not None:
            reported.append((progress, total, message))

    async def call() -> CallToolResult:
        async with Client(server.server) as client:
            return await client.call_tool(
                tool,
                arguments or {},
                progress_callback=report,
                meta=None if conversation is None else {"conversation": conversation},
            )

    return anyio.run(call)


def _answer(result: CallToolResult) -> dict[str, Any]:
    """What a tool answered, out of the SDK's wrapping of a union ({"result": ...})."""
    assert not result.is_error, result_for_model(result)
    answer = result.structured_content
    assert answer is not None
    return answer["result"] if answer.keys() == {"result"} else answer


def _listed(result: CallToolResult) -> list[dict[str, Any]]:
    """What a tool answering a list answered, out of the SDK's wrapping ({"result": [...]})."""
    assert not result.is_error, result_for_model(result)
    assert result.structured_content is not None
    return result.structured_content["result"]


def _refusal(result: CallToolResult) -> str:
    """What a tool's error says the model, without the SDK's prefix (the agent's loop leaves it
    out: it repeats the call)."""
    assert result.is_error
    prefix, _, said = result_for_model(result).partition(": ")
    assert prefix.startswith("Error executing tool "), prefix
    return said


def _started(
    stand_in: StandIn, pac: Path, monkeypatch: pytest.MonkeyPatch, conversation: str | None = None
) -> dict[str, Any]:
    """The soils' inversion of run RUN_ID of PROFILE started on `stand_in` with the Silex model
    "wide" (in `conversation` where given), its tool waiting a moment only: where its job
    stands."""
    _run_folder(pac, RUN_ID)
    Soils(monkeypatch, pac, ("wide",))
    monkeypatch.setattr(folders, "invert_soils", stand_in)
    monkeypatch.setattr(jobs, "WAIT_S", 0.2)
    return _answer(
        _call("invert_petro", {"run_id": RUN_ID, "silex_model": "wide"}, conversation=conversation)
    )


def _run_folder(
    pac: Path, run_id: str, packages: tuple[str, ...] = PACKAGES, picked: bool = True
) -> Path:
    """A run of PROFILE in `pac`'s processing folder, ended, its three windows finished (FOLDERS),
    each holding mode 0 where `picked`; made by the assistant, or by code (sigpipe alone) without
    `packages`."""
    run_folder = pac / "processing" / PROFILE / run_id
    run_folder.mkdir(parents=True)
    windows = tuple(
        WindowOutcome(xmid_m=float(folder.removeprefix("xmid_")), folder=folder, status="succeeded")
        for folder in FOLDERS
    )
    for folder in FOLDERS if picked else ():
        (run_folder / folder).mkdir()
        DispersionCurves(curves=(MODE_0,)).save(run_folder / folder / CURVES_FILE)
    write_manifest(
        run_id, run_folder, read_profile(pac / "records" / PROFILE), (),
        preset(ProcessingMode.ACTIVE), datetime.now(UTC), (), windows, packages=packages,
        ended="completed",
    )  # fmt: skip
    return run_folder


def test_a_runs_failures_are_its_manifests_and_its_inversions(pac: Path) -> None:
    run_folder = _run_folder(pac, "20261216-100000-aaaa")
    manifest = RunManifest.load(run_folder / MANIFEST_FILE)
    failed = manifest.windows[0].replace(status="failed", error="RunError: no shot")
    manifest.replace(windows=(failed, *manifest.windows[1:])).save(run_folder / MANIFEST_FILE)
    # Its record started with the profile, before any inversion: the run's failure, as it stands.
    write_assistant_record(AssistantRun(session=f"{PROFILE}/assistant/1"), run_folder)

    assert [one.where for one in folders.run_summary(run_folder).failures] == [FOLDERS[0]]
    # Inverted, a window's inversion failed too; a record written before the checks held the
    # run's failures as well: each said once.
    run = Failure(where=FOLDERS[0], error="RunError: no shot")
    inverted = Failure(where=FOLDERS[1], error="RuntimeError: no chain")
    write_assistant_record(AssistantRun(failures=(run, inverted)), run_folder)
    assert folders.run_summary(run_folder).failures == (run, inverted)


def test_the_profiles_are_listed_field_then_synthetic_with_their_modes(pac: Path) -> None:
    listed = _listed(_call("profiles"))

    assert [(one["name"], one["record_kind"]) for one in listed] == [
        (PROFILE, "field"),
        (DRAWING, "synthetic"),
    ]
    assert listed[0] == {
        "name": PROFILE,
        "record_kind": "field",
        "kind": "active",
        "modes": ["active", "passive-active"],
        "receiver_count": 24,
        "receiver_spacing_m": pytest.approx(2.0),
        "record_count": 5,
        "error": None,
    }
    assert listed[1]["modes"] == ["active", "passive-active"]
    # A name a field profile and a drawing both hold: listed twice, refused as PAC refuses it.
    shutil.copytree(ACTIVE, pac / "modeling" / PROFILE / folders.RECORDS_FOLDER)
    assert [one["name"] for one in _listed(_call("profiles"))] == [PROFILE, DRAWING, PROFILE]
    refused = _refusal(_call("runs", {"profile": PROFILE}))
    assert refused == (
        f"Profile '{PROFILE}' exists as a field profile and as a drawing's synthetic records. "
        "Rename one of them."
    )
    # A drawing's profile: its records' folder, named for what it holds.
    drawn = folders.profile_folder(get_settings(), DRAWING)
    assert drawn == pac / "modeling" / DRAWING / folders.RECORDS_FOLDER


@pytest.mark.usefixtures("pac")
def test_the_settings_say_where_each_setting_not_given_is_set() -> None:
    schema = _answer(_call("settings", {"mode": "active"}))

    assert schema["windowing.receiver_count"]["chosen"] == "profile"
    assert schema["Mute.max_velocity_m_per_s"]["chosen"] == "profile"
    assert "chosen" not in schema["windowing.receiver_step"]


def test_the_guide_gives_a_page_of_pac_s_guide(pac: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    guide = pac / "guide.md"
    guide.write_text("# PAC's guide\n\n## Your data\n\nRecords in data/records.\n", "utf-8")
    monkeypatch.setenv("PACO_GUIDE_FILE", str(guide))
    get_settings.cache_clear()

    assert _answer(_call("guide", {"page": "your data"})) == "Records in data/records."
    refused = _refusal(_call("guide", {"page": "Drawing"}))
    assert refused == "No page 'Drawing' in PAC's guide. Its pages: Your data."


@pytest.mark.usefixtures("pac")
def test_no_guide_is_said_by_the_guide_tool(monkeypatch: pytest.MonkeyPatch) -> None:
    # PACo's own image names none: only PAC gives its guide.
    monkeypatch.delenv("PACO_GUIDE_FILE", raising=False)
    get_settings.cache_clear()

    assert _refusal(_call("guide", {"page": "Your data"})) == (
        "The host gave PACo no guide to PAC's pages."
    )


# A run's id, as sigpipe names them.
RUN_ID = "20261214-090000-dddd"
# The tools that only read, each with a call that reads something.
READING_CALLS: dict[str, dict[str, Any]] = {
    "profiles": {},
    "settings": {"mode": "active"},
    "runs": {"profile": PROFILE},
    "run_status": {"run_id": RUN_ID},
    "guide": {"page": "Your data"},
}


def _tree(folder: Path) -> dict[str, tuple[int, str] | None]:
    """Each file and folder in `folder`, by its path in it: a file's modification time (ns) and
    its bytes' hash, a folder None."""
    return {
        path.relative_to(folder).as_posix(): (
            (path.stat().st_mtime_ns, hashlib.sha256(path.read_bytes()).hexdigest())
            if path.is_file()
            else None
        )
        for path in folder.rglob("*")
    }


def test_the_reading_tools_change_nothing(pac: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Every tool the server says only reads is called: a new one joins READING_CALLS.
    tools = anyio.run(server.server.list_tools)
    reading = {tool.name for tool in tools if tool.annotations and tool.annotations.read_only_hint}
    assert reading == set(READING_CALLS)
    _run_folder(pac, RUN_ID)
    guide = pac / "guide.md"
    guide.write_text("# PAC's guide\n\n## Your data\n\nRecords in data/records.\n", "utf-8")
    monkeypatch.setenv("PACO_GUIDE_FILE", str(guide))
    get_settings.cache_clear()
    before = _tree(pac)

    for name, arguments in READING_CALLS.items():
        assert not _call(name, arguments).is_error, name
    assert _tree(pac) == before


def test_a_second_job_is_refused_while_one_goes(pac: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    stand_in = StandIn()
    going = _started(stand_in, pac, monkeypatch)

    assert going["running"] is True and going["progress"] == PROGRESS
    run_id = going["run_id"]
    # Whichever conversation asks.
    other = _run_folder(pac, "20261214-080000-eeee")
    refused = _refusal(_call("invert_petro", {"run_id": other.name, "silex_model": "wide"}))
    assert refused == (
        f"PACo runs one job at a time, and the soils' inversion of run {run_id} is going (run "
        f"{run_id}, {PROGRESS}). Follow it with run_status or stop it with stop_run."
    )
    # The workers the tool gave the job: those of PACo's settings.
    assert stand_in.workers == WORKERS
    job = jobs.JOBS.of_run(run_id)
    assert job is not None
    stand_in.go.set()
    assert job.done.wait(5)
    assert isinstance(job.result, folders.SoilsSummary) and job.result.state == "completed"


def test_the_answer_s_stop_stops_the_job_its_tool_waits_for(
    pac: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _run_folder(pac, RUN_ID)
    Soils(monkeypatch, pac, ("wide",))
    monkeypatch.setattr(folders, "invert_soils", StandIn())
    signal = stopping.Signal()
    token = stopping.SIGNAL.set(signal)  # PAC's chat sets it for the conversation
    try:
        # PAC's Stop, a moment after the call.
        threading.Timer(0.2, signal.stop).start()
        summary = _answer(_call("invert_petro", {"run_id": RUN_ID, "silex_model": "wide"}))
    finally:
        stopping.SIGNAL.reset(token)

    assert summary["state"] == "stopped"
    assert summary["inverted_window_count"] == 1  # what had finished, kept


def test_stop_run_stops_a_job_no_call_waits_for(pac: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    signal = stopping.Signal()
    token = stopping.SIGNAL.set(signal)
    try:
        run_id = _started(StandIn(), pac, monkeypatch)["run_id"]
    finally:
        stopping.SIGNAL.reset(token)
    # The answer that started it, stopped once its call returned: the job outlives it.
    signal.stop()
    job = jobs.JOBS.of_run(run_id)
    assert job is not None and not job.done.wait(0.2)

    summary = _answer(_call("stop_run", {"run_id": run_id}))

    assert summary["state"] == "stopped" and summary["run_id"] == run_id
    refused = _refusal(_call("stop_run", {"run_id": run_id}))
    assert refused == f"Run {run_id} has no job going: nothing to stop."


def test_run_status_from_another_conversation_never_stops_the_job(
    pac: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Chat a inverts; chat b follows the run and its Stop is pressed: a's job goes on.
    stand_in = StandIn()
    run_id = _started(stand_in, pac, monkeypatch, conversation="a")["run_id"]
    signal = stopping.Signal()
    signal.stop()
    token = stopping.SIGNAL.set(signal)
    try:
        going = _answer(_call("run_status", {"run_id": run_id}, conversation="b"))
    finally:
        stopping.SIGNAL.reset(token)

    job = jobs.JOBS.of_run(run_id)
    assert going["running"] is True and job is not None and not job.stop.is_set()
    stand_in.go.set()
    assert job.done.wait(5)


def test_a_job_going_is_found_by_the_profile_it_works_on(
    pac: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # For PAC: a drawing's profile kept while PACo's job reads it.
    stand_in = StandIn()
    _started(stand_in, pac, monkeypatch)

    job = jobs.JOBS.of_profile(PROFILE)
    assert job is not None and jobs.JOBS.of_profile("another") is None
    stand_in.go.set()
    assert job.done.wait(5) and jobs.JOBS.of_profile(PROFILE) is None


def test_run_status_reads_the_run_once_its_job_ended(
    pac: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Its job refused: asked again where the run stands, its summary, not the refusal again.
    _run_folder(pac, RUN_ID)
    Soils(monkeypatch, pac, ("wide",))

    def refusing(*_args: object, **_kwargs: object) -> folders.SoilsSummary:
        raise ValueError("Refused for this test.")

    monkeypatch.setattr(folders, "invert_soils", refusing)
    assert _refusal(_call("invert_petro", {"run_id": RUN_ID, "silex_model": "wide"})) == (
        "Refused for this test."
    )

    summary = _answer(_call("run_status", {"run_id": RUN_ID}))

    assert summary["run_id"] == RUN_ID


@pytest.mark.usefixtures("pac")
def test_a_fault_in_a_tool_is_said_plainly_and_logged(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    # Not a refusal (a ValueError): a fault, said as such, its traceback in the log.
    def broken(_settings: object) -> list[folders.ListedProfile]:
        raise RuntimeError("the disk went away")

    monkeypatch.setattr(folders, "profiles", broken)

    said = _refusal(_call("profiles"))

    assert said == "PACo failed (RuntimeError: the disk went away); its log says more."
    assert any(record.exc_info for record in caplog.records)


@pytest.mark.usefixtures("pac")
def test_stop_run_names_a_run_it_does_not_know() -> None:
    assert _refusal(_call("stop_run", {"run_id": "20261214-080000-ffff"})) == (
        _refusal(_call("run_status", {"run_id": "20261214-080000-ffff"}))
    )


def test_a_job_stopped_before_it_kept_anything_says_so(
    pac: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_id = _started(StandIn(kept=False), pac, monkeypatch)["run_id"]

    refused = _refusal(_call("stop_run", {"run_id": run_id}))

    assert refused == (
        f"The soils' inversion of run {run_id} stopped before any window finished: none kept."
    )


def _ended(
    kind: jobs.JobKind, result: object = None, error: BaseException | None = None
) -> jobs.Job:
    """A job of run RUN_ID, of `kind`, ended with `result` or `error` though its stop was asked
    (a Stop landing as it ends, or a job that keeps what finished)."""
    what = (
        "the next step of profile p"
        if kind == "profile"
        else f"the soils' inversion of run {RUN_ID}"
    )
    job = jobs.Job(what, "a", PROFILE, kind)
    job.begin(RUN_ID, Path(RUN_ID))
    job.stop.set()
    job.result, job.error = result, error
    job.done.set()
    return job


def _soils(
    state: Literal["completed", "stopped"], inverted_window_count: int
) -> folders.SoilsSummary:
    """Run RUN_ID's soils, `inverted_window_count` windows inverted, ended in `state`."""
    return folders.SoilsSummary(
        run_id=RUN_ID,
        profile=PROFILE,
        silex_model="wide",
        chosen="named by the user",
        state=state,
        mode_0_window_count=len(FOLDERS),
        covered_window_count=len(FOLDERS),
        inverted_window_count=inverted_window_count,
        failure_count=0,
        failures=(),
        shown_in="",
    )


@pytest.mark.parametrize(
    ("job", "said"),
    [
        # Stopped, its windows kept: the summary's.
        (
            _ended("petro_inversion", _soils("stopped", 12)),
            f"The soils' inversion of run {RUN_ID} stopped: run {RUN_ID} keeps the 12 windows "
            "inverted; invert again to invert them all.",
        ),
        (
            _ended("petro_inversion", _soils("stopped", 1)),
            f"The soils' inversion of run {RUN_ID} stopped: run {RUN_ID} keeps the 1 window "
            "inverted; invert again to invert them all.",
        ),
        # Ended before the stop landed: finished, its question said.
        (
            _ended("profile", Asked(question="q.json", said="Which row looks best?")),
            "The next step of profile p had already finished. Which row looks best?",
        ),
        (
            _ended("petro_inversion", _soils("completed", 3)),
            f"The soils' inversion of run {RUN_ID} had already finished.",
        ),
        # Refused or failed: said so.
        (
            _ended("profile", error=ValueError("No curve of mode 0 picked.")),
            "The next step of profile p was refused: No curve of mode 0 picked.",
        ),
        (
            _ended("profile", error=RuntimeError("the disk went away")),
            "The next step of profile p failed (RuntimeError: the disk went away); "
            "PACo's log says more.",
        ),
        # Stopped before anything finished.
        (
            _ended("profile", error=Stopped()),
            "The next step of profile p stopped before any window finished: none kept; "
            "the profile is as it was before, computed anew when asked again.",
        ),
    ],
)
def test_a_stop_says_how_the_job_ended(job: jobs.Job, said: str) -> None:
    assert server.stop_said(job) == said


def _named(run_folder: Path, name: str) -> Path:
    """`run_folder`, its manifest's versions naming `name` beside sigpipe, as the program that ran
    it wrote them."""
    manifest = RunManifest.load(run_folder / MANIFEST_FILE)
    versions = {**manifest.versions, name: "1.0.0"}
    manifest.replace(versions=versions).save(run_folder / MANIFEST_FILE)
    return run_folder


def test_runs_say_who_made_each_and_how_it_stands(pac: Path) -> None:
    by_hand = _named(_run_folder(pac, "20261214-100000-aaaa", packages=()), "PAC")
    _run_folder(pac, "20261214-110000-bbbb")
    # PACo's run from before 2026-12-10 (its name written "paco"), and a run made by code.
    _named(_run_folder(pac, "20261214-090000-dddd", packages=()), "paco")
    _run_folder(pac, "20261214-080000-eeee", packages=())

    with computing(_run_folder(pac, "20261214-120000-cccc")):
        listed = _listed(_call("runs", {"profile": PROFILE}))

    # PACo's, the user's on PAC's pages, or no one's known.
    assert [(one["run_id"], one["made_by"], one["state"]) for one in listed] == [
        ("20261214-120000-cccc", "paco", "running"),
        ("20261214-110000-bbbb", "paco", "completed"),
        ("20261214-100000-aaaa", "user", "completed"),
        ("20261214-090000-dddd", "paco", "completed"),
        ("20261214-080000-eeee", None, "completed"),
    ]
    assert all(one["window_count"] == len(FOLDERS) for one in listed)
    # A run with no job: its summary from its folder.
    summary = _answer(_call("run_status", {"run_id": by_hand.name}))
    assert summary["made_by"] == "user" and summary["mode_0_window_count"] == 3
    assert summary["informed_depth_range_m"] is None
    assert _listed(_call("runs", {"profile": DRAWING})) == []
    refused = _refusal(_call("runs", {"profile": "nowhere"}))
    assert refused.startswith("Unknown profile 'nowhere'.")


class Soils:
    """Stand-ins for the soils' inversion: the Silex models there are (those `named`, of
    COVERAGE), their coverage, sigpipe's invert_profile_petro (the last window failing) and its
    saving of the profile; what each was given kept."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, pac: Path, named: tuple[str, ...]) -> None:
        self.inverted: list[tuple[list[str], Path, bool]] = []
        self.saved: list[Path | None] = []
        self.models = {name: (pac / name, SilexCard.model_construct(name=name)) for name in named}
        monkeypatch.setattr(folders, "silex_models", self.catalog)
        for module in (inversion, folders):
            monkeypatch.setattr(module, "silex_model_coverage", self.coverage)
        monkeypatch.setattr(folders, "invert_profile_petro", self.invert)
        monkeypatch.setattr(folders, "save_profile_products", self.save)
        monkeypatch.setattr(folders, "save_profile_figures", self.draw)

    def catalog(self, _: Settings) -> dict[str, tuple[Path, SilexCard]]:
        return self.models

    def coverage(self, _: Path, card: SilexCard) -> dict[str, tuple[RangeGap, ...]]:
        return COVERAGE[card.name]

    def invert(
        self,
        run_folder: Path,
        units: list[str],
        model_folder: Path,
        workers: int,
        on_window: Callable[[int, int, PetroOutcome], None],
        stop: threading.Event,
    ) -> tuple[PetroOutcome, ...]:
        assert workers == WORKERS and not stop.is_set()
        self.inverted.append((units, model_folder, being_computed(run_folder)))
        outcomes = (
            *(PetroOutcome(unit=unit, model=SAND) for unit in units[:-1]),
            PetroOutcome(unit=units[-1], model=None, error_type="ValueError", message="refused"),
        )
        for done, outcome in enumerate(outcomes, start=1):
            on_window(done, len(outcomes), outcome)
        return outcomes

    def save(self, _: Path, model_folder: Path | None = None) -> tuple[()]:
        self.saved.append(model_folder)
        return ()

    def draw(self, *_: object) -> None:
        pass


def test_the_soils_are_inverted_with_the_silex_model_named(
    pac: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    soils = Soils(monkeypatch, pac, tuple(COVERAGE))
    run_folder = _run_folder(pac, "20261214-100000-aaaa")

    summary = _answer(_call("invert_petro", {"run_id": run_folder.name, "silex_model": "narrow"}))

    assert summary == {
        "run_id": run_folder.name,
        "profile": PROFILE,
        "silex_model": "narrow",
        "chosen": "named by the user",
        "state": "completed",
        "mode_0_window_count": 3,
        "covered_window_count": 1,
        "inverted_window_count": 2,
        "failure_count": 1,
        "failures": [{"where": FOLDERS[2], "error": "ValueError: refused"}],
        "shown_in": f"Processing's Visualization: profile {PROFILE}, run {run_folder.name}",
    }
    # Every window holding mode 0, the run held as sigpipe's profile runner holds it meanwhile; the
    # profile saved again with the model.
    assert soils.inverted == [(list(FOLDERS), pac / "narrow", True)]
    assert soils.saved == [pac / "narrow"] and not being_computed(run_folder)
    refused = _refusal(_call("invert_petro", {"run_id": run_folder.name, "silex_model": "x"}))
    assert refused == "Unknown Silex model 'x'. Available: wide, narrow, elsewhere."


def test_the_silex_extra_missing_is_said_once_plainly(
    pac: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    Soils(monkeypatch, pac, tuple(COVERAGE))
    run_folder = _run_folder(pac, "20261214-100000-aaaa")

    def missing(*_: object) -> tuple[PetroOutcome, ...]:
        # As sigpipe refuses a profile, before any window works, where keras is not installed.
        raise silex_missing("keras")

    monkeypatch.setattr(folders, "invert_profile_petro", missing)

    refused = _refusal(_call("invert_petro", {"run_id": run_folder.name, "silex_model": "narrow"}))

    assert refused == str(silex_missing("keras"))


def test_the_soils_are_inverted_with_the_silex_model_covering_the_most_windows(
    pac: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    Soils(monkeypatch, pac, tuple(COVERAGE))
    run_folder = _run_folder(pac, "20261214-100000-aaaa")

    summary = _answer(_call("invert_petro", {"run_id": run_folder.name}))

    assert summary["silex_model"] == "wide" and summary["chosen"] == "covering the most windows"
    assert summary["covered_window_count"] == 3


def test_no_silex_model_covering_a_window_is_said_naming_the_models(
    pac: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    soils = Soils(monkeypatch, pac, ("elsewhere",))
    run_folder = _run_folder(pac, "20261214-100000-aaaa")

    refused = _refusal(_call("invert_petro", {"run_id": run_folder.name}))

    assert refused == (
        f"No Silex model covers the mode 0 of a window of run {run_folder.name} (models: "
        "elsewhere). Name one to invert the soils with it anyway."
    )
    assert soils.inverted == []
    # A run without mode 0: nothing to invert.
    unpicked = _run_folder(pac, "20261214-110000-bbbb", picked=False)
    refused = _refusal(_call("invert_petro", {"run_id": unpicked.name}))
    assert refused == f"Run {unpicked.name} holds no window with mode 0: nothing to invert."
    # A run being computed is left to its runner.
    with computing(run_folder):
        refused = _refusal(
            _call("invert_petro", {"run_id": run_folder.name, "silex_model": "elsewhere"})
        )
    assert refused == f"Run {run_folder.name} is being computed: invert its soils once it ends."
    # A run PAC's pages hold longer than a moment (a page writing it, a job of theirs) is refused
    # as the seismic inversion refuses it (finishing.held).
    monkeypatch.setattr(finishing, "HOLD_WAIT_S", 0.2)
    with (run_folder / RUN_LOCK).open("a+", encoding="utf-8") as lock:
        lock_file(lock, shared=True)
        refused = _refusal(
            _call("invert_petro", {"run_id": run_folder.name, "silex_model": "elsewhere"})
        )
    assert refused == f"Run {run_folder.name} is in use on PAC's pages: try again once it is free."
    assert soils.inverted == []
    # A page's probe, a hold of a moment, waited for.
    monkeypatch.setattr(finishing, "HOLD_WAIT_S", 5.0)
    with (run_folder / RUN_LOCK).open("a+", encoding="utf-8") as lock:
        lock_file(lock, shared=True)
        threading.Timer(0.3, lock.close).start()
        _answer(_call("invert_petro", {"run_id": run_folder.name, "silex_model": "elsewhere"}))
    assert len(soils.inverted) == 1


def test_a_silex_model_sigpipe_refuses_is_left_out(
    pac: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(BUNDLED_MODELS_VARIABLE, str(pac / "bundled"))  # none bundled
    imported = pac / "silex_models"
    for name in ("broken", "partial"):
        (imported / name).mkdir(parents=True)
        (imported / name / "card.json").write_text("{}")
    for file in ("network.keras", "vocabulary.json"):
        (imported / "broken" / file).write_text("{}")

    assert folders.silex_models(get_settings()) == {}

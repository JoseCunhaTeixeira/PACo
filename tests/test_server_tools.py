"""PACo's tools (paco.server), called in memory as PAC's chat calls them, on PAC's folders made in
a test's own folder: the stored active line a field profile and a drawing's records. A stand-in
for the workflow's run where the test is about the tool (its job, its wait, its stop), the
workflow itself end to end once."""

import hashlib
import shutil
import threading
from collections.abc import Callable, Iterator, Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import anyio
import numpy as np
import pytest
from mcp import Client
from mcp.types import CallToolResult
from sigpipe.algorithms.inversion.dispersion.petro.catalog import BUNDLED_MODELS_VARIABLE
from sigpipe.applications.line.folder import (
    RUN_LOCK,
    being_computed,
    computing,
    new_run_folder,
    window_folder,
)
from sigpipe.applications.line.manifest import PetroOutcome, RunEnd, RunManifest, WindowOutcome
from sigpipe.applications.line.picking import CURVES_FILE
from sigpipe.applications.line.processing import LineProcessing, ProcessingMode
from sigpipe.applications.line.runner import write_manifest
from sigpipe.io.profile_folder import read_profile
from sigpipe.objects.acquisition.profile import Profile
from sigpipe.objects.coordinate import Coordinate
from sigpipe.objects.dispersion.dispersion import DispersionCurve, DispersionCurves
from sigpipe.objects.grounds.petro_model import PetroModel, SoilType
from sigpipe.objects.inversion.inversion import Sampling
from sigpipe.objects.inversion.silex import RangeGap, SilexCard
from sigpipe.running.locking import lock_file
from sigpipe.running.tasks import Stopped
from stored_lines import ACTIVE

from paco import folders, jobs, server, stopping
from paco.agent.conversion import result_for_model
from paco.presets import preset
from paco.settings import Settings, get_settings
from paco.workflow import inversion
from paco.workflow.record import WorkflowRun, write_workflow_record
from paco.workflow.run import PACKAGES

# The profile the tests run, a field one; the drawing whose records are the same line.
PROFILE, DRAWING = "line", "drawn"
# Where the stand-in for run_line says its run stands.
PROGRESS = "making the dispersion images: 1 of 3"
# The cores a run takes in the tests (PACO_WORKERS).
WORKERS = 2
# How often a stand-in run looks whether it is let go or stopped, s.
STAND_IN_POLL_S = 0.01
# How long a test waits for what a thread does, s: far over what it takes.
TIMEOUT_S = 60.0
# The end-to-end run's inversions: chains this short run in seconds (they never converge, so
# each window is inverted once more).
SHORT_SAMPLING = Sampling(iteration_count=1_500, chain_count=2)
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
    """PAC's folders in `tmp_path`, as PACo's settings name them: the stored active line a field
    profile (PROFILE) and the records of a drawing (DRAWING), beside a drawing that made no line
    yet; no run. The tools' polls quick."""
    for folder in ("records", "modeling", "processing", "silex_models"):
        monkeypatch.setenv(f"PACO_{folder.upper()}_DIR", str(tmp_path / folder))
    monkeypatch.setenv("PACO_WORKERS", str(WORKERS))
    shutil.copytree(ACTIVE, tmp_path / "records" / PROFILE)
    shutil.copytree(ACTIVE, tmp_path / "modeling" / DRAWING / folders.RECORDS_FOLDER)
    (tmp_path / "modeling" / "unmade").mkdir()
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
    """Stands in for run_line: starts its run as run_line does (a new run folder, held by sigpipe's
    line runner, its run.json saying one window finished, told as PROGRESS), says so, then waits
    to be let `go`, or stopped; completed, its record written, or stopped, its windows `kept`
    (else its folder removed, Stopped raised as run_line raises it)."""

    def __init__(self, kept: bool = True) -> None:
        self.go = threading.Event()
        self.kept = kept
        self.given: dict[str, str] | None = None
        self.receiver_count: int | None = None
        self.workers: int | None = None
        self.profile: str | None = None

    def __call__(
        self,
        processing: LineProcessing,
        profile: Profile,
        _profile_folder: Path,
        runs_folder: Path,
        *,
        workers: int,
        stop: threading.Event,
        given: Mapping[str, str],
        on_started: Callable[[str], None],
        on_progress: Callable[[str], None],
        **_: object,
    ) -> WorkflowRun:
        self.workers, self.given, self.profile = workers, dict(given), profile.name
        self.receiver_count = processing.windowing.receiver_count
        run_id, run_folder = new_run_folder(runs_folder)
        started_at = datetime.now(UTC)
        window = WindowOutcome(xmid_m=10.0, folder=FOLDERS[0], status="succeeded")

        def manifest(ended: RunEnd | None) -> RunManifest:
            return write_manifest(
                run_id, run_folder, profile, (), processing, started_at, (), (window,),
                packages=PACKAGES, ended=ended,
            )  # fmt: skip

        with computing(run_folder):
            manifest(None)
            on_started(run_id)
            on_progress(PROGRESS)
            while not self.go.is_set() and not stop.wait(STAND_IN_POLL_S):
                pass
            stopped = stop.is_set()
            manifest("stopped" if stopped else "completed")
        if stopped:
            if not self.kept:
                shutil.rmtree(run_folder)
            raise Stopped()
        record = WorkflowRun(
            profile=profile.name, mode=processing.mode, run_id=run_id, given=dict(given)
        )
        write_workflow_record(record, run_folder)
        return record


def _call(
    tool: str,
    arguments: dict[str, Any] | None = None,
    reported: list[tuple[float, float | None, str | None]] | None = None,
) -> CallToolResult:
    """A call of `tool` on PACo's server, in memory, as PAC's chat makes it, in a conversation of
    its own; the progress it reports kept in `reported`."""

    async def report(progress: float, total: float | None, message: str | None) -> None:
        if reported is not None:
            reported.append((progress, total, message))

    async def call() -> CallToolResult:
        async with Client(server.server) as client:
            return await client.call_tool(tool, arguments or {}, progress_callback=report)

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


def _started(stand_in: StandIn, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """The workflow's run of PROFILE started on `stand_in`, its tool waiting a moment only: where
    the run stands."""
    monkeypatch.setattr(server, "run_line", stand_in)
    monkeypatch.setattr(jobs, "WAIT_S", 0.2)
    return _answer(_call("run_workflow", {"profile": PROFILE, "mode": "active"}))


def _run_folder(
    pac: Path, run_id: str, packages: tuple[str, ...] = PACKAGES, picked: bool = True
) -> Path:
    """A run of PROFILE in `pac`'s processing folder, ended, its three windows finished (FOLDERS),
    each holding mode 0 where `picked`; made by the workflow, or by PAC's pages without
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
    refused = _refusal(_call("run_workflow", {"profile": PROFILE, "mode": "active"}))
    assert refused == (
        f"Profile '{PROFILE}' exists as a field profile and as a drawing's synthetic records. "
        "Rename one of them."
    )


@pytest.mark.usefixtures("pac")
def test_a_profile_in_several_modes_is_run_in_the_one_said() -> None:
    refused = _refusal(_call("run_workflow", {"profile": PROFILE}))

    assert (
        refused == f"Profile '{PROFILE}' runs in several modes (active, passive-active): say which."
    )
    unknown = _refusal(_call("run_workflow", {"profile": "nowhere", "mode": "active"}))
    assert unknown == f"Unknown profile 'nowhere'. Available profiles: {PROFILE}, {DRAWING}."


@pytest.mark.usefixtures("pac")
def test_the_settings_say_where_the_workflow_chooses_what_is_not_given() -> None:
    schema = _answer(_call("settings", {"mode": "active"}))

    assert schema["windowing.receiver_count"]["chosen"] == "line"
    assert schema["Mute.max_velocity_m_per_s"]["chosen"] == "line"
    assert "chosen" not in schema["windowing.receiver_step"]


def test_settings_the_workflow_refuses_are_said_before_it_runs(pac: Path) -> None:
    refused = _refusal(
        _call(
            "run_workflow",
            {"profile": PROFILE, "mode": "active", "settings": {"windowing.receiver_cont": 12}},
        )
    )
    assert refused.startswith("The settings do not fit the 'active' workflow:\n- ")
    assert "Did you mean receiver_count?" in refused
    # A muting with nothing to mute, refused by the line's check (sigpipe's check_line): no run.
    muting = {"Mute.taper_sample_count": 4}
    refused = _refusal(
        _call("run_workflow", {"profile": PROFILE, "mode": "active", "settings": muting})
    )
    assert "Shift and Mute keep everything: give Mute a time or a velocity" in refused
    assert not (pac / "processing").exists()


@pytest.mark.usefixtures("pac")
def test_a_window_in_metres_runs_with_the_receivers_it_spans(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # PROFILE: the stored line, 24 receivers 2 m apart.
    stand_in = StandIn()
    monkeypatch.setattr(server, "run_line", stand_in)
    monkeypatch.setattr(jobs, "WAIT_S", 0.2)
    in_metres = {"profile": PROFILE, "mode": "active", "settings": {"windowing.length_m": 16}}
    going = _answer(_call("run_workflow", in_metres))
    stand_in.go.set()
    summary = _answer(_call("run_status", {"run_id": going["run_id"]}))

    assert stand_in.receiver_count == 9
    # The run's record: the receivers, as the user gave them.
    assert stand_in.given == {"windowing.receiver_count": "9"}
    assert summary["given"] == {"windowing.receiver_count": "9"}


def test_a_window_in_metres_off_the_spacing_is_refused_naming_the_nearest(pac: Path) -> None:
    def refusal(length_m: float) -> str:
        settings = {"windowing.length_m": length_m}
        return _refusal(
            _call("run_workflow", {"profile": PROFILE, "mode": "active", "settings": settings})
        )

    assert "24 m (13 receivers) or 26 m (14 receivers)" in refusal(25)
    # 2 m: 2 receivers, refused as a count of 2 is.
    assert "receiver_count" in refusal(2)
    assert not (pac / "processing").exists()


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


@pytest.mark.usefixtures("pac")
def test_a_profile_runs_end_to_end_into_its_summary(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(inversion, "SAMPLING", SHORT_SAMPLING)
    progress: list[tuple[float, float | None, str | None]] = []

    summary = _answer(
        _call("run_workflow", {"profile": PROFILE, "mode": "active"}, reported=progress)
    )

    assert summary["state"] == "completed", summary
    assert summary["profile"] == PROFILE and summary["mode"] == "active"
    assert summary["made_by"] == "workflow"
    assert summary["given"] == {}
    assert summary["window_length_why"]  # the workflow chose it, and said why
    assert summary["window_count"] >= summary["mode_0_window_count"] > 0
    assert summary["inverted_window_count"] > 0
    shallow_m, deep_m = summary["informed_depth_range_m"]
    slow_m_per_s, fast_m_per_s = summary["shear_velocity_range_m_per_s"]
    assert 0 < shallow_m <= deep_m and 0 < slow_m_per_s <= fast_m_per_s
    assert summary["shown_in"] == (
        f"Processing's Visualization: profile {PROFILE}, run {summary['run_id']}"
    )
    # Its stages reported as it went, in the run's order (a short one may fall between two
    # reports), each notification's progress above the last's.
    reported = list(
        dict.fromkeys(message.partition(":")[0] for _, _, message in progress if message)
    )
    stages = [
        "preprocessing the records",
        "trying window lengths",
        "trying mutes",
        "preprocessing the records again with the mute",
        "making the dispersion images",
        "trying changes of the line's settings",
        "making the line again with the change kept",
        "auto-picking mode 0 on every window",
        "inverting the windows for Vs",
        "saving the sections and figures",
    ]
    assert "making the dispersion images" in reported
    assert reported == [stage for stage in stages if stage in reported]
    assert [number for number, _, _ in progress] == list(range(1, len(progress) + 1))
    # Its job ended: its status its summary, its profile's runs it alone.
    assert _answer(_call("run_status", {"run_id": summary["run_id"]})) == summary
    (listed,) = _listed(_call("runs", {"profile": PROFILE}))
    assert listed["run_id"] == summary["run_id"] and listed["state"] == "completed"


@pytest.mark.usefixtures("pac")
def test_a_second_job_is_refused_while_one_goes(monkeypatch: pytest.MonkeyPatch) -> None:
    stand_in = StandIn()
    going = _started(stand_in, monkeypatch)

    assert going["running"] is True and going["progress"] == PROGRESS
    run_id = going["run_id"]
    # Whichever conversation asks.
    refused = _refusal(_call("run_workflow", {"profile": DRAWING, "mode": "active"}))
    assert refused == (
        f"PACo runs one job at a time, and the workflow's run of profile {PROFILE} is going (run "
        f"{run_id}, {PROGRESS}). Follow it with run_status or stop it with stop_run."
    )
    # The settings the tool gave the run: those of PACo's settings, the user's as given.
    assert stand_in.workers == WORKERS and stand_in.given == {} and stand_in.profile == PROFILE
    stand_in.go.set()
    summary = _answer(_call("run_status", {"run_id": run_id}))
    assert summary["state"] == "completed" and summary["given"] == {}


@pytest.mark.usefixtures("pac")
def test_a_drawings_records_are_run_as_its_profile(monkeypatch: pytest.MonkeyPatch) -> None:
    stand_in = StandIn()
    stand_in.go.set()
    monkeypatch.setattr(server, "run_line", stand_in)

    summary = _answer(_call("run_workflow", {"profile": DRAWING, "mode": "active"}))

    # Its records' folder is named for what it holds: the run's profile is named for its drawing.
    assert stand_in.profile == DRAWING and summary["profile"] == DRAWING


@pytest.mark.usefixtures("pac")
def test_the_answer_s_stop_stops_the_job_its_tool_waits_for(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(server, "run_line", StandIn())
    signal = stopping.Signal()
    token = stopping.SIGNAL.set(signal)  # PAC's chat sets it for the conversation
    try:
        # PAC's Stop, a moment after the call.
        threading.Timer(0.2, signal.stop).start()
        summary = _answer(_call("run_workflow", {"profile": PROFILE, "mode": "active"}))
    finally:
        stopping.SIGNAL.reset(token)

    assert summary["state"] == "stopped"
    assert summary["window_count"] == 1  # what had finished, kept


@pytest.mark.usefixtures("pac")
def test_stop_run_stops_a_job_no_call_waits_for(monkeypatch: pytest.MonkeyPatch) -> None:
    signal = stopping.Signal()
    token = stopping.SIGNAL.set(signal)
    try:
        run_id = _started(StandIn(), monkeypatch)["run_id"]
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


def test_a_run_stopped_before_any_window_finished_keeps_nothing(
    pac: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_id = _started(StandIn(kept=False), monkeypatch)["run_id"]

    refused = _refusal(_call("stop_run", {"run_id": run_id}))

    assert refused == (
        f"The workflow's run of profile {PROFILE} stopped before any window finished: none kept."
    )
    assert not (pac / "processing" / PROFILE / run_id).exists()


def test_runs_say_who_made_each_and_how_it_stands(pac: Path) -> None:
    by_hand = _run_folder(pac, "20261214-100000-aaaa", packages=())
    _run_folder(pac, "20261214-110000-bbbb")

    with computing(_run_folder(pac, "20261214-120000-cccc")):
        listed = _listed(_call("runs", {"profile": PROFILE}))

    assert [(one["run_id"], one["made_by"], one["state"]) for one in listed] == [
        ("20261214-120000-cccc", "workflow", "running"),
        ("20261214-110000-bbbb", "workflow", "completed"),
        ("20261214-100000-aaaa", "PAC's pages", "completed"),
    ]
    assert all(one["window_count"] == len(FOLDERS) for one in listed)
    # A run with no job: its summary from its folder; the settings given unknown without the
    # workflow's record.
    summary = _answer(_call("run_status", {"run_id": by_hand.name}))
    assert summary["made_by"] == "PAC's pages" and summary["given"] is None
    assert summary["window_length_why"] is None and summary["mode_0_window_count"] == 3
    assert summary["informed_depth_range_m"] is None
    assert _listed(_call("runs", {"profile": DRAWING})) == []
    refused = _refusal(_call("runs", {"profile": "nowhere"}))
    assert refused.startswith("Unknown profile 'nowhere'.")


class Soils:
    """Stand-ins for the soils' inversion: the Silex models there are (those `named`, of
    COVERAGE), their coverage, sigpipe's invert_line_petro (the last window failing) and its
    saving of the line; what each was given kept."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, pac: Path, named: tuple[str, ...]) -> None:
        self.inverted: list[tuple[list[str], Path, bool]] = []
        self.saved: list[Path | None] = []
        self.models = {name: (pac / name, SilexCard.model_construct(name=name)) for name in named}
        monkeypatch.setattr(folders, "silex_models", self.catalog)
        for module in (inversion, folders):
            monkeypatch.setattr(module, "silex_model_coverage", self.coverage)
        monkeypatch.setattr(folders, "invert_line_petro", self.invert)
        monkeypatch.setattr(folders, "save_line", self.save)
        monkeypatch.setattr(folders, "save_line_figures", self.draw)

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
    # Every window holding mode 0, the run held as sigpipe's line runner holds it meanwhile; the
    # line saved again with the model.
    assert soils.inverted == [(list(FOLDERS), pac / "narrow", True)]
    assert soils.saved == [pac / "narrow"] and not being_computed(run_folder)
    refused = _refusal(_call("invert_petro", {"run_id": run_folder.name, "silex_model": "x"}))
    assert refused == "Unknown Silex model 'x'. Available: wide, narrow, elsewhere."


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
    # A run PAC's pages hold (a page writing it, a job of theirs) is refused at once, not waited
    # for.
    with (run_folder / RUN_LOCK).open("a+", encoding="utf-8") as lock:
        lock_file(lock, shared=True)
        refused = _refusal(
            _call("invert_petro", {"run_id": run_folder.name, "silex_model": "elsewhere"})
        )
    assert (
        refused
        == f"Run {run_folder.name} is in use on PAC's pages: invert its soils once it is free."
    )
    assert soils.inverted == []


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

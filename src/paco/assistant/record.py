"""An assistant's run's record, <run folder>/ASSISTANT_FILE: the profile's settings and each
inverted window's choices (its inversion's bounds and iterations), each with its origin and why;
each window's curve and model as PACo's checks judged them, with their marks and retries; the
windows the user left out or took back; the session's history; and what failed. Written by PACo
as the profile goes, read by PAC. sigpipe's run.json holds the run as any run (its processing: the
settings the user chose), and sigpipe's reports the measures."""

from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from pydantic import Field
from sigpipe.applications.profile.manifest import RunManifest
from sigpipe.objects.model import Model, write_atomic

ASSISTANT_FILE = "assistant.json"

# A setting's origin: the user's own, a row they kept, the usual rules, or a check's retry.
type Origin = Literal["you", "row", "rules", "check"]
# How a check judged a window's curve or model: passed, marked (shown, blocking nothing) or
# refused (left out unless the user takes it back).
type WindowVerdict = Literal["passed", "marked", "refused"]
# The marks shown with a curve or a model that leave it passed, as G3's and G4's notes did: points
# in the aliasing zone or beyond the window's reach, velocity falling with wavelength; along the
# profile, a change shared with one side, no neighbours to judge it by; the band the user's fix gave
# it. Every other mark marks it, or refuses it.
NOTES = frozenset(
    {
        "aliasing_zone",
        "beyond_reach",
        "inverse_dispersion",
        "a_change",
        "no_neighbours",
        "your_band",
    }
)
# What an event of the session's history is: the cleaning said, a step's row kept, settings
# given, the profile computed, the picks checked, the profile inverted, the models saved.
type EventKind = Literal["cleaning", "step", "given", "profile", "picks", "inversion"]
# Who decided what an event says: PACo, or the user (a row kept from a set, a value or a setting
# given, a stretch to pick again).
type Who = Literal["paco", "user"]


class Choice(Model):
    """A setting chosen (`setting`, as the chat's settings name it, <holder>.<field>:
    prior.max_depth_m, sampling.iteration_count), its `value` as written (written), why, and its
    `origin`."""

    setting: str
    value: str
    why: str
    origin: Origin = "rules"


class Mark(Model):
    """What a check found (`check`, its name: mode_jump, prior_only) and said of it (`said`);
    whether it refuses the window (`refuses`)."""

    check: str
    said: str
    refuses: bool = False


class Retry(Model):
    """A retry a window's checks asked (`checks`) and the settings it changed (`settings`, by
    Picking field, or prior.<FreeLayers field> and sampling.<Sampling field>); a re-pick along
    its neighbours' median curve, the points it followed (`guide_points`: frequency in Hz,
    velocity in m/s; Picking.guide_points)."""

    checks: tuple[str, ...]
    settings: dict[str, float]
    guide_points: tuple[tuple[float, float], ...] | None = None


class WindowCheck(Model):
    """A window's curve or model as PACo's checks judged it: its `verdict`, its marks and the
    retries it was given, in order."""

    verdict: WindowVerdict
    marks: tuple[Mark, ...] = ()
    retries: tuple[Retry, ...] = ()


class Event(Model):
    """A moment of the session's history: when (`at`), what (`kind`), said in a line, and who
    decided it (`by`; None in a record from before it was said); a step's question file
    (`question`, in the processing folder), for its set to open again."""

    at: datetime
    kind: EventKind
    said: str
    by: Who | None = None
    question: str | None = None


class Failure(Model):
    """What failed (`where`: the profile, a record's file name or a window's folder) and its
    `error`."""

    where: str
    error: str


class AssistantRun(Model):
    """The assistant's record of a run, every window by folder (xmid_<x>): the profile's settings
    with their origins (`settings`); each inverted window's choices (`windows`: its
    inversion's); each window's curve and model as the checks judged them (`curves`, `models`),
    and each curve's and model's file as PACo saved it (`curve_digests`, `model_digests`, its
    content's SHA-256: one changed since is the user's, a copy of the run keeping it); the windows
    the user left out of the inversion (`left_out`), the refused curves they inverted anyway
    (`taken_back`); the session's history and its folder
    (`session`: <profile>/assistant/<id>); and the windows whose inversion failed (`failures`;
    the run's own failures are its manifest's, run_failures; a record written before the checks
    holds those too). A record written before the checks reads with the rest empty."""

    settings: tuple[Choice, ...] = ()
    windows: dict[str, tuple[Choice, ...]] = Field(default_factory=dict)
    curves: dict[str, WindowCheck] = Field(default_factory=dict)
    curve_digests: dict[str, str] = Field(default_factory=dict)
    models: dict[str, WindowCheck] = Field(default_factory=dict)
    model_digests: dict[str, str] = Field(default_factory=dict)
    left_out: tuple[str, ...] = ()
    taken_back: tuple[str, ...] = ()
    history: tuple[Event, ...] = ()
    session: str | None = None
    failures: tuple[Failure, ...] = ()


def write_assistant_record(run: AssistantRun, folder: Path) -> None:
    """Write `run` into the run's `folder`, in place of its record."""
    write_atomic(folder / ASSISTANT_FILE, run.model_dump_json(indent=2))


def update_assistant_record(
    run_folder: Path, event: Event | None = None, **changes: object
) -> AssistantRun:
    """The record of the run in `run_folder` with `changes` (AssistantRun's fields) and `event`
    added to its history, the rest as it holds them (a new record where it has none), written in
    its place: the record."""
    record = read_assistant_record(run_folder) or AssistantRun()
    if event is not None:
        changes["history"] = (*record.history, event)
    record = record.replace(**changes)
    write_assistant_record(record, run_folder)
    return record


def event_now(kind: EventKind, said: str, by: Who, question: str | None = None) -> Event:
    """What happens now, of `kind`, said `said`, decided `by` (`question`: its step's question
    file)."""
    return Event(at=datetime.now(UTC), kind=kind, said=said, by=by, question=question)


def written(value: object) -> str:
    """A setting's value as a record writes it: a number grouped by thousands (1_500), any
    other as Python writes it."""
    if isinstance(value, bool) or not isinstance(value, int | float):
        return str(value)
    return f"{value:_}" if isinstance(value, int) else f"{value:_g}"


def read_assistant_record(folder: Path) -> AssistantRun | None:
    """The record of the run in `folder`; None where the assistant did not compute it."""
    path = folder / ASSISTANT_FILE
    return (
        AssistantRun.model_validate_json(path.read_text(encoding="utf-8"))
        if path.exists()
        else None
    )


def run_failures(manifest: RunManifest) -> tuple[Failure, ...]:
    """The failed records (by file name) and windows (by folder) of the run of `manifest`, with
    their errors."""
    records = (
        Failure(where=one.name, error=one.error or "")
        for one in manifest.records
        if one.status == "failed"
    )
    windows = (
        Failure(where=one.folder, error=one.error or "")
        for one in manifest.windows
        if one.status == "failed"
    )
    return (*records, *windows)

"""An assistant's run's record, <run folder>/ASSISTANT_FILE: each inverted window's choices (its
inversion's bounds and iterations) with their reasons, the windows the user left out, and what
failed. sigpipe's run.json holds
the run as any run (its processing: the settings the user chose), and sigpipe's reports the
measures."""

from pathlib import Path

from pydantic import Field
from sigpipe.applications.line.manifest import RunManifest
from sigpipe.objects.model import Model, write_atomic

ASSISTANT_FILE = "assistant.json"


class Choice(Model):
    """A setting chosen for a window (`setting`, as the chat's settings name it, <holder>.<field>:
    prior.max_depth_m, sampling.iteration_count), its `value` as written, and `why`."""

    setting: str
    value: str
    why: str


class Failure(Model):
    """What failed (`where`: the line, a record's file name or a window's folder) and its
    `error`."""

    where: str
    error: str


class AssistantRun(Model):
    """The assistant's record of a run: each inverted window's choices (`windows`, by folder,
    xmid_<x>: its inversion's), the windows the user left out of the inversion (`left_out`, by
    folder), and what failed (`failures`: a record, a window, an inversion)."""

    windows: dict[str, tuple[Choice, ...]] = Field(default_factory=dict)
    left_out: tuple[str, ...] = ()
    failures: tuple[Failure, ...] = ()


def write_assistant_record(run: AssistantRun, folder: Path) -> None:
    """Write `run` into the run's `folder`, in place of its record."""
    write_atomic(folder / ASSISTANT_FILE, run.model_dump_json(indent=2))


def read_assistant_record(folder: Path) -> AssistantRun | None:
    """The record of the run in `folder`; None where the assistant did not invert it."""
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

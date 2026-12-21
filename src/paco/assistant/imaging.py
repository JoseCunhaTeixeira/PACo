"""Windows imaged into a folder of their own, as the assistant's sets image them: on a profile's
records processed once, each window's velocity grid raised where its ridge peaks on the grid's
edge (raise_grids)."""

import shutil
import threading
from collections.abc import Collection, Sequence
from pathlib import Path

from sigpipe.applications.profile.manifest import RecordOutcome, WindowOutcome
from sigpipe.applications.profile.processing import ProfileProcessing
from sigpipe.applications.profile.runner import process_windows
from sigpipe.objects.acquisition.profile import Profile
from sigpipe.objects.acquisition.window import Exclusions, Window
from sigpipe.running.tasks import ProgressCallback

from paco.assistant.profile import raise_grids


def image_windows(
    processing: ProfileProcessing,
    profile: Profile,
    windows: Sequence[Window],
    records: tuple[RecordOutcome, ...],
    records_folder: Path,
    folder: Path,
    workers: int,
    exclusions: Exclusions | None = None,
    *,
    given: Collection[str] = (),
    on_progress: ProgressCallback | None = None,
    stop: threading.Event | None = None,
) -> tuple[ProfileProcessing, tuple[WindowOutcome, ...]]:
    """`windows` imaged with `processing` from the processed records of `records_folder` into
    `folder` (made afresh), those whose ridge peaks on the grid's edge made again with the grid
    they ask (raise_grids; an edge the user gave, `given`, never moved): `processing` with their
    own steps, and every window's outcome."""
    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir(parents=True)
    outcomes = process_windows(
        processing,
        profile,
        list(windows),
        records,
        folder,
        workers,
        on_progress=on_progress,
        records_folder=records_folder,
        exclusions=exclusions,
        stop=stop,
    )
    return raise_grids(
        processing, profile, windows, outcomes, records, records_folder, folder, workers,
        exclusions, stop, given,
    )  # fmt: skip

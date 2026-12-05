"""A line's windows as the workflow sets them (step 1's design): the line's length, the one of the
ladder's whose images read clean at the most xmids, each image read without the truth
(paco.qc.reading); and each window's own shot range."""

import threading
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from sigpipe.algorithms.presets import ActivePreset, PassivePreset, apply_overrides, resolve_preset
from sigpipe.algorithms.quality.measures import SignalLimits
from sigpipe.algorithms.windowing import build_windows
from sigpipe.base.model import Model
from sigpipe.base.profile import Profile
from sigpipe.base.window import MASWWindow
from sigpipe.dataio.run import RecordOutcome, RunError, load_image
from sigpipe.runs.processing import RECORDS_FOLDER, process_windows

from paco.qc.images import from_dispersion_image
from paco.qc.reading import RidgeReading, choose_line_length, line_verdicts, read_ridge
from paco.qc.segments import SegmentRules, sized_slicing
from paco.qc.windows import ladder
from paco.workflow.record import Choice

# The lengths a line tries (receivers): those up to half its receivers (paco.qc.windows.ladder).
LADDER = (5, 7, 9, 11, 13, 15, 17, 21, 25, 33, 41, 47)
# Inside the run's folder: each length's images, <length>/xmid_<x>/.
TRIALS_FOLDER = "trials"

type Preset = ActivePreset | PassivePreset


class LineLength(Model):
    """The line's window `length` (receivers), `why`, and its `windows` at that length."""

    length: int
    why: str
    windows: tuple[MASWWindow, ...]

    @property
    def choice(self) -> Choice:
        return Choice(setting="masw.length", value=str(self.length), why=self.why)


def line_length(
    profile: Profile,
    preset: Preset,
    records: tuple[RecordOutcome, ...],
    run_folder: Path,
    workers: int,
    lengths: Sequence[int] = LADDER,
    stop: threading.Event | None = None,
) -> tuple[LineLength, dict[float, RidgeReading]]:
    """The line's window length among `lengths` (ladder: those up to half its receivers), and the
    readings of its windows' images, by xmid. Every length's windows are imaged from the run's
    preprocessed `records` into <run_folder>/TRIALS_FOLDER/<length>/ and read; at the xmids every
    length holds (the longest's, each length's nearest window there), the length read clean at
    the most is kept, the most consistent on a tie, then the shorter (choose_line_length).
    RunError where no length gives a window with a shot."""
    tried: dict[int, tuple[list[MASWWindow], dict[float, RidgeReading]]] = {}
    for length in ladder(lengths, len(profile.receivers)):
        at = at_length(preset, profile, length)
        windows = build_windows(profile, at.masw)
        if windows:
            folder = run_folder / TRIALS_FOLDER / f"{length}"
            tried[length] = (
                windows,
                read_images(at, profile, windows, records, run_folder, folder, workers, stop),
            )
    if not tried:
        raise RunError("No window length gives a window with a shot: check masw's distances.")
    positions = [window.xmid for window in tried[max(tried)][0]]
    compared = {
        length: [_nearest(readings, x) for x in positions]
        for length, (_, readings) in tried.items()
    }
    kept = choose_line_length(compared)
    clean = {length: sum(found) for length, found in line_verdicts(compared).items()}
    tied = sum(count == clean[kept] for count in clean.values()) > 1
    counts = ", ".join(f"{clean[length]} at {length}" for length in sorted(clean))
    why = (
        f"its images read clean at {clean[kept]} of the {len(positions)} xmids every length holds "
        f"({counts}){', the most consistent of those tied' if tied else ''}"
    )
    windows, readings = tried[kept]
    return LineLength(length=kept, why=why, windows=tuple(windows)), readings


def at_length(preset: Preset, profile: Profile, length: int) -> Preset:
    """`preset` with windows of `length` receivers; a passive line's segments sized to them
    (paco.qc.segments.sized_slicing: the slowest wave crossing the window ten times)."""
    changes: dict[str, object] = {"masw": {"length": length}}
    if isinstance(preset, PassivePreset):
        changes |= sized_slicing(length, profile, SegmentRules(), SignalLimits().vg_min)
    return resolve_preset(apply_overrides(preset, changes), profile)


def read_images(
    preset: Preset,
    profile: Profile,
    windows: list[MASWWindow],
    records: tuple[RecordOutcome, ...],
    run_folder: Path,
    folder: Path,
    workers: int,
    stop: threading.Event | None = None,
) -> dict[float, RidgeReading]:
    """`windows` imaged from the run's preprocessed `records` into `folder`, each image read
    (paco.qc.reading.read_ridge), by xmid; a window whose image failed reads no ridge."""
    folder.mkdir(parents=True, exist_ok=True)
    outcomes = process_windows(
        preset,
        windows,
        records,
        folder,
        workers,
        records_folder=run_folder / RECORDS_FOLDER,
        stop=stop,
    )
    passive = isinstance(preset, PassivePreset)
    readings: dict[float, RidgeReading] = {}
    for window, outcome in zip(windows, outcomes, strict=True):
        image = (
            from_dispersion_image(
                load_image(folder / outcome.folder),
                _traces(window, passive),
                *_geometry(window, profile),
            )
            if outcome.status == "succeeded"
            else None
        )
        readings[window.xmid] = read_ridge(image)
    return readings


def _nearest(readings: dict[float, RidgeReading], x: float) -> RidgeReading:
    """The reading of the window whose xmid is nearest `x` (m)."""
    xmids = np.fromiter(readings, dtype=np.float64)
    return readings[float(xmids[np.argmin(np.abs(xmids - x))])]


def _traces(window: MASWWindow, passive: bool) -> int:
    """The traces each of a window's images is made of: its receivers (the fewest a record gives
    it), less a passive window's first, its virtual shot's source."""
    count = (
        min(len(kept) for kept in window.record_receivers)
        if window.record_receivers
        else len(window.receiver_indices)
    )
    return max(1, count - 1 if passive else count)


def _geometry(window: MASWWindow, profile: Profile) -> tuple[float, float]:
    """A window's receiver spacing and span (m), which bound the wavelengths its image resolves."""
    x = np.array([profile.receivers[i].x for i in window.receiver_indices], dtype=np.float64)
    if x.size < 2:
        return 0.0, 0.0
    return float(np.median(np.abs(np.diff(x)))), float(abs(x[-1] - x[0]))

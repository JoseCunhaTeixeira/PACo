"""Each window's mode 0, as the original workflow picks it: every window whose image G2 did not
reject picked once by the tracker (sigpipe's pick_modes, the workflow's PICKING) and judged by G3
within the band G2 kept, no retry coming (what G3 asks stays flagged, said); the curve saved
unless G3 rejects it (the files PAC's picking page reads); then G4 over the line, on the curves
saved, each against its neighbours."""

import threading
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

from sigpipe.algorithms.measures.line import curve_series
from sigpipe.applications.line.folder import load_image, xmid_of
from sigpipe.applications.line.manifest import WindowOutcome
from sigpipe.applications.line.picking import load_mode_0, near_field, save_pick
from sigpipe.running.scheduling import start_worker
from sigpipe.running.stopping import finished
from sigpipe.running.tasks import check
from sigpipe.running.workers import one_thread_each

from paco.workflow.g3_curve import PICKING, judge_curve, unretried
from paco.workflow.g4_profile import ProfileThresholds, judge_profile
from paco.workflow.gates import GateResult
from paco.workflow.trials import CURVE, picked_mode_0

# G4's limits, the same for every line.
PROFILE = ProfileThresholds()


def pick_line(
    run_folder: Path,
    outcomes: Sequence[WindowOutcome],
    images: Mapping[str, GateResult],
    workers: int,
    *,
    passive: bool,
    stop: threading.Event | None = None,
) -> dict[str, tuple[GateResult, ...]]:
    """The windows of `outcomes` in run `run_folder` whose image G2 did not reject (`images`, G2's
    results by folder) each picked once (pick_window, on up to `workers` processes; `passive`: a
    passive line's, whose records hold no shot), then G4 over the line on the curves saved, the
    windows without one told for its coverage. G3's and G4's results by folder, G4's on the line
    last, as LINE."""
    units = [
        outcome.folder
        for outcome in outcomes
        if outcome.folder in images and images[outcome.folder].verdict != "reject"
    ]
    picked = each_window(
        run_folder,
        {
            unit: partial(
                pick_window, run_folder / unit, images[unit].kept.band_hz, passive=passive
            )
            for unit in units
        },
        workers,
        stop,
    )
    saved = [unit for unit in units if picked[unit].verdict != "reject"]
    curves = [curve_series(unit, xmid_of(unit), load_mode_0(run_folder / unit)) for unit in saved]
    without = [outcome.xmid_m for outcome in outcomes if outcome.folder not in saved]
    results: dict[str, tuple[GateResult, ...]] = {
        unit: (result,) for unit, result in picked.items()
    }
    for result in judge_profile(curves, PROFILE, without):
        results[result.unit] = (*results.get(result.unit, ()), result)
    return results


def pick_window(folder: Path, band_hz: tuple[float, float] | None, *, passive: bool) -> GateResult:
    """Mode 0 of the image in window folder `folder` picked by the tracker and judged by G3 within
    `band_hz` (G2's), no retry coming (unretried; a flag only a mute of the line fixes rejects);
    the curve saved there unless G3 rejects it."""
    image = load_image(folder)
    curve, points = picked_mode_0(image)
    nearest_offset_m = None if passive else near_field(folder)
    result = unretried(
        judge_curve(
            folder.name, image, curve, CURVE, band_hz, PICKING, nearest_offset_m, False, points
        )
    )
    if curve is not None and result.verdict != "reject":
        save_pick(folder, image, curve)
    return result


def each_window[T](
    run_folder: Path,
    tasks: Mapping[str, Callable[[], T]],
    workers: int,
    stop: threading.Event | None = None,
) -> dict[str, T]:
    """Each of `tasks` (a window's, by folder; picklable: a partial of a module's function) run on
    up to `workers` processes started in run `run_folder`, here for a single task. `stop`, once
    set, lets the running tasks end (seconds, each writing its window's files) and starts no
    other: Stopped raised. Their results by folder, in the tasks' order."""
    if workers <= 1 or len(tasks) <= 1:
        results: dict[str, T] = {}
        for unit, task in tasks.items():
            check(stop)
            results[unit] = task()
        return results
    one_thread_each()  # the workers are the cores the tasks take
    with ProcessPoolExecutor(
        max_workers=min(workers, len(tasks)), initializer=start_worker, initargs=(run_folder,)
    ) as executor:
        futures = {executor.submit(task): unit for unit, task in tasks.items()}
        done = {
            futures[future]: future.result()
            for future in finished(executor, futures, stop, kill=False)
        }
    return {unit: done[unit] for unit in tasks}

"""Each window's mode 0 as the assistant picks it, as PAC's Auto-pick picks: the tracker (sigpipe's
pick_modes, its picking's defaults) on the window's image, within a band where one is asked (its
columns outside not searched), the curve saved for PAC's picking page; no check rejects it."""

import threading
from collections.abc import Callable, Mapping
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from sigpipe.applications.line.folder import load_image
from sigpipe.applications.line.picking import load_curves, remove_pick, save_pick
from sigpipe.running.scheduling import start_worker
from sigpipe.running.stopping import finished
from sigpipe.running.tasks import check
from sigpipe.running.workers import one_thread_each

from paco.assistant.line import PICKING, picked_mode_0


def pick_window(folder: Path, band_hz: tuple[float, float] | None = None) -> bool:
    """Mode 0 of the image in window folder `folder` picked by the tracker (PICKING), within
    `band_hz` where given, and saved there in place of its curve of mode 0; where it picks none,
    that curve removed. Whether it picked one."""
    image = load_image(folder)
    picking = (
        PICKING
        if band_hz is None
        else PICKING.replace(min_frequency_hz=band_hz[0], max_frequency_hz=band_hz[1])
    )
    curve = picked_mode_0(image, picking)
    if curve is not None:
        save_pick(folder, image, curve)
    elif any(one.mode == 0 for one in load_curves(folder)):
        remove_pick(folder, image, 0)
    return curve is not None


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

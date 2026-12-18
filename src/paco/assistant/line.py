"""The usual rules of a line's windows, which the user is never asked unless they ask: the window
lengths the line offers (the ladder, up to half the line), the windows' farthest shot at the line's
reach, the images' band within the band G1 found usable in the records, each window's velocity
grid raised where its ridge peaks on the grid's edge, and mode 0 as the tracker picks it."""

import json
import threading
from collections.abc import Collection, Sequence
from pathlib import Path

import numpy as np
from sigpipe.algorithms.dispersion.picking.tracking.modes import pick_modes
from sigpipe.applications.line.folder import IMAGE_FILE, load_image, window_folder
from sigpipe.applications.line.manifest import RecordOutcome, WindowOutcome
from sigpipe.applications.line.processing import LineProcessing
from sigpipe.applications.line.runner import process_windows
from sigpipe.objects.acquisition.profile import Profile
from sigpipe.objects.acquisition.window import Exclusions, Window
from sigpipe.objects.dispersion.dispersion import DispersionCurve, DispersionImage
from sigpipe.objects.dispersion.picking import Picking
from sigpipe.objects.measures.limits import ImageLimits
from sigpipe.objects.measures.report import ImageReport, report_path
from sigpipe.pipelines.steps.dispersion import DispersionPhaseShift

from paco.assistant.choices import choices
from paco.assistant.settings import applied

# The times a window's image is made again with the velocity grid it asks.
GRID_FIX_COUNT = 2
# A grid edge the ridge peaks on is moved by this factor: the lowest velocity divided, the
# highest multiplied.
GRID_WIDENING = 1.5
# How an image is measured, PAC's alike (sigpipe's): its edges' share of its coherent
# frequencies, the floor under which its peaks are artifacts.
IMAGE = ImageLimits()
# The tracker's settings: sigpipe's, as PAC's Auto-pick picks.
PICKING = Picking()
MIN_DISTANCE_SETTING = "windowing.min_distance_m"
MAX_DISTANCE_SETTING = "windowing.max_distance_m"
MIN_FREQUENCY_SETTING = "DispersionPhaseShift.min_frequency_hz"
MAX_FREQUENCY_SETTING = "DispersionPhaseShift.max_frequency_hz"
MIN_VELOCITY_SETTING = "DispersionPhaseShift.min_velocity_m_per_s"
MAX_VELOCITY_SETTING = "DispersionPhaseShift.max_velocity_m_per_s"
# The velocity grid's edges, which raise_grids moves unless the user gave them.
GRID_EDGES = frozenset({MIN_VELOCITY_SETTING, MAX_VELOCITY_SETTING})


def ladder(line_receiver_count: int) -> tuple[int, ...]:
    """The window lengths of the choices (window_receiver_counts) a line of `line_receiver_count`
    receivers offers, shortest first: those up to half its receivers, longer ones losing the
    lateral detail the line was shot for; a line too short for any, the shortest that fits it,
    else the whole line."""
    counts = choices().window_receiver_counts
    fits = [count for count in counts if count <= line_receiver_count]
    half = tuple(count for count in fits if count <= line_receiver_count // 2)
    return half or tuple(fits[:1]) or (line_receiver_count,)


def trial_indices(window_count: int, trial_count: int) -> list[int]:
    """`trial_count` windows of `window_count` spread evenly along the whole line, its ends
    included (a stretch of the line where no window is shown is a stretch nobody saw)."""
    if window_count <= 0:
        return []
    positions = np.linspace(0, window_count - 1, trial_count).round().astype(int)
    return [int(index) for index in np.unique(positions)]


def cap_band(
    dispersion: DispersionPhaseShift,
    usable_bands_hz: Sequence[tuple[float, float] | None],
    nyquist_frequency_hz: float,
    given: Collection[str] = (),
) -> tuple[dict[str, float | None], tuple[str, ...]]:
    """The images' band within the records' median usable band (G1's) and below Nyquist: the
    settings that cap `dispersion`'s (none when it fits), and notes. The median, not the worst
    record: one record's narrow band would narrow the whole line's. Never widened, except where,
    cut, it would be empty (the band the line starts from, start_of: the choices', wholly below or
    above the usable band): its top up to the usable band's, or, its bottom over that, its bottom
    down to the usable band's; an edge the user gave (`given`, the settings' names) stays as given,
    said."""
    known = [band for band in usable_bands_hz if band is not None]
    low_hz = float(np.median([band[0] for band in known])) if known else 0.0
    high_hz = min(
        float(np.median([band[1] for band in known])) if known else nyquist_frequency_hz,
        nyquist_frequency_hz,
    )
    if high_hz <= low_hz:
        return {}, (
            f"The records' median usable band is empty ({low_hz:.1f} to {high_hz:.1f} Hz): the "
            "band stays uncut.",
        )
    usable = f"{low_hz:.1f}-{high_hz:.1f} Hz"
    start_low_hz, start_high_hz = dispersion.min_frequency_hz, dispersion.max_frequency_hz
    settings: dict[str, float | None] = {}
    notes: list[str] = []
    for setting, value_hz, outside in (
        (MAX_FREQUENCY_SETTING, start_high_hz, start_high_hz > high_hz),
        (MIN_FREQUENCY_SETTING, start_low_hz, start_low_hz < low_hz),
    ):
        if setting in given and outside:
            notes.append(
                f"{setting} {value_hz:g} Hz, as given, lies outside the records' median usable "
                f"band ({usable}): kept as given."
            )
    if start_high_hz > high_hz and MAX_FREQUENCY_SETTING not in given:
        settings[MAX_FREQUENCY_SETTING] = round(high_hz, 1)
        notes.append(
            f"{MAX_FREQUENCY_SETTING} {start_high_hz:g} Hz is above the records' median usable "
            f"band (up to {high_hz:.1f} Hz): set to {high_hz:.1f}."
        )
    if start_low_hz < low_hz and MIN_FREQUENCY_SETTING not in given:
        settings[MIN_FREQUENCY_SETTING] = round(low_hz, 1)
        notes.append(
            f"{MIN_FREQUENCY_SETTING} {start_low_hz:g} Hz is below the records' median usable "
            f"band (from {low_hz:.1f} Hz): set to {low_hz:.1f}."
        )
    capped_high_hz = settings.get(MAX_FREQUENCY_SETTING, start_high_hz)
    capped_low_hz = settings.get(MIN_FREQUENCY_SETTING, start_low_hz)
    assert capped_high_hz is not None and capped_low_hz is not None  # a band's edges
    if capped_high_hz <= capped_low_hz:
        # Cut, the band would be empty. The one case it is widened: its top up to the usable
        # band's, or, its bottom over that (the band set wholly above it), its bottom down to it.
        if MAX_FREQUENCY_SETTING not in given and capped_low_hz < high_hz:
            settings[MAX_FREQUENCY_SETTING] = round(high_hz, 1)
            notes.append(
                f"{MAX_FREQUENCY_SETTING} {start_high_hz:g} Hz lies below the records' median "
                f"usable band ({usable}): set to {high_hz:.1f}."
            )
        elif MIN_FREQUENCY_SETTING not in given and capped_low_hz >= high_hz:
            settings[MIN_FREQUENCY_SETTING] = round(low_hz, 1)
            notes.append(
                f"{MIN_FREQUENCY_SETTING} {start_low_hz:g} Hz lies above the records' median "
                f"usable band ({usable}): set to {low_hz:.1f}."
            )
    return settings, tuple(notes)


def far_limit(
    given: Collection[str], reach_m: float | None, reach_snr_db: float
) -> tuple[dict[str, float | None], tuple[str, ...]]:
    """The windows' farthest shot at the line's reach (`reach_m`), unless the user gave one: a
    window stacks no shot whose traces there are mostly noise. Settings and notes."""
    if reach_m is None or MAX_DISTANCE_SETTING in given:
        return {}, ()
    return {MAX_DISTANCE_SETTING: reach_m}, (
        f"{MAX_DISTANCE_SETTING} {reach_m:g} m: beyond it from the shot, the traces' median SNR "
        f"falls under {reach_snr_db:g} dB (G1), so the windows stack no farther shot.",
    )


def picked_mode_0(image: DispersionImage, picking: Picking = PICKING) -> DispersionCurve | None:
    """Mode 0 as the tracker picks it on `image` (`picking`), resampled over wavelength; None
    where it picks none."""
    curves = pick_modes(image, picking)
    return None if curves is None else curves.curves[0]


def grid_asked(
    image: DispersionImage, report: ImageReport, limits: ImageLimits = IMAGE
) -> dict[str, float]:
    """The velocity grid `image` asks, from its `report` (sigpipe's): where more than `limits`'
    max_edge_column_fraction of its coherent frequencies peak on the grid's lowest velocity, the
    lowest divided by GRID_WIDENING, never under the floor (min_velocity_floor_m_per_s), and at
    the floor where the grid starts under it (its peaks there are artifacts); on its highest, the
    highest multiplied by GRID_WIDENING. None asked of an image with no coherent frequency, nor of
    one starting at the floor already."""
    coherent_count = int(report.coherent_columns.sum())
    if coherent_count == 0:
        return {}
    floor_m_per_s = limits.min_velocity_floor_m_per_s
    lowest_m_per_s = float(image.velocities_m_per_s.min())
    highest_m_per_s = float(image.velocities_m_per_s.max())
    artifact = lowest_m_per_s < floor_m_per_s
    lower_m_per_s = (
        floor_m_per_s if artifact else max(floor_m_per_s, round(lowest_m_per_s / GRID_WIDENING, 1))
    )
    at_floor = not artifact and lower_m_per_s >= round(lowest_m_per_s, 1)
    asked: dict[str, float] = {}
    low_fraction = (report.low_edge_column_count or 0) / coherent_count
    if low_fraction > limits.max_edge_column_fraction and not at_floor:
        asked[MIN_VELOCITY_SETTING] = lower_m_per_s
    high_fraction = (report.high_edge_column_count or 0) / coherent_count
    if high_fraction > limits.max_edge_column_fraction:
        asked[MAX_VELOCITY_SETTING] = round(highest_m_per_s * GRID_WIDENING, 1)
    return asked


def raise_grids(
    processing: LineProcessing,
    profile: Profile,
    windows: Sequence[Window],
    outcomes: tuple[WindowOutcome, ...],
    records: tuple[RecordOutcome, ...],
    records_folder: Path,
    folder: Path,
    workers: int,
    exclusions: Exclusions | None,
    stop: threading.Event | None,
    given: Collection[str] = (),
) -> tuple[LineProcessing, tuple[WindowOutcome, ...]]:
    """The images of `windows` in `folder` (their `outcomes`, made with `processing` from the
    processed records of `records_folder`) whose ridge peaks on the velocity grid's edge, made
    again with the grid they ask (grid_asked; GRID_FIX_COUNT times at most), an edge the user gave
    (`given`, the settings' names) never moved: a grid too narrow for the ground is no fault of
    the window. `processing` with each such window's own steps (window_steps), and every window's
    outcome, in the line's order."""
    by_folder = {window_folder(window.xmid_m): window for window in windows}
    current = {outcome.folder: outcome for outcome in outcomes}
    changes: dict[str, dict[str, float | None]] = {}
    for _ in range(GRID_FIX_COUNT):
        groups: dict[str, tuple[dict[str, float | None], list[Window]]] = {}
        for name, outcome in current.items():
            if outcome.status != "succeeded":
                continue
            unit = folder / name
            report = ImageReport.load(report_path(unit / IMAGE_FILE))
            asked: dict[str, float | None] = {
                setting: value
                for setting, value in grid_asked(load_image(unit), report).items()
                if setting not in given
            }
            if asked:
                changes[name] = changes.get(name, {}) | asked
                key = json.dumps(changes[name], sort_keys=True)
                groups.setdefault(key, (changes[name], []))[1].append(by_folder[name])
        if not groups:
            break
        for settings, group in groups.values():
            again = applied(processing, settings)
            for outcome in process_windows(
                again,
                profile,
                group,
                records,
                folder,
                workers,
                records_folder=records_folder,
                exclusions=exclusions,
                stop=stop,
            ):
                current[outcome.folder] = outcome
    window_steps = {
        name: applied(processing, settings).windows for name, settings in changes.items()
    }
    return (
        processing.replace(window_steps={**processing.window_steps, **window_steps}),
        tuple(sorted(current.values(), key=lambda outcome: outcome.xmid_m)),
    )

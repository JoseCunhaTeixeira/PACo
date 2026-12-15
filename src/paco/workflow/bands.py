"""Each window's band and the line's velocity grid (step 5's design). A window's band: the band
the data it images keep usable, as sigpipe measured them, within the preset's: an active
window's, the band most of the records it stacks keep (the median of their edges: one noisy
record does not cut it); a passive or passive-active window's, the band its stacked correlations
keep, measured from their virtual source on its image at the line's length. The line's grid: its
top doubled from the preset's while the mode 0 of a window of any length the line tries lies near
it, as the window's image reads it (not a fast event the picks label mode 0), every length imaged
again: the line's length chosen on images made with it. A band's end or a grid the user gave is
every window's."""

import threading
from collections.abc import Collection, Mapping
from pathlib import Path

import numpy as np
from sigpipe.algorithms.dispersion.resolution import told_from_infinite
from sigpipe.algorithms.records.spectra import common_band
from sigpipe.applications.line.folder import (
    IMAGE_FILE,
    RECORDS_FOLDER,
    STREAM_FILE,
    held_windows,
    record_folder,
    window_folder,
    window_stacks,
)
from sigpipe.applications.line.manifest import RecordOutcome
from sigpipe.applications.line.picking import automatic_picks
from sigpipe.applications.line.processing import LineProcessing, ProcessingMode
from sigpipe.objects.acquisition.profile import Profile
from sigpipe.objects.acquisition.window import Exclusions, Window
from sigpipe.objects.measures.report import SignalReport, report_path, reported
from sigpipe.pipelines.steps.dispersion import DispersionPhaseShift
from sigpipe.running.tasks import ProgressCallback

from paco.presets import preset
from paco.workflow.reading import RidgeReading, lies_on_mode_0
from paco.workflow.record import TRIALS_FOLDER, Choice
from paco.workflow.windows import LineLength, line_length, with_step

# The settings of a window's band, its lowest and highest frequencies: one given, kept.
BAND_SETTINGS = ("DispersionPhaseShift.min_frequency_hz", "DispersionPhaseShift.max_frequency_hz")
# The settings of the line's velocity grid: one given, the grid is the user's, kept.
GRID_SETTINGS = (
    "DispersionPhaseShift.min_velocity_m_per_s",
    "DispersionPhaseShift.max_velocity_m_per_s",
    "DispersionPhaseShift.velocity_count",
)
# The line's grid: its top doubled from the preset's while a window's mode 0 lies within
# NEAR_TOP_FRACTION of it where the window tells that velocity from an infinite one, up to
# MAX_TOP_M_PER_S. On the library's check line 061 the preset's 1000 m/s cut the windows within
# their error bars to 0.79 (1.00 at 2000 m/s; step 5's probes). Every length is checked: on 026
# the longest windows' mode 0 stopped at 495 m/s (25 and 33 receivers), those of 13 to 21
# receivers at the top. An image costs 1.4 times as much at 2000 m/s.
NEAR_TOP_FRACTION = 0.95
MAX_TOP_M_PER_S = 4_000.0


# A passive-active window's band is its stacks', not its shots' common band: held to the latter,
# the library's line 027 lost picks within their error bars (covering 0.62 to 0.44 of the source's
# band). Within the preset's: on ge_passive_p1, sampled at 500 Hz, the stacks' bands reached
# 250 Hz, a window's mode 0 picked at 132 to 211 Hz (step 5's probes). An active window's band is
# the one most of its records keep, not the one they all keep: on ge_active_p1, 21 of 97 records
# keep nothing under 10 to 17 Hz (the median record from 0 Hz), and every window, stacking 30 to
# 46 of them, lost mode 0's low-frequency lobe (step 10's blind run).
def window_band(
    window: Window, mode: ProcessingMode, run_folder: Path, imaged_folder: Path
) -> tuple[float, float] | None:
    """The band `window` keeps usable (Hz): an active window's, the one most of the records it
    stacks keep (the median of their low edges to the median of their high ones), as the run's
    records' reports say; another's, the one its stacked correlations all keep, as imaged in
    `imaged_folder` (the line's length's trial: <imaged_folder>/xmid_<x>/); None where they say
    none."""
    if mode == ProcessingMode.ACTIVE:
        records = [
            record_folder(run_folder / RECORDS_FOLDER, name) / STREAM_FILE
            for name in window.records
        ]
        bands_hz = _usable_bands(records)
        if not bands_hz:
            return None
        low_hz, high_hz = (float(edge_hz) for edge_hz in np.median(bands_hz, axis=0))
        return (low_hz, high_hz) if low_hz < high_hz else None
    return common_band(_usable_bands(window_stacks(imaged_folder / window_folder(window.xmid_m))))


def _usable_bands(units: Collection[Path]) -> list[tuple[float, float]]:
    """The usable bands (Hz) the reports of `units` say, those measured with none left out."""
    return [
        band_hz
        for unit in units
        if reported(unit)
        and (band_hz := SignalReport.load(report_path(unit)).usable_band_hz) is not None
    ]


def banded(
    imaging: DispersionPhaseShift,
    band_hz: tuple[float, float] | None,
    mode: ProcessingMode,
    given: Collection[str] = (),
) -> tuple[DispersionPhaseShift, tuple[Choice, ...]]:
    """`imaging` over `band_hz`, the band a window keeps usable (window_band), within its own (the
    line's: the workflow narrows it, never widens it), and the choices made; as it is where the
    band is not known or they share none. An end the user gave (`given`, their settings' names:
    DispersionPhaseShift.min_frequency_hz, max_frequency_hz) stays `imaging`'s, no choice made
    for it."""
    measured = "its shots" if mode == ProcessingMode.ACTIVE else "its stacked correlations"
    line_hz = (imaging.min_frequency_hz, imaging.max_frequency_hz)
    within_hz = None if band_hz is None else common_band([band_hz, line_hz])
    if within_hz is None:
        why = (
            f"the preset's, as no usable band is known for {measured}"
            if band_hz is None
            else f"the preset's, as the usable band of {measured} lies outside it"
        )
        low_hz, high_hz = line_hz
    else:
        kept = (
            "most of its shots keep" if mode == ProcessingMode.ACTIVE else f"common to {measured}"
        )
        why = f"the usable band {kept}, within the preset's"
        low_hz, high_hz = within_hz
    low_given, high_given = (setting in given for setting in BAND_SETTINGS)
    low_hz = line_hz[0] if low_given else low_hz
    high_hz = line_hz[1] if high_given else high_hz
    ends = zip(BAND_SETTINGS, (low_hz, high_hz), (low_given, high_given), strict=True)
    return imaging.replace(min_frequency_hz=low_hz, max_frequency_hz=high_hz), tuple(
        Choice(setting=setting, value=f"{end_hz:.3g}", why=why)
        for setting, end_hz, end_given in ends
        if not end_given
    )


def line_grid(
    processing: LineProcessing,
    profile: Profile,
    records: tuple[RecordOutcome, ...],
    run_folder: Path,
    workers: int,
    exclusions: Exclusions | None = None,
    stop: threading.Event | None = None,
    given: Collection[str] = (),
    on_tried: ProgressCallback | None = None,
) -> tuple[LineProcessing, Choice | None, LineLength, dict[float, RidgeReading]]:
    """`processing` with the line's velocity grid, the choice made (None without an image), and the
    line's window length chosen on images made with it (line_length, from the run's preprocessed
    `records`: its choice and the chosen length's readings): the grid's top doubled from the
    preset's (its step kept), every length imaged again, while the mode 0 sigpipe's automatic picks
    find at a window of a length tried lies within NEAR_TOP_FRACTION of it at a wavelength under
    the window's length (where the window tells it from an infinite velocity) and on the slowest
    ridge the window's image reads (_near_top), up to MAX_TOP_M_PER_S. A grid the user gave
    (`given`, their settings' names: one of GRID_SETTINGS) is kept, no choice made; their length and
    segments too (line_length). `on_tried` is told the lengths tried as line_length tells them, from
    none again each time they are imaged again. RunError where line_length raises it."""
    imaging = processing.windows.first(DispersionPhaseShift)
    while True:
        chosen, every_reading = line_length(
            profile,
            processing,
            records,
            run_folder,
            workers,
            exclusions=exclusions,
            stop=stop,
            given=given,
            on_tried=on_tried,
        )
        readings = every_reading[chosen.window_receiver_count]
        if imaging is None or any(setting in given for setting in GRID_SETTINGS):
            return processing, None, chosen, readings
        top_m_per_s = imaging.max_velocity_m_per_s
        near = _near_top(run_folder / TRIALS_FOLDER, NEAR_TOP_FRACTION * top_m_per_s, every_reading)
        if not near or 2 * top_m_per_s > MAX_TOP_M_PER_S:
            break
        imaging = _widened(imaging)
        processing = processing.replace(windows=with_step(processing.windows, imaging))
    near_fraction = f"{NEAR_TOP_FRACTION:.0%} of it"
    resolved = "at wavelengths under the window's length"
    preset_imaging = preset(processing.mode).windows.first(DispersionPhaseShift)
    preset_top_m_per_s = None if preset_imaging is None else preset_imaging.max_velocity_m_per_s
    if near:
        lengths = ", ".join(f"{count}" for count in sorted(near))
        why = (
            f"the highest allowed: mode 0 still reaches {near_fraction} at "
            f"{sum(near.values())} windows ({lengths} receivers)"
        )
    elif preset_top_m_per_s is not None and top_m_per_s > preset_top_m_per_s:
        why = (
            f"doubled from the preset's {preset_top_m_per_s:g} m/s until mode 0 stayed under "
            f"{near_fraction} at every window tried, {resolved}"
        )
    else:
        why = (
            f"the preset's, as mode 0 stays under {near_fraction} at every window tried, {resolved}"
        )
    return processing, _top_choice(f"{top_m_per_s:g}", why), chosen, readings


# A curve the automatic picks label mode 0 may lie on a fast event: on ge_active_p1, at 33 to 47
# receivers, whole curves at 1,700 to 2,900 m/s (42 to 88 Hz) where mode 0 lies near 240 m/s took
# the grid to 4000 m/s, and one window's final mode 0 lay on the event (step 10's blind run). Mode 0
# reaches the top where its window cannot tell it from an infinite velocity: on ge_active_p1 at
# 1000 m/s, at 7 to 14 Hz only (wavelengths of 70 to 140 m, past every window's aperture), which
# took the grid to 2000 m/s, where the fast event took mode 0's label at the line's first six
# windows of 47 receivers; on the library's 026 and 124 (their picks at 995 and 991 m/s), whose
# windows within their error bars stay as many at 1000 m/s (step 10).
def _near_top(
    trials: Path, limit_m_per_s: float, readings: Mapping[int, Mapping[float, RidgeReading]]
) -> dict[int, int]:
    """The windows of each length imaged in `trials` (<receiver count>/xmid_<x>/) whose mode 0
    (sigpipe's automatic picks, a length's windows labelled together) reaches `limit_m_per_s`
    where the window tells that velocity from an infinite one (its wavelength under the window's
    aperture: told_from_infinite) and where it lies on the slowest ridge the window's image reads
    (`readings`, each length's by xmid: lies_on_mode_0), by receiver count; lengths with none
    left out."""
    near: dict[int, int] = {}
    for length in trials.iterdir():
        read = {
            window_folder(xmid_m): reading
            for xmid_m, reading in readings.get(int(length.name), {}).items()
        }
        imaged = [
            length / name for name in held_windows(length) if (length / name / IMAGE_FILE).exists()
        ]
        count = sum(
            any(
                bool(
                    np.any(
                        (curve.velocities_m_per_s >= limit_m_per_s)
                        & told_from_infinite(
                            curve.frequencies_hz, curve.velocities_m_per_s, curve.acquisition
                        )
                    )
                )
                and (name not in read or lies_on_mode_0(curve.velocities_m_per_s, read[name]))
                for curve in curves
            )
            for name, (_, curves) in (automatic_picks(imaged) if imaged else {}).items()
        )
        if count:
            near[int(length.name)] = count
    return near


def _widened(imaging: DispersionPhaseShift) -> DispersionPhaseShift:
    """`imaging` up to twice its top velocity, its velocity step kept."""
    low, high = imaging.min_velocity_m_per_s, imaging.max_velocity_m_per_s
    step = (high - low) / (imaging.velocity_count - 1)
    top = 2 * high
    return imaging.replace(max_velocity_m_per_s=top, velocity_count=round((top - low) / step) + 1)


def _top_choice(value: str, why: str) -> Choice:
    return Choice(setting="DispersionPhaseShift.max_velocity_m_per_s", value=value, why=why)

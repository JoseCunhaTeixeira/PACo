"""Each window's band and the line's velocity grid (step 5's design). A window's band: the band
the data it images keep usable, as sigpipe measured them, within the preset's: an active
window's, the band every record it stacks keeps (records_band); a passive or passive-active
window's, the band its stacked correlations keep, measured from their virtual source on its image
at the line's length. The line's grid: its top doubled from the preset's while the mode 0 of a
window of any length the line tries lies near it, every length imaged again: the line's length
chosen on images made with it. A band's end or a grid the user gave is every window's."""

import threading
from collections.abc import Collection
from pathlib import Path

from sigpipe.algorithms.records.spectra import common_band
from sigpipe.applications.line.folder import (
    IMAGE_FILE,
    RECORDS_FOLDER,
    held_windows,
    window_folder,
    window_stacks,
)
from sigpipe.applications.line.manifest import RecordOutcome
from sigpipe.applications.line.measuring import records_band
from sigpipe.applications.line.picking import automatic_picks
from sigpipe.applications.line.processing import LineProcessing, ProcessingMode
from sigpipe.objects.acquisition.profile import Profile
from sigpipe.objects.acquisition.window import Exclusions, Window
from sigpipe.objects.measures.report import SignalReport, report_path, reported
from sigpipe.pipelines.steps.dispersion import DispersionPhaseShift
from sigpipe.running.tasks import ProgressCallback

from paco.presets import preset
from paco.workflow.reading import RidgeReading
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
# NEAR_TOP_FRACTION of it, up to MAX_TOP_M_PER_S. On the library's tuning lines the preset's
# 1000 m/s held mode 0 under it on 026 and 124 (their picks at 995 and 991 m/s), freed at
# 2000 m/s; on its check line 061 it cut the windows within their error bars to 0.79 (1.00 at
# 2000 m/s), where a ridge near 1953 m/s, not clipped (2023 m/s at 3000 and 4000), takes the grid
# to 4000 (0.94). Every length is checked: on 026 the longest windows' mode 0 stopped at 495 m/s
# (25 and 33 receivers), those of 13 to 21 receivers at the top. An image costs 1.4 times as much
# at 2000 m/s (step 5's probes).
NEAR_TOP_FRACTION = 0.95
MAX_TOP_M_PER_S = 4_000.0


# A passive-active window's band is its stacks', not its shots' common band: held to the latter,
# the library's line 027 lost picks within their error bars (covering 0.62 to 0.44 of the source's
# band). Within the preset's: on ge_passive_p1, sampled at 500 Hz, the stacks' bands reached
# 250 Hz, a window's mode 0 picked at 132 to 211 Hz (step 5's probes).
def window_band(
    window: Window, mode: ProcessingMode, run_folder: Path, imaged_folder: Path
) -> tuple[float, float] | None:
    """The band `window` keeps usable (Hz): an active window's, every record it stacks keeps, as
    the run's records' reports say; another's, its stacked correlations' as imaged in
    `imaged_folder` (the line's length's trial: <imaged_folder>/xmid_<x>/); None where they say
    none."""
    if mode == ProcessingMode.ACTIVE:
        return records_band(window, run_folder / RECORDS_FOLDER)
    stacks = window_stacks(imaged_folder / window_folder(window.xmid_m))
    bands_hz = [
        band_hz
        for stack in stacks
        if reported(stack)
        and (band_hz := SignalReport.load(report_path(stack)).usable_band_hz) is not None
    ]
    return common_band(bands_hz)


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
        why = f"the usable band common to {measured}, within the preset's"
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
    """`processing` with the line's velocity grid, the choice made (None without an image), and
    the line's window length chosen on images made with it (line_length, from the run's
    preprocessed `records`: its choice and the chosen length's readings): the grid's top doubled
    from the preset's (its step kept), every length imaged again, while the mode 0 sigpipe's
    automatic picks find at a window of a length tried lies within NEAR_TOP_FRACTION of it, up to
    MAX_TOP_M_PER_S. A grid the user gave (`given`, their settings' names: one of GRID_SETTINGS)
    is kept, no choice made; their length and segments too (line_length). `on_tried` is told the
    lengths tried as line_length tells them, from none again each time they are imaged again.
    RunError where line_length raises it."""
    imaging = processing.windows.first(DispersionPhaseShift)
    while True:
        chosen, readings = line_length(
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
        if imaging is None or any(setting in given for setting in GRID_SETTINGS):
            return processing, None, chosen, readings
        top_m_per_s = imaging.max_velocity_m_per_s
        near = _near_top(run_folder / TRIALS_FOLDER, NEAR_TOP_FRACTION * top_m_per_s)
        if not near or 2 * top_m_per_s > MAX_TOP_M_PER_S:
            break
        imaging = _widened(imaging)
        processing = processing.replace(windows=with_step(processing.windows, imaging))
    near_fraction = f"{NEAR_TOP_FRACTION:.0%} of it"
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
            f"{near_fraction} at every window tried"
        )
    else:
        why = f"the preset's, as mode 0 stays under {near_fraction} at every window tried"
    return processing, _top_choice(f"{top_m_per_s:g}", why), chosen, readings


def _near_top(trials: Path, limit_m_per_s: float) -> dict[int, int]:
    """The windows of each length imaged in `trials` (<receiver count>/xmid_<x>/) whose mode 0
    (sigpipe's automatic picks, a length's windows labelled together) reaches `limit_m_per_s`, by
    receiver count; lengths with none left out."""
    near: dict[int, int] = {}
    for length in trials.iterdir():
        imaged = [
            length / name for name in held_windows(length) if (length / name / IMAGE_FILE).exists()
        ]
        count = sum(
            any(float(curve.velocities_m_per_s.max()) >= limit_m_per_s for curve in curves)
            for _, curves in (automatic_picks(imaged) if imaged else {}).values()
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

"""The line's trials, before its windows are made: one window length for the whole line, the one at
which most trial windows give a curve G3 passes, on a tie the shortest (a longer window mixes the
ground's dispersions); trial windows spread along the whole line, imaged with sigpipe's
process_windows into the run's TRIALS_FOLDER, made again with the velocity grid G2 asks, picked by
the tracker and judged by G3; the images' band within the band G1 found usable in the records; the
windows' farthest shot at the line's reach."""

import json
import shutil
import threading
from collections.abc import Callable, Collection, Mapping, Sequence
from pathlib import Path

import numpy as np
from sigpipe.algorithms.acquisition.windowing import build_windows
from sigpipe.algorithms.dispersion.picking.tracking.modes import pick_modes
from sigpipe.applications.line.folder import (
    IMAGE_FILE,
    RECORDS_FOLDER,
    RunError,
    load_image,
    window_folder,
)
from sigpipe.applications.line.manifest import RecordOutcome, WindowOutcome
from sigpipe.applications.line.picking import near_field
from sigpipe.applications.line.processing import LineProcessing, ProcessingMode
from sigpipe.applications.line.runner import process_windows
from sigpipe.objects.acquisition.profile import Profile
from sigpipe.objects.acquisition.window import Exclusions, Window
from sigpipe.objects.dispersion.dispersion import DispersionCurve, DispersionImage
from sigpipe.objects.measures.report import ImageReport, report_path
from sigpipe.objects.model import Model
from sigpipe.pipelines.steps.dispersion import DispersionPhaseShift

from paco.workflow.g2_image import ImageThresholds, judge_image
from paco.workflow.g3_curve import PICKING, CurveThresholds, judge_curve
from paco.workflow.gates import GateResult, Override
from paco.workflow.record import TRIALS_FOLDER, Choice, TriedLength
from paco.workflow.settings import applied

# The window lengths tried, in receivers, shortest first: those shorter than the line.
WINDOW_RECEIVER_COUNTS = (5, 7, 9, 11, 13, 15, 17, 21, 25, 33, 41, 47)
# The sample windows every trial is made on (each length of the ladder, each mute of the mute
# trial, each change of the line loop, each f-k selection of a passive line's segments), spread
# evenly along the whole line, its ends included: enough that the fraction passing G3 is the
# line's.
TRIAL_COUNT = 27
# The times a trial image is made again with the velocity grid G2 asks.
GRID_FIX_COUNT = 2
# Two lengths whose trial windows pass G3 in fractions this close are tied.
FRACTION_MARGIN = 1e-9
# The gates' limits, the same for every line.
IMAGE = ImageThresholds()
CURVE = CurveThresholds()
WINDOW_RECEIVER_COUNT_SETTING = "windowing.receiver_count"
MAX_DISTANCE_SETTING = "windowing.max_distance_m"
MIN_FREQUENCY_SETTING = "DispersionPhaseShift.min_frequency_hz"
MAX_FREQUENCY_SETTING = "DispersionPhaseShift.max_frequency_hz"


class TriedWindows(Model):
    """What trial windows gave: their folders, G3's verdict on each ("failed": no image), the flags
    it raised (most frequent first), and over the curves it passed, the median shortest and longest
    wavelengths (m), the median band (Hz) and the median uncertainty."""

    windows: tuple[str, ...]
    verdicts: tuple[str, ...]
    flags: tuple[str, ...]
    wavelength_band_m: tuple[float, float] | None
    uncertainty: float | None
    band_hz: tuple[float, float] | None

    @property
    def passed_count(self) -> int:
        return self.verdicts.count("pass")


class LengthChoice(Model):
    """The window length kept for the whole line, the lengths tried, shortest first, and the
    choice in words."""

    window_receiver_count: int
    tried: tuple[TriedLength, ...]
    choice: Choice


def ladder(line_receiver_count: int) -> tuple[int, ...]:
    """The window lengths of WINDOW_RECEIVER_COUNTS a line of `line_receiver_count` receivers
    tries, shortest first: those shorter than the line; a line no longer than the shortest, the
    whole line (sigpipe's windowing refuses a window too short to image)."""
    shorter = tuple(count for count in WINDOW_RECEIVER_COUNTS if count < line_receiver_count)
    return shorter or (line_receiver_count,)


def choose_length(
    processing: LineProcessing,
    profile: Profile,
    records: tuple[RecordOutcome, ...],
    run_folder: Path,
    workers: int,
    *,
    given_count: int | None = None,
    exclusions: Exclusions | None = None,
    slicing: Callable[[int], Mapping[str, object]] | None = None,
    stop: threading.Event | None = None,
) -> LengthChoice:
    """The window length for the whole line, from trial windows spread along it: every length of
    the ladder tried, the one whose trial windows G3 passes most kept, on a tie the shortest; or
    `given_count`, a length the user gave, kept as it is with its trial windows' result. `slicing`:
    a passive line's segments for each length, as long as its windows ask. The trial windows go to
    <run_folder>/TRIALS_FOLDER/<receivers>/, on the run's records. RunError when no length has a
    window."""
    counts = (given_count,) if given_count is not None else ladder(len(profile.receivers))
    results = [
        result
        for count in counts
        if (
            result := _try_length(
                processing,
                profile,
                records,
                run_folder,
                workers,
                count,
                exclusions,
                slicing(count) if slicing is not None else {},
                stop,
            )
        )
        is not None
    ]
    if not results:
        raise RunError(
            f"No window of {given_count} receivers has a shot: check the windowing's receiver "
            "count and distances."
            if given_count is not None
            else "No window length gives a window with a shot: check the windowing's distances."
        )
    tried = tuple(one for one, _ in results)
    if given_count is not None:
        kept, why = tried[0], "as given"
    else:
        kept, tie = kept_length(tried)
        why = "the most trial windows G3 passed" + (", the shortest of those tied" if tie else "")
    said = ", ".join(_said(one, windows) for one, windows in results)
    return LengthChoice(
        window_receiver_count=kept.window_receiver_count,
        tried=tried,
        choice=Choice(
            setting=WINDOW_RECEIVER_COUNT_SETTING,
            value=f"{kept.window_receiver_count}",
            why=f"for the whole line, {why}: trial windows G3 passed {said}",
        ),
    )


def kept_length(tried: Sequence[TriedLength]) -> tuple[TriedLength, bool]:
    """The length whose trial windows G3 passes in the largest fraction, the shortest of those
    tied, and whether others tied with it."""

    def fraction(one: TriedLength) -> float:
        return sum(one.passed) / len(one.windows) if one.windows else 0.0

    best = max(fraction(one) for one in tried)
    tied = sorted(
        (one for one in tried if best - fraction(one) <= FRACTION_MARGIN),
        key=lambda one: one.window_receiver_count,
    )
    return tied[0], len(tied) > 1


def _said(tried: TriedLength, windows: TriedWindows) -> str:
    """A length in the choice's words: "25/27 at 5 (picks 4%)"."""
    picks = f" (picks {windows.uncertainty:.0%})" if windows.uncertainty is not None else ""
    return f"{sum(tried.passed)}/{len(tried.windows)} at {tried.window_receiver_count}{picks}"


def _try_length(
    processing: LineProcessing,
    profile: Profile,
    records: tuple[RecordOutcome, ...],
    run_folder: Path,
    workers: int,
    count: int,
    exclusions: Exclusions | None,
    slicing: Mapping[str, object],
    stop: threading.Event | None,
) -> tuple[TriedLength, TriedWindows] | None:
    """The trial windows of `count` receivers (`slicing`: a passive line's segments for them),
    imaged, picked and judged; None when no window of that length has a shot."""
    trial = applied(
        processing,
        {WINDOW_RECEIVER_COUNT_SETTING: count, "windowing.receiver_step": 1, **slicing},
    )
    windows = build_windows(profile, trial.windowing)
    if not windows:
        return None
    chosen = [windows[index] for index in trial_indices(len(windows), TRIAL_COUNT)]
    tried = try_windows(
        trial,
        profile,
        chosen,
        records,
        run_folder / RECORDS_FOLDER,
        run_folder / TRIALS_FOLDER / f"{count}",
        workers,
        exclusions,
        stop=stop,
    )
    passed = tuple(verdict == "pass" for verdict in tried.verdicts)
    return TriedLength(window_receiver_count=count, windows=tried.windows, passed=passed), tried


def try_windows(
    processing: LineProcessing,
    profile: Profile,
    windows: Sequence[Window],
    records: tuple[RecordOutcome, ...],
    records_folder: Path,
    folder: Path,
    workers: int,
    exclusions: Exclusions | None = None,
    *,
    fix_grids: bool = True,
    stop: threading.Event | None = None,
) -> TriedWindows:
    """`windows` imaged from the processed records of `records_folder` into `folder` (made afresh),
    made again with the velocity grid G2 asks (_fix_grids; not with `fix_grids` off: the line
    loop's trials judge the line's grid as it is), then picked by the tracker and judged by G3: the
    trials of the window length, of the muting and of the line's settings alike."""
    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir(parents=True)
    outcomes = process_windows(
        processing,
        profile,
        list(windows),
        records,
        folder,
        workers,
        records_folder=records_folder,
        exclusions=exclusions,
        stop=stop,
    )
    if fix_grids:
        outcomes = _fix_grids(
            processing, profile, windows, outcomes, records, records_folder, folder, workers,
            exclusions, stop,
        )  # fmt: skip
    passive = processing.mode == ProcessingMode.PASSIVE
    verdicts: list[str] = []
    flags: dict[str, int] = {}
    wavelength_bands: list[tuple[float, float]] = []
    bands: list[tuple[float, float]] = []
    uncertainties: list[float] = []
    for outcome in outcomes:
        if outcome.status != "succeeded":
            verdicts.append("failed")
            continue
        # A passive line has no muting: a flag only a mute fixes rejects (G3).
        g3 = trial_pick(folder / outcome.folder, mutable=not passive, passive=passive)
        verdicts.append(g3.verdict)
        for flag in g3.flags:
            flags[flag.name] = flags.get(flag.name, 0) + 1
        if g3.verdict != "pass":
            continue
        if g3.kept.wavelength_band_m is not None:
            wavelength_bands.append(g3.kept.wavelength_band_m)
        if g3.kept.band_hz is not None:
            bands.append(g3.kept.band_hz)
        uncertainties += [
            measure.value
            for measure in g3.measures
            if measure.name == "uncertainty" and measure.value is not None
        ]
    return TriedWindows(
        windows=tuple(outcome.folder for outcome in outcomes),
        verdicts=tuple(verdicts),
        flags=tuple(sorted(flags, key=lambda name: -flags[name])),
        wavelength_band_m=_medians(wavelength_bands),
        uncertainty=round(float(np.median(uncertainties)), 3) if uncertainties else None,
        band_hz=_medians(bands),
    )


def trial_pick(folder: Path, *, mutable: bool, passive: bool) -> GateResult:
    """G3 on mode 0 as the tracker picks it on the image in window folder `folder`, the curve kept
    in memory: how a trial judges a window (`mutable`: whether a mute of the line is there to try;
    `passive`: a passive line's, whose records hold no shot)."""
    image = load_image(folder)
    curve, points = picked_mode_0(image)
    nearest_offset_m = None if passive else near_field(folder)
    return judge_curve(
        folder.name, image, curve, CURVE, None, PICKING, nearest_offset_m, mutable, points
    )


def picked_mode_0(image: DispersionImage) -> tuple[DispersionCurve | None, DispersionCurve | None]:
    """Mode 0 as the tracker picks it on `image` (PICKING): its curve, resampled over wavelength,
    and its points as picked, which G3 judges the pick on (across a gap, the curve interpolates
    where the tracker kept nothing). None for both where it picks none."""
    curves = pick_modes(image, PICKING)
    points = pick_modes(image, PICKING, resampled=False)
    if curves is None or points is None:
        return None, None
    return curves.curves[0], points.curves[0]


def trial_indices(window_count: int, trial_count: int) -> list[int]:
    """`trial_count` windows of `window_count` spread evenly along the whole line, its ends
    included: without the ends, the trials pass G3 more often than the line's windows do."""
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
    record: one record's narrow band would narrow the whole line's. Never widened, except where the
    preset's band lies wholly below the usable band; an edge the user gave (`given`, the settings'
    names) stays as given, said."""
    known = [band for band in usable_bands_hz if band is not None]
    low_hz = float(np.median([band[0] for band in known])) if known else 0.0
    high_hz = min(
        float(np.median([band[1] for band in known])) if known else nyquist_frequency_hz,
        nyquist_frequency_hz,
    )
    if high_hz <= low_hz:
        return {}, (
            f"The records' median usable band is empty ({low_hz:.1f} to {high_hz:.1f} Hz): the "
            "band stays the preset's.",
        )
    usable = f"{low_hz:.1f}-{high_hz:.1f} Hz"
    preset_low_hz, preset_high_hz = dispersion.min_frequency_hz, dispersion.max_frequency_hz
    settings: dict[str, float | None] = {}
    notes: list[str] = []
    for setting, value_hz, outside in (
        (MAX_FREQUENCY_SETTING, preset_high_hz, preset_high_hz > high_hz),
        (MIN_FREQUENCY_SETTING, preset_low_hz, preset_low_hz < low_hz),
    ):
        if setting in given and outside:
            notes.append(
                f"{setting} {value_hz:g} Hz, as given, lies outside the records' median usable "
                f"band ({usable}): kept as given."
            )
    if preset_high_hz > high_hz and MAX_FREQUENCY_SETTING not in given:
        settings[MAX_FREQUENCY_SETTING] = round(high_hz, 1)
        notes.append(
            f"{MAX_FREQUENCY_SETTING} {preset_high_hz:g} Hz is above the records' median usable "
            f"band (up to {high_hz:.1f} Hz): set to {high_hz:.1f}."
        )
    if preset_low_hz < low_hz and MIN_FREQUENCY_SETTING not in given:
        settings[MIN_FREQUENCY_SETTING] = round(low_hz, 1)
        notes.append(
            f"{MIN_FREQUENCY_SETTING} {preset_low_hz:g} Hz is below the records' median usable "
            f"band (from {low_hz:.1f} Hz): set to {low_hz:.1f}."
        )
    capped_high_hz = settings.get(MAX_FREQUENCY_SETTING, preset_high_hz)
    capped_low_hz = settings.get(MIN_FREQUENCY_SETTING, preset_low_hz)
    assert capped_high_hz is not None and capped_low_hz is not None  # a band's edges
    if MAX_FREQUENCY_SETTING not in given and capped_high_hz <= capped_low_hz:
        # The preset's band lies wholly below what the records keep usable: capped, it would be
        # empty. The one case the band is widened: up to the usable band's top.
        settings[MAX_FREQUENCY_SETTING] = round(high_hz, 1)
        notes.append(
            f"{MAX_FREQUENCY_SETTING} {preset_high_hz:g} Hz lies below the records' median "
            f"usable band ({usable}): set to {high_hz:.1f}."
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


def _fix_grids(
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
) -> tuple[WindowOutcome, ...]:
    """The trial images whose ridge G2 finds on the velocity grid's edge, made again with the grid
    G2 asks (GRID_FIX_COUNT times at most): a grid too narrow for the ground is no fault of the
    window's length, and must not send the ladder to longer windows."""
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
            g2 = judge_image(name, load_image(unit), report, IMAGE)
            asked: dict[str, float | None] = {}
            for flag in g2.flags:
                if flag.name in ("ridge_at_vmin", "ridge_at_vmax") and isinstance(
                    flag.action, Override
                ):
                    asked |= flag.action.settings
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
    return tuple(sorted(current.values(), key=lambda outcome: outcome.xmid_m))


def _medians(ranges: Sequence[tuple[float, float]]) -> tuple[float, float] | None:
    """The median low and high ends of `ranges`, rounded to 0.1; None without any."""
    if not ranges:
        return None
    return (
        round(float(np.median([low for low, _ in ranges])), 1),
        round(float(np.median([high for _, high in ranges])), 1),
    )

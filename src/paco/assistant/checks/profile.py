"""The curves compared along the profile as the original's G4 compared them (PACo e972a64,
qc/g4_profile.py and docs/gates/G4.md), once, as the profile is computed: each window's curve of
mode 0 against its neighbours on either side (sigpipe's neighbourhoods). A curve off neighbours that
agree with each other, and fitting no side, is picked again along their median curve
(Picking.guide_points), then checked again (check_window); a change shared with one side, and a
curve with no neighbours to judge it by, are notes.

Then the models, as the original's G6 compared them (qc/g6_models.py and docs/gates/G6.md): each
window's Vs at the profile's round depths, down to where its data inform it, against its neighbours
on either side. A model off neighbours that agree is another model fitting the same data where its
curve fits its neighbours', a change in the ground where the curves change too: kept, either way."""

import itertools
import threading
from collections.abc import Callable, Iterable, Mapping, Sequence
from functools import partial
from pathlib import Path

import numpy as np
from sigpipe.algorithms.dispersion.resolution import longest_reached_wavelength
from sigpipe.algorithms.measures.model import report_depths
from sigpipe.algorithms.measures.profile import (
    Neighbourhood,
    Series,
    curve_series,
    median_series,
    model_series,
    neighbourhoods,
)
from sigpipe.applications.profile.folder import XMID_MARGIN_M
from sigpipe.applications.profile.inversion import load_model_report, load_result
from sigpipe.applications.profile.manifest import MANIFEST_FILE, RunManifest
from sigpipe.applications.profile.picking import load_curves
from sigpipe.objects.dispersion.dispersion import DispersionCurve
from sigpipe.objects.dispersion.picking import Picking
from sigpipe.objects.measures.report import ModelReport

from paco.assistant.checks.curves import CURVE_RETRIES, check_window, percent_text, verdict_of
from paco.assistant.checks.models import DEPTH_MARGIN_M
from paco.assistant.checks.retries import merged
from paco.assistant.picking import each_window, pick_window
from paco.assistant.profile import PICKING
from paco.assistant.record import Mark, Retry, WindowCheck

# Curves a window is compared with, half on each side.
NEIGHBOUR_COUNT = 4
# The median relative misfit to a side's median curve, over the wavelengths they share, at most:
# beyond it the curve is off that side, whose own curves agree within half of it.
PROFILE_MISFIT = 0.15
# Wavelengths shared with a side's median, to compare at all; depths, for the models.
CURVE_SHARED_COUNT = 3
MODEL_SHARED_COUNT = 2
# Neighbours are the windows within this many of the profile's steps: across a gap, none.
GAP_STEPS = 3.0
# The points of the neighbours' median curve a re-pick follows.
GUIDE_POINT_COUNT = 12


def check_profile_curves(
    run_folder: Path,
    checks: Mapping[str, WindowCheck],
    workers: int,
    stop: threading.Event | None = None,
) -> dict[str, WindowCheck]:
    """`checks`, the windows' of run `run_folder` by folder, with their curves compared along
    the profile (G4), as the profile is computed: each window holding mode 0 and not refused against
    its neighbours. One off neighbours that agree, and fitting no side, is picked again along
    their median curve while its retries last (CURVE_RETRIES), on up to `workers` processes
    (`stop`: each_window's), from the profile's picking with its retries' settings, then checked
    again (check_window), the guide's retry counted. Then compared again: still off, it is
    marked off_its_neighbours; a change shared with one side, or no neighbours to judge it by, a
    note. Every one of `checks`, the others as they were."""
    xmids_m = _xmids(run_folder)
    step_m = _profile_step(xmids_m.values())
    max_distance_m = GAP_STEPS * step_m if step_m > 0 else None
    checked = dict(checks)
    guided: dict[str, Callable[[], WindowCheck]] = {}
    for series, near in _compared(run_folder, checked, xmids_m, max_distance_m):
        if near.standing != "outlier":
            continue
        done = checked[series.unit].retries
        guide = median_guide([other for side in near.off for other in side.series])
        if len(done) >= CURVE_RETRIES or not guide:
            continue
        retry = Retry(checks=("off_its_neighbours",), settings={}, guide_points=guide)
        picking = PICKING.replace(**merged(done), guide_points=guide)
        guided[series.unit] = partial(_guided, run_folder / series.unit, picking, (*done, retry))
    checked |= each_window(run_folder, guided, workers, stop)
    for series, near in _compared(run_folder, checked, xmids_m, max_distance_m):
        if (mark := _mark(near)) is not None:
            check = checked[series.unit]
            marks = (*check.marks, mark)
            checked[series.unit] = check.replace(verdict=verdict_of(marks), marks=marks)
    return checked


def check_profile_models(run_folder: Path, units: Sequence[str]) -> dict[str, tuple[Mark, ...]]:
    """The models of `units`, windows of run `run_folder` inverted and not refused, compared
    along the profile (G6): each one's Vs at the profile's round depths (profile_depths; sigpipe's
    model_series), down to where its data inform it and its half-space may start, against its
    neighbours on either side, as the curves (neighbourhoods); their curves compared so too. One
    off neighbours that agree, fitting no side, is non_unique where its curve fits its
    neighbours' (another model fits the same data), a_change where its curve is off too (a change
    in the ground); a change shared with one side is a_change, no neighbours to judge it by
    no_neighbours. The windows marked, their marks."""
    xmids_m = _xmids(run_folder)
    step_m = _profile_step(xmids_m.values())
    max_distance_m = GAP_STEPS * step_m if step_m > 0 else None
    picked = {
        unit: curve
        for unit in sorted(units, key=lambda one: xmids_m[one])
        if (curve := next((one for one in load_curves(run_folder / unit) if one.mode == 0), None))
    }
    depths_m = profile_depths(picked.values())
    models: list[Series] = []
    curves: list[Series] = []
    for unit, curve in picked.items():
        report, result = load_model_report(run_folder / unit), load_result(run_folder / unit)
        if report is None or result is None:
            continue
        model = _informed(model_series(unit, xmids_m[unit], result, depths_m), report)
        if model is not None:
            models.append(model)
            curves.append(curve_series(unit, xmids_m[unit], curve))
    found = neighbourhoods(
        models, NEIGHBOUR_COUNT, PROFILE_MISFIT, MODEL_SHARED_COUNT, max_distance_m
    )
    by_curve = neighbourhoods(
        curves, NEIGHBOUR_COUNT, PROFILE_MISFIT, CURVE_SHARED_COUNT, max_distance_m
    )
    marks: dict[str, tuple[Mark, ...]] = {}
    for model, near, curve_near in zip(models, found, by_curve, strict=True):
        if (mark := _model_mark(near, curve_near)) is not None:
            marks[model.unit] = (mark,)
    return marks


def profile_depths(curves: Iterable[DispersionCurve]) -> tuple[float, ...]:
    """Where a profile's models are compared, as G6 compared them (the original's line_depths,
    sigpipe's report_depths): round depths down to half the median of the `curves`' longest
    wavelengths, each curve's up to its window's reach (longest_reached_wavelength)."""
    longest_m: list[float] = []
    for curve in curves:
        own_m = float(np.max(curve.velocities_m_per_s / curve.frequencies_hz))
        reach_m = longest_reached_wavelength(curve.acquisition)
        longest_m.append(own_m if reach_m is None else min(own_m, reach_m))
    return report_depths(longest_m)


def median_guide(series: Sequence[Series]) -> tuple[tuple[float, float], ...]:
    """The median of `series` (curves as velocities by wavelength) as the tracker's guide: points
    of frequency (Hz, to the hundredth) and velocity (m/s, to the tenth), GUIDE_POINT_COUNT at
    most, thinned evenly over its wavelengths (the tracker follows the line between them), by
    frequency; one velocity per frequency, in the median's wavelength order: where the median
    folds (velocity rising faster than wavelength, its frequency rising with it), its points left
    out. None where the median has none."""
    if not series:
        return ()
    wavelengths_m, velocities_m_per_s = median_series(series)
    known = ~np.isnan(velocities_m_per_s)
    wavelengths_m, velocities_m_per_s = wavelengths_m[known], velocities_m_per_s[known]
    if not wavelengths_m.size:
        return ()
    chosen = np.unique(
        np.linspace(0, wavelengths_m.size - 1, min(wavelengths_m.size, GUIDE_POINT_COUNT))
        .round()
        .astype(int)
    )
    guide: list[tuple[float, float]] = []
    for index in chosen:  # from the shortest wavelength: the highest frequency first
        frequency_hz = round(float(velocities_m_per_s[index] / wavelengths_m[index]), 2)
        if not guide or frequency_hz < guide[-1][0]:
            guide.append((frequency_hz, round(float(velocities_m_per_s[index]), 1)))
    return tuple(reversed(guide))


def _guided(folder: Path, picking: Picking, done: tuple[Retry, ...]) -> WindowCheck:
    """Window folder `folder` picked again along `picking`'s guide, then checked (check_window),
    its retries `done` counted, the guide's last."""
    pick_window(folder, picking)
    return check_window(folder, picking, frozenset(), done=done)


def _compared(
    run_folder: Path,
    checks: Mapping[str, WindowCheck],
    xmids_m: Mapping[str, float],
    max_distance_m: float | None,
) -> list[tuple[Series, Neighbourhood]]:
    """Each curve compared along the profile, by xmid, with its neighbourhood (sigpipe's
    neighbourhoods): every window's of mode 0 checked and not refused."""
    ordered: list[Series] = []
    for folder, xmid_m in sorted(xmids_m.items(), key=lambda item: item[1]):
        check = checks.get(folder)
        if check is None or check.verdict == "refused":
            continue
        curve = next((one for one in load_curves(run_folder / folder) if one.mode == 0), None)
        if curve is not None:
            ordered.append(curve_series(folder, xmid_m, curve))
    found = neighbourhoods(
        ordered, NEIGHBOUR_COUNT, PROFILE_MISFIT, CURVE_SHARED_COUNT, max_distance_m
    )
    return list(zip(ordered, found, strict=True))


def _mark(near: Neighbourhood) -> Mark | None:
    """What a curve's neighbourhood says of it: off its neighbours, a change shared with one
    side, or no neighbours to judge it by; None where it fits them."""
    match near.standing:
        case "outlier":
            said = f"{percent_text(near.worst)} off its neighbours, {near.where}."
            return Mark(check="off_its_neighbours", said=said)
        case "shared_change":
            said = (
                f"{percent_text(near.off[0].misfit)} off its neighbours on one side, fitting the "
                "other: a change in the ground."
            )
            return Mark(check="a_change", said=said)
        case "no_neighbours":
            return Mark(check="no_neighbours", said="No neighbours that agree to judge it by.")
        case _:
            return None


def _informed(series: Series, report: ModelReport) -> Series | None:
    """A window's model `series`, its Vs by depth, down to where its data inform it and its
    half-space may start, as its `report` says them (G6's); None where nothing is left."""
    informed_m = report.informed_depth_m
    deepest_m = (
        report.model_depth_m if informed_m is None else min(informed_m, report.model_depth_m)
    )
    kept = series.coordinates <= deepest_m + DEPTH_MARGIN_M
    if not kept.any():
        return None
    return series.replace(coordinates=series.coordinates[kept], values=series.values[kept])


def _model_mark(near: Neighbourhood, curve_near: Neighbourhood) -> Mark | None:
    """What a model's neighbourhood says of it, its curve's (`curve_near`) telling an outlier
    another model fitting the same data from a change in the ground; None where it fits."""
    match near.standing:
        case "outlier" if curve_near.standing == "fits":
            said = (
                f"{percent_text(near.worst)} off its neighbours {near.where}, while its curve fits "
                "theirs: another model fits the same data."
            )
            return Mark(check="non_unique", said=said)
        case "outlier" if curve_near.standing == "no_neighbours":
            said = (
                f"{percent_text(near.worst)} off its neighbours {near.where}; its curve has no "
                "neighbours that agree to say whether the change is real."
            )
            return Mark(check="no_neighbours", said=said)
        case "outlier":
            said = (
                f"{percent_text(near.worst)} off its neighbours {near.where}, and its curve too: a "
                "change in the ground."
            )
            return Mark(check="a_change", said=said)
        case _:
            return _mark(near)


def _xmids(run_folder: Path) -> dict[str, float]:
    """The middles of run `run_folder`'s windows that succeeded, by folder (m)."""
    manifest = RunManifest.load(run_folder / MANIFEST_FILE)
    return {
        window.folder: window.xmid_m for window in manifest.windows if window.status == "succeeded"
    }


def _profile_step(xmids_m: Iterable[float]) -> float:
    """The profile's step between windows: the smallest gap between their middles, those within
    XMID_MARGIN_M one (m); 0 for fewer than two."""
    gaps_m = [high - low for low, high in itertools.pairwise(sorted(xmids_m))]
    return min((gap for gap in gaps_m if gap > XMID_MARGIN_M), default=0.0)

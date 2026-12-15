"""A passive line's segments. Their length follows the window's span: the slowest wave crosses the
window SEGMENT_CROSSINGS times in a segment, end to end (sized_slicing); the ladder tries each
window length with its own, and the line keeps its length's. For segments the user gave (their
SliceSegments, not their SelectionFK), the f-k selection is tried on the ladder's sample windows at
the line's length (choose_segments): each candidate, a velocity band and a threshold, runs the
line's own window steps; it is judged by the dispersion image its stack makes, the span of
wavelengths its mode 0 pick holds (how much of the curve, and of the depth, the image gives), then
the image's energy along the pick; provided its correlations converged (the virtual shots of the
kept segments' two halves agree over their arrivals) and it keeps enough segments. The best wins
when it widens the line's own span by MIN_GAIN. (G2's fraction of coherent columns tells nothing
here: a passive line's stacked images come near 100 % whatever the settings.)"""

from collections.abc import Collection, Sequence
from pathlib import Path
from statistics import median

import numpy as np
from sigpipe.algorithms.acquisition.windowing import apply_exclusions, build_windows
from sigpipe.algorithms.dispersion.picking.tracking.modes import pick_modes
from sigpipe.algorithms.measures.pick import pick_samples
from sigpipe.algorithms.measures.traces import signal_windows
from sigpipe.applications.line.folder import RECORDS_FOLDER, STREAM_FILE, record_folder
from sigpipe.applications.line.folder import window_folder as window_folder_name
from sigpipe.applications.line.processing import LineProcessing, ProcessingMode, window_records
from sigpipe.applications.line.runner import GEOMETRIES
from sigpipe.objects.acquisition.acquisition import known_acquisition
from sigpipe.objects.acquisition.profile import Profile
from sigpipe.objects.acquisition.window import Exclusions, Window
from sigpipe.objects.dispersion.dispersion import DispersionCurve, DispersionImage
from sigpipe.objects.measures.limits import SignalLimits
from sigpipe.objects.model import Model
from sigpipe.objects.records.stream import Stream
from sigpipe.pipelines.pipeline import Pipeline
from sigpipe.pipelines.step import Step
from sigpipe.pipelines.steps.files import Plot, Save
from sigpipe.pipelines.steps.records import SelectionFK, SliceSegments, StackStep

from paco.workflow.g3_curve import PICKING
from paco.workflow.record import TRIALS_FOLDER, Choice, gives
from paco.workflow.trials import TRIAL_COUNT, trial_indices

# Inside the run's TRIALS_FOLDER: each f-k selection tried, <its index>/<window folder>/.
SEGMENT_TRIALS_FOLDER = "segments"
# The segments' length, end to end, in times the slowest wave (SignalLimits' slowest group
# velocity) takes to cross the window's receivers.
SEGMENT_CROSSINGS = 10.0
# How lopsided a segment's f-k energy must be to be kept, the candidates (the passive test line's
# segments sit mostly under 0.3), and the velocity bands it is measured in (None: no bound), m/s.
THRESHOLDS = (0.05, 0.1, 0.2, 0.3)
VELOCITY_BANDS_M_PER_S: tuple[tuple[float | None, float | None], ...] = (
    (None, None),
    (80.0, 1_500.0),
)
# How closely the virtual shots of the kept segments' two halves agree over their arrivals (the
# median correlation of their traces), at least: the correlations converged.
MIN_CONVERGENCE = 0.7
# How much wider than the line's own the mode 0 pick's span of wavelengths must be (a fraction of
# it) for a candidate to replace its selection.
MIN_GAIN = 0.2
LIMITS = SignalLimits()
# The segments' settings sized_slicing sizes.
SEGMENT_DURATION_SETTING = "SliceSegments.segment_duration_s"
SEGMENT_STEP_SETTING = "SliceSegments.segment_step_s"


class SegmentTrial(Model):
    """One f-k selection tried, and what it made over the trial windows (medians; None: not
    measured): the mode 0 pick's longest wavelength over its shortest, the image's energy along
    it, the correlations' convergence, and the fraction of the segments kept."""

    selection: SelectionFK
    wavelength_span: float | None
    energy: float | None
    convergence: float | None
    kept_fraction: float


def sized_slicing(window_receiver_count: int, profile: Profile) -> dict[str, float]:
    """The segments for windows of `window_receiver_count` receivers, as settings: end to end, as
    long as the slowest wave takes to cross such a window SEGMENT_CROSSINGS times, within a tenth
    of a second and the shortest record."""
    shortest_s = min(record.duration_s for record in profile.records)
    crossing_s = (
        (window_receiver_count - 1)
        * profile.receiver_spacing_m
        / (LIMITS.min_group_velocity_m_per_s)
    )
    segment_s = min(max(round(SEGMENT_CROSSINGS * crossing_s, 2), 0.1), shortest_s)
    return {SEGMENT_DURATION_SETTING: segment_s, SEGMENT_STEP_SETTING: segment_s}


def slicing_choice(segment_s: float) -> Choice:
    """The line's segments as sized_slicing sized them, in words."""
    return Choice(
        setting=SEGMENT_DURATION_SETTING,
        value=f"{segment_s:g}",
        why=f"the segments the window length was chosen with, {SEGMENT_CROSSINGS:g} crossings of "
        f"the window by the slowest wave ({LIMITS.min_group_velocity_m_per_s:g} m/s)",
    )


def choose_segments(
    processing: LineProcessing,
    profile: Profile,
    run_folder: Path,
    exclusions: Exclusions,
    given: Collection[str],
) -> tuple[dict[str, float | None], Choice | None]:
    """The f-k selection for the line's segments, the user's: the settings that change the
    line's (none when its own stays: no candidate converged and kept enough segments with a
    better image), and the choice in words; neither where the user gave the selection too
    (`given`, their settings' names) or the line has no window to try."""
    if gives(given, "SelectionFK"):
        return {}, None
    built = build_windows(profile, processing.windowing)
    windows = [
        window
        for index in trial_indices(len(built), TRIAL_COUNT)
        if (
            window := apply_exclusions(built[index], exclusions, GEOMETRIES[ProcessingMode.PASSIVE])
        )
        is not None
    ]
    steps = processing.windows.without(Save, Plot)
    own = steps.first(SelectionFK)
    if not windows or own is None:
        return {}, None
    # The f-k selection always on: its thresholds and bands tried, never none.
    selections = [own] + [
        one
        for one in (
            own.replace(threshold=threshold, min_velocity_m_per_s=low, max_velocity_m_per_s=high)
            for low, high in VELOCITY_BANDS_M_PER_S
            for threshold in THRESHOLDS
        )
        if one != own
    ]
    folder = run_folder / TRIALS_FOLDER / SEGMENT_TRIALS_FOLDER
    try:
        sliced = [
            (window, _sliced(window, steps, run_folder / RECORDS_FOLDER)) for window in windows
        ]
        trials = [
            _trial(sliced, steps, selection, folder / f"{index}")
            for index, selection in enumerate(selections)
        ]
    except ValueError as error:  # refused by sigpipe: receivers not evenly spaced
        return {}, Choice(
            setting="SelectionFK", value="the line's", why=f"its candidates not tried: {error}"
        )
    baseline = trials[0]
    valid = [
        one
        for one in trials
        if one.wavelength_span is not None
        and one.kept_fraction >= LIMITS.min_fk_kept_fraction
        and one.convergence is not None
        and one.convergence >= MIN_CONVERGENCE
    ]
    best = max(valid, key=lambda one: (one.wavelength_span or 0.0, one.energy or 0.0), default=None)
    converged = baseline in valid
    better = (
        best is not None
        and best is not baseline
        and (
            not converged
            or (best.wavelength_span or 0.0) >= (baseline.wavelength_span or 0.0) * (1 + MIN_GAIN)
        )
    )
    if best is None or not better:
        return {}, Choice(setting="SelectionFK", value="the line's", why=_kept(baseline, converged))
    chosen = best.selection
    said = (
        f"on the line's {_segment_s(steps):g} s segments, at "
        f"{_band(chosen.min_velocity_m_per_s, chosen.max_velocity_m_per_s)}: mode 0 picked over "
        f"{best.wavelength_span or 0:.1f} times its shortest wavelength against "
        f"{baseline.wavelength_span or 0:.1f} with the line's own selection"
        + ("" if converged else " (whose correlations had not converged)")
        + f", correlations converged ({best.convergence or 0:.2f}), "
        f"{best.kept_fraction:.0%} of the segments kept ({len(windows)} trial windows)"
    )
    return {
        "SelectionFK.threshold": chosen.threshold,
        "SelectionFK.min_velocity_m_per_s": chosen.min_velocity_m_per_s,
        "SelectionFK.max_velocity_m_per_s": chosen.max_velocity_m_per_s,
    }, Choice(setting="SelectionFK.threshold", value=f"{chosen.threshold:g}", why=said)


def halves_agreement(first: Stream, second: Stream) -> float | None:
    """How closely two virtual shots agree over their arrivals (between SignalLimits' group
    velocities, from the virtual source): the median over their traces (the source's own aside)
    of the correlation of their samples there; None without arrivals to compare."""
    offsets_m = known_acquisition(first.acquisition).offsets_m
    windows = signal_windows(
        offsets_m,
        first.times_s,
        LIMITS.min_group_velocity_m_per_s,
        LIMITS.max_group_velocity_m_per_s,
        LIMITS.window_padding_s,
    )
    if windows is None:
        return None
    a, b = np.asarray(first.amplitudes, dtype=float), np.asarray(second.amplitudes, dtype=float)
    correlations: list[float] = []
    for index in np.flatnonzero(offsets_m > 0):
        mask = windows.signal[index]
        x, y = a[index][mask], b[index][mask]
        if x.size > 2 and x.std() > 0 and y.std() > 0:
            correlations.append(float(np.corrcoef(x, y)[0, 1]))
    return median(correlations) if correlations else None


def _sliced(window: Window, steps: Pipeline, records_folder: Path) -> list[Stream]:
    """The window's processed records made as the line's window `steps` make them before its f-k
    selection: its segments."""
    streams = {
        name: Stream.load(record_folder(records_folder, name) / STREAM_FILE)
        for name in window.records
    }
    before = steps.replace(steps=steps.steps[: _index(steps, SelectionFK)])
    return before.run(window_records(window, streams))


def _index(steps: Pipeline, kind: type[Step]) -> int:
    """Where the first step of `kind` stands in `steps`."""
    return next(index for index, step in enumerate(steps.steps) if isinstance(step, kind))


def _trial(
    sliced: Sequence[tuple[Window, list[Stream]]],
    steps: Pipeline,
    selection: SelectionFK,
    folder: Path,
) -> SegmentTrial:
    """`selection` over the trial windows (`sliced`: each window's segments): the line's own
    steps from its selection to its stack, then its stack and its image, each window's f-k scores
    written in its own folder in `folder`. A window keeping too few segments to stack counts no
    image; one picking nothing, a span of 1."""
    chosen, stacked = _index(steps, SelectionFK), _index(steps, StackStep)
    selected = steps.replace(steps=(selection, *steps.steps[chosen + 1 : stacked]))
    stack = steps.replace(steps=(steps.steps[stacked],))
    imaging = steps.replace(steps=steps.steps[stacked + 1 :])
    spans: list[float] = []
    energies: list[float] = []
    agreements: list[float] = []
    kept = total = 0
    for window, segments in sliced:
        written = folder / window_folder_name(window.xmid_m)
        written.mkdir(parents=True, exist_ok=True)
        correlations = selected.run(segments, written)
        total += len(segments)
        kept += len(correlations)
        if len(correlations) < 2:
            continue
        shot = stack.run(correlations)[0]
        image = next(one for one in imaging.run([shot]) if isinstance(one, DispersionImage))
        picked = pick_modes(image, PICKING)
        curve = picked.curves[0] if picked is not None else None
        if curve is not None and curve.frequencies_hz.size > 1:
            wavelengths_m = curve.velocities_m_per_s / curve.frequencies_hz
            spans.append(float(wavelengths_m.max() / wavelengths_m.min()))
            energies.append(_energy_along(image, curve))
        else:
            spans.append(1.0)
        first, second = stack.run(correlations[0::2])[0], stack.run(correlations[1::2])[0]
        agreement = halves_agreement(first, second)
        if agreement is not None:
            agreements.append(agreement)
    return SegmentTrial(
        selection=selection,
        wavelength_span=round(median(spans), 2) if spans else None,
        energy=round(median(energies), 3) if energies else None,
        convergence=round(median(agreements), 3) if agreements else None,
        kept_fraction=round(kept / max(total, 1), 3),
    )


def _energy_along(image: DispersionImage, curve: DispersionCurve) -> float:
    """The median of `image`'s energy along `curve`, sampled as a pick is (pick_samples): the
    pick's coherence."""
    rows, _, velocities_m_per_s = pick_samples(image, curve)
    if not rows.size:
        return 0.0
    energies = [
        np.interp(velocity_m_per_s, image.velocities_m_per_s, image.energies[row])
        for row, velocity_m_per_s in zip(rows, velocities_m_per_s, strict=True)
    ]
    return float(np.median(energies))


def _segment_s(steps: Pipeline) -> float:
    """The segments' length the line's window `steps` cut, s."""
    slicing = steps.first(SliceSegments)
    assert slicing is not None  # a passive line's
    return slicing.segment_duration_s


def _kept(baseline: SegmentTrial, converged: bool) -> str:
    """Why the line's own f-k selection stays."""
    span = f"{baseline.wavelength_span:.1f}" if baseline.wavelength_span is not None else "none"
    if converged:
        return (
            f"no candidate widened the mode 0 pick's span of wavelengths by {MIN_GAIN:.0%} over "
            f"its own ({span} times its shortest)"
        )
    return (
        "though its correlations had not converged: no candidate converged keeping "
        f"{LIMITS.min_fk_kept_fraction:.0%} of the segments"
    )


def _band(min_m_per_s: float | None, max_m_per_s: float | None) -> str:
    """A velocity band in words."""
    if min_m_per_s is None and max_m_per_s is None:
        return "any velocity"
    if min_m_per_s is None:
        return f"up to {max_m_per_s:g} m/s"
    if max_m_per_s is None:
        return f"from {min_m_per_s:g} m/s"
    return f"{min_m_per_s:g}-{max_m_per_s:g} m/s"

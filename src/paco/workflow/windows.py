"""A line's windows as the workflow sets them (step 1's design): the line's length, the one of the
ladder's whose images read clean at the most xmids, each image read without the truth
(paco.workflow.reading); and each window's own shot range."""

import threading
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
from sigpipe.algorithms.presets import (
    ActivePreset,
    PassivePreset,
    apply_overrides,
    resolve_preset,
    stage_kwargs,
)
from sigpipe.algorithms.quality.measures import SignalLimits
from sigpipe.algorithms.quality.signal import snr_reach, trace_snrs
from sigpipe.algorithms.windowing import apply_exclusions, build_windows
from sigpipe.algorithms.windowing.building import Geometry, window_shots
from sigpipe.base.model import Model
from sigpipe.base.profile import ProcessingMode, Profile, ProfileKind
from sigpipe.base.window import Exclusions, MASWWindow
from sigpipe.dataio.run import RecordOutcome, RunError, load_image
from sigpipe.runs.processing import GEOMETRIES, RECORDS_FOLDER, process_windows, window_folder
from sigpipe.transformers.composites import shot_time_s, unmuted_record

from paco.workflow.images import from_dispersion_image
from paco.workflow.reading import (
    RidgeReading,
    choose_line_length,
    farthest_shot,
    line_verdicts,
    nearest_shot,
    read_ridge,
)
from paco.workflow.record import Choice

# The lengths a line tries (receivers): those up to half its receivers (ladder, below).
LADDER = (5, 7, 9, 11, 13, 15, 17, 21, 25, 33, 41, 47)
# Inside the run's folder: each length's images, <length>/xmid_<x>/.
TRIALS_FOLDER = "trials"

type Preset = ActivePreset | PassivePreset
# A record's traces: their distance from its shot (m) and their SNR (dB), G1's measure.
type Snrs = tuple[np.ndarray, np.ndarray]
# A window's bound on its shots' distance from its middle (m; None: none), and why.
type Bound = tuple[float | None, str]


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
    exclusions: Exclusions | None = None,
    stop: threading.Event | None = None,
) -> tuple[LineLength, dict[float, RidgeReading]]:
    """The line's window length among `lengths` (ladder: those up to half its receivers), and the
    readings of its windows' images, by xmid. Every length's windows are imaged from the run's
    preprocessed `records` into <run_folder>/TRIALS_FOLDER/<length>/ and read; at the xmids every
    length holds (the longest's, each length's nearest window there), the length read clean at
    the most is kept, the most consistent on a tie, then the shorter (choose_line_length); the
    run's `exclusions` left out of every window. RunError where no length fits the line, or none
    gives a window with a shot."""
    fitting = ladder(lengths, len(profile.receivers))
    if not fitting:
        raise RunError(
            f"No window length fits the line's {len(profile.receivers)} receivers: the shortest "
            f"is {min(lengths)}."
        )
    tried: dict[int, tuple[list[MASWWindow], dict[float, RidgeReading]]] = {}
    for length in fitting:
        at = at_length(preset, profile, length)
        windows = build_windows(profile, at.masw)
        if windows:
            folder = run_folder / TRIALS_FOLDER / f"{length}"
            tried[length] = (
                windows,
                read_images(
                    at, profile, windows, records, run_folder, folder, workers, exclusions, stop
                ),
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
    (sized_slicing: the slowest wave crossing the window ten times)."""
    changes: dict[str, object] = {"masw": {"length": length}}
    if isinstance(preset, PassivePreset):
        changes |= sized_slicing(length, profile, SignalLimits().vg_min)
    return resolve_preset(apply_overrides(preset, changes), profile)


def slicing_choices(preset: Preset) -> tuple[Choice, ...]:
    """A passive line's segments as at_length sized them, as the line's choices; none on a line
    of shots."""
    if not isinstance(preset, PassivePreset):
        return ()
    slicing = stage_kwargs(preset, "slicing")
    why = "the slowest wave (G1's vg_min) crossing the window ten times, end to end"
    return tuple(
        Choice(setting=f"slicing.{name}", value=f"{slicing[name]:g}", why=why)
        for name in ("segment_duration", "segment_step")
    )


def read_images(
    preset: Preset,
    profile: Profile,
    windows: list[MASWWindow],
    records: tuple[RecordOutcome, ...],
    run_folder: Path,
    folder: Path,
    workers: int,
    exclusions: Exclusions | None = None,
    stop: threading.Event | None = None,
) -> dict[float, RidgeReading]:
    """`windows` imaged from the run's preprocessed `records` into `folder`, the run's
    `exclusions` left out, each image read (paco.workflow.reading.read_ridge), by xmid; a window whose
    image failed reads no ridge."""
    folder.mkdir(parents=True, exist_ok=True)
    outcomes = process_windows(
        preset,
        windows,
        records,
        folder,
        workers,
        records_folder=run_folder / RECORDS_FOLDER,
        exclusions=exclusions,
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


def record_snrs(
    profile: Profile, preset: Preset, records: Sequence[RecordOutcome]
) -> dict[str, Snrs]:
    """Each record's traces' distance from its shot and their SNR as G1 measures them (before its
    muting, its times from its shot: sigpipe's unmuted_record and shot_time_s), by file name: the
    run's `records` that succeeded, those that leave room for a noise window. Empty on a passive
    line, which has no shot."""
    if profile.kind != ProfileKind.ACTIVE:
        return {}
    limits = SignalLimits()
    by_name = {record.path.name: record for record in profile.records}
    measured: dict[str, Snrs] = {}
    for outcome in records:
        if outcome.status != "succeeded":
            continue
        record = by_name[outcome.name]
        stream = unmuted_record(preset, record, profile)
        found = trace_snrs(
            stream, limits.vg_min, limits.vg_max, limits.pad_s, shot_time_s(preset, record)
        )
        if found is not None:
            measured[outcome.name] = found
    return measured


def line_reach(profile: Profile, snrs: Mapping[str, Snrs]) -> float | None:
    """How far from the shots the line's traces carry the wave, G1's reach (sigpipe's line_reach)
    from the records' `snrs`: binned every fifteenth of the line, where their median falls under
    reach_snr_db; None where it never does, or with no record measured."""
    span = _line_span(profile)
    if not snrs or span <= 0:
        return None
    return snr_reach(list(snrs.values()), SignalLimits().reach_snr_db, span / 15)


def own_ranges(
    windows: Sequence[MASWWindow],
    profile: Profile,
    mode: ProcessingMode,
    readings: Mapping[float, RidgeReading],
    snrs: Mapping[str, Snrs],
    line_far: float | None,
    exclusions: Exclusions | None = None,
) -> tuple[list[MASWWindow], dict[str, tuple[Choice, ...]]]:
    """Each window with its own shot range (step 1), and its choices by folder (xmid_<x>). Active:
    its nearest shot past the near field of the longest wavelength its image's ridge resolves
    (`readings`, by xmid), its farthest where its own traces' SNR falls under G1's limit (`snrs`),
    else at the line's `line_far`. Passive-active: its shots one to two window lengths away.
    Passive: its records as built, no choice. A range that leaves a window no shot the run's
    `exclusions` keep leaves it the line's bounds."""
    if mode == ProcessingMode.PASSIVE:
        return list(windows), {}
    bin_m = _line_span(profile) / 15
    ranged: list[MASWWindow] = []
    choices: dict[str, tuple[Choice, ...]] = {}
    for window in windows:
        near, far = (
            _correlated(window, profile)
            if mode == ProcessingMode.PASSIVE_ACTIVE
            else _imaged(window, readings.get(window.xmid), snrs, bin_m, line_far)
        )
        made = with_shot_range(window, profile, near[0], far[0])
        if not made.selected_files or (
            exclusions is not None and apply_exclusions(made, exclusions, GEOMETRIES[mode]) is None
        ):
            why = f"the line's: its own range, {_text(near[0])} to {_text(far[0])} m, leaves it no shot"
            made, near, far = window, (window.distance_min, why), (window.distance_max, why)
        ranged.append(made)
        choices[window_folder(window.xmid)] = (
            Choice(setting="masw.distance_min", value=_text(near[0]), why=near[1]),
            Choice(setting="masw.distance_max", value=_text(far[0]), why=far[1]),
        )
    return ranged, choices


def _imaged(
    window: MASWWindow,
    reading: RidgeReading | None,
    snrs: Mapping[str, Snrs],
    bin_m: float,
    line_far: float | None,
) -> tuple[Bound, Bound]:
    """An active window's bounds: its nearest shot from its image's `reading` (nearest_shot), its
    farthest from its own traces' SNR (farthest_shot), else `line_far`."""
    nearest = nearest_shot(reading) if reading is not None else None
    near = (
        (nearest, "half the longest wavelength its image's ridge resolves, past its near field")
        if nearest is not None
        else (None, "its image holds no ridge: no nearest shot")
    )
    db = SignalLimits().reach_snr_db
    indices = window.receiver_indices
    own = [
        (snrs[path.name][0][indices], snrs[path.name][1][indices])
        for path in window.selected_files
        if path.name in snrs
    ]
    farthest = farthest_shot(own, db, bin_m) if own else None
    far = (
        (farthest, f"past it, its own traces' SNR falls under {db:g} dB (G1)")
        if farthest is not None
        else (line_far, f"the line's: its own traces' SNR never falls under {db:g} dB (G1)")
    )
    return near, far


def _correlated(window: MASWWindow, profile: Profile) -> tuple[Bound, Bound]:
    """A passive-active window's bounds: one and two window lengths from its middle."""
    span = _geometry(window, profile)[1]
    why = "its shots one to two window lengths from its middle, the best range on step 1's library"
    return (span, why), (2 * span, why)


def _text(bound: float | None) -> str:
    """A bound as a choice's value: "none" or its metres."""
    return "none" if bound is None else f"{bound:g}"


def _line_span(profile: Profile) -> float:
    """The line's length (m), its first receiver to its last."""
    xs = [receiver.x for receiver in profile.receivers]
    return max(xs) - min(xs)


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


# The segments a passive window's line is sliced into: the slowest wave crosses the window this
# many times in one segment.
SEGMENT_CROSSINGS = 10.0


def sized_slicing(length: int, profile: Profile, vmin: float) -> dict[str, dict[str, float]]:
    """Segments for windows of `length` receivers, end to end, as long as the slowest wave takes
    to cross such a window `SEGMENT_CROSSINGS` times, within a tenth of a second and the
    shortest record."""
    xs = sorted(receiver.x for receiver in profile.receivers)
    spacing = float(np.median(np.diff(xs))) if len(xs) > 1 else 0.0
    shortest = min(record.duration_s for record in profile.records)
    seconds = min(max(round(SEGMENT_CROSSINGS * (length - 1) * spacing / vmin, 2), 0.1), shortest)
    return {"slicing": {"segment_duration": seconds, "segment_step": seconds}}


def ladder(lengths: Sequence[int], receivers: int) -> tuple[int, ...]:
    """The window lengths of `lengths` (receivers) a line of `receivers` receivers tries, shortest
    first: those up to half its receivers, longer ones losing the lateral detail the line was shot
    for; a line too short for any, the shortest that fits it."""
    fits = sorted(length for length in lengths if length <= receivers)
    return tuple(length for length in fits if length <= receivers // 2) or tuple(fits[:1])


def with_shot_range(
    window: MASWWindow,
    profile: Profile,
    distance_min: float | None,
    distance_max: float | None,
) -> MASWWindow:
    """`window` with the shots build_windows keeps at the bounds `distance_min` and `distance_max`
    (m from its middle; None: no bound), the bounds recorded on it: a window's own shot range, its
    receivers and middle unchanged. Its record_receivers go, made for its former records:
    exclusions are applied after it."""
    receivers = tuple(profile.receivers[i] for i in window.receiver_indices)
    files, acquisitions = window_shots(profile, receivers, window.xmid, distance_min, distance_max)
    return window.model_copy(
        update={
            "selected_files": files,
            "acquisitions": acquisitions,
            "record_receivers": None,
            "distance_min": distance_min,
            "distance_max": distance_max,
        }
    )


def window_range(
    window: MASWWindow,
    profile: Profile,
    reading: RidgeReading,
    own: Sequence[tuple[np.ndarray, np.ndarray]],
    threshold_db: float,
    bin_m: float,
    line_far: float | None,
    *,
    exclusions: Exclusions | None = None,
    geometry: Geometry = "per_record",
) -> MASWWindow:
    """`window` with its own shot range (with_shot_range): its nearest shot from its image's
    `reading` (nearest_shot), its farthest how far its own traces still carry the wave
    (farthest_shot, G1's rule on `own`, each of its records' offsets and SNRs at its receivers,
    binned every `bin_m` m), `line_far` where they never fall under `threshold_db`. A range that
    would leave it no shot the run's `exclusions` keep (its records shared as `geometry` shares
    them) leaves `window` as it is."""
    far = farthest_shot(own, threshold_db, bin_m) if own else None
    ranged = with_shot_range(
        window, profile, nearest_shot(reading), far if far is not None else line_far
    )
    return _kept(ranged, window, exclusions, geometry)


def passive_active_range(
    window: MASWWindow,
    profile: Profile,
    *,
    exclusions: Exclusions | None = None,
    geometry: Geometry = "shared",
) -> MASWWindow:
    """A passive-active `window` (its shots imaged through their correlations) with its own shot
    range (with_shot_range): its shots one to two window lengths from its middle, the best range
    on the step-1 library (its image worse there with nearer or farther shots). A range that
    would leave it no shot the run's `exclusions` keep (its records shared as `geometry` shares
    them) leaves `window` as it is."""
    x = [profile.receivers[i].x for i in window.receiver_indices]
    span = max(x) - min(x)
    return _kept(with_shot_range(window, profile, span, 2 * span), window, exclusions, geometry)


def _kept(
    ranged: MASWWindow, window: MASWWindow, exclusions: Exclusions | None, geometry: Geometry
) -> MASWWindow:
    """`ranged`, or `window` as it is where `ranged` holds no shot the run's `exclusions` keep."""
    usable = bool(ranged.selected_files) and (
        exclusions is None or apply_exclusions(ranged, exclusions, geometry) is not None
    )
    return ranged if usable else window

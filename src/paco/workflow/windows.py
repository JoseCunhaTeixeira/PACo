"""A line's windows as the workflow sets them (step 1's design): the line's length, the one of the
ladder's whose images read clean at the most xmids, each image read without the truth
(paco.workflow.reading); and each window's own shot range. A length, a bound or segments the user
gave are the line's, at every window."""

import threading
from collections.abc import Collection, Mapping, Sequence
from pathlib import Path

import numpy as np
from sigpipe.algorithms.acquisition.windowing import (
    Geometry,
    apply_exclusions,
    build_windows,
    window_shots,
)
from sigpipe.applications.line.folder import (
    RECORDS_FOLDER,
    XMID_MARGIN_M,
    RunError,
    load_image,
    window_folder,
)
from sigpipe.applications.line.manifest import RecordOutcome
from sigpipe.applications.line.processing import LineProcessing, ProcessingMode
from sigpipe.applications.line.runner import GEOMETRIES, process_windows
from sigpipe.objects.acquisition.profile import Profile
from sigpipe.objects.acquisition.window import Exclusions, Window, Windowing
from sigpipe.objects.dispersion.dispersion import WaveType
from sigpipe.objects.measures.limits import SignalLimits
from sigpipe.objects.model import Model
from sigpipe.pipelines.pipeline import Pipeline
from sigpipe.pipelines.step import Step
from sigpipe.pipelines.steps.records import SliceSegments
from sigpipe.running.tasks import ProgressCallback

from paco.workflow.images import from_dispersion_image
from paco.workflow.reading import (
    RidgeReading,
    choose_line_length,
    farthest_shot,
    line_verdicts,
    nearest_shot,
    read_ridge,
)
from paco.workflow.record import TRIALS_FOLDER, Choice, TriedLength, gives

# The window lengths a line tries (receivers): those up to half its receivers (ladder, below).
WINDOW_RECEIVER_COUNTS = (5, 7, 9, 11, 13, 15, 17, 21, 25, 33, 41, 47)
# The waves the workflow's lines are of, its picks': PAC's, Rayleigh waves, as PACo's presets
# (paco.presets) image them.
WAVE_TYPE: WaveType = "rayleigh"

# A record's traces: their distance from its shot (m) and their SNR (dB), sigpipe's trace_snrs.
type Snrs = tuple[np.ndarray, np.ndarray]
# A window's bound on its shots' distance from its middle (m; None: none), and why.
type Bound = tuple[float | None, str]


class LineLength(Model):
    """The line's window length in receivers, `window_receiver_count`, `why`, its `windows` at
    that length, and the lengths `tried`, shortest first, each with its windows compared and
    their verdicts."""

    window_receiver_count: int
    why: str
    windows: tuple[Window, ...]
    tried: tuple[TriedLength, ...]

    @property
    def choice(self) -> Choice:
        return Choice(
            setting="windowing.receiver_count", value=str(self.window_receiver_count), why=self.why
        )


def line_length(
    profile: Profile,
    processing: LineProcessing,
    records: tuple[RecordOutcome, ...],
    run_folder: Path,
    workers: int,
    window_receiver_counts: Sequence[int] = WINDOW_RECEIVER_COUNTS,
    exclusions: Exclusions | None = None,
    stop: threading.Event | None = None,
    given: Collection[str] = (),
    on_tried: ProgressCallback | None = None,
) -> tuple[LineLength, dict[int, dict[float, RidgeReading]]]:
    """The line's window length among `window_receiver_counts` (ladder: those up to half its
    receivers), and the readings of every length's windows' images, by length (its receivers), then
    by xmid. Every length's windows are imaged from the run's preprocessed `records` into
    <run_folder>/TRIALS_FOLDER/<receiver count>/ and read; at the xmids every length holds (the
    longest's, each length's nearest window there), the length read clean at the most is kept, the
    most consistent on a tie, then the shorter (choose_line_length), each length's windows compared
    there and their verdicts in its `tried` (line_verdicts); the run's `exclusions` left out of
    every window. A length the user gave (`given`, their settings' names: windowing.receiver_count),
    `processing`'s, is the only one tried, past the ladder's half of the line too (check_line found
    it fits the line); their segments are kept (at_length). `on_tried` is told the lengths tried, of
    those to try, as each is read. RunError where no length fits the line, or none gives a window
    with a shot."""
    fitting = (
        (processing.windowing.receiver_count,)
        if "windowing.receiver_count" in given
        else ladder(window_receiver_counts, len(profile.receivers))
    )
    if not fitting:
        raise RunError(
            f"No window length fits the line's {len(profile.receivers)} receivers: the shortest "
            f"is {min(window_receiver_counts)}."
        )
    tried: dict[int, tuple[list[Window], dict[float, RidgeReading]]] = {}
    for done, window_receiver_count in enumerate(fitting):
        if on_tried is not None:
            on_tried(done, len(fitting))
        at = at_length(processing, profile, window_receiver_count, given)
        windows = build_windows(profile, at.windowing)
        if windows:
            folder = run_folder / TRIALS_FOLDER / f"{window_receiver_count}"
            tried[window_receiver_count] = (
                windows,
                read_images(
                    at,
                    profile,
                    windows,
                    records,
                    run_folder,
                    folder,
                    workers,
                    exclusions,
                    stop,
                ),
            )
    if on_tried is not None:
        on_tried(len(fitting), len(fitting))
    if not tried:
        raise RunError("No window length gives a window with a shot: check windowing's distances.")
    # At each xmid every length holds (the longest's), each length's nearest window: its xmid and
    # its reading.
    xmids_m = [window.xmid_m for window in tried[max(tried)][0]]
    nearest = {
        window_receiver_count: [_nearest(readings, xmid_m) for xmid_m in xmids_m]
        for window_receiver_count, (_, readings) in tried.items()
    }
    compared = {
        window_receiver_count: [reading for _, reading in found]
        for window_receiver_count, found in nearest.items()
    }
    kept = choose_line_length(compared)
    verdicts = line_verdicts(compared)
    clean = {window_receiver_count: sum(found) for window_receiver_count, found in verdicts.items()}
    tied = sum(count == clean[kept] for count in clean.values()) > 1
    why = (
        f"clean at {clean[kept]} of {len(xmids_m)} windows compared, the most"
        f"{', the steadiest along the line of those tied' if tied else ''}"
    )
    lengths = tuple(
        TriedLength(
            window_receiver_count=window_receiver_count,
            windows=tuple(window_folder(xmid_m) for xmid_m, _ in nearest[window_receiver_count]),
            clean=tuple(verdicts[window_receiver_count]),
        )
        for window_receiver_count in sorted(nearest)
    )
    chosen = LineLength(
        window_receiver_count=kept, why=why, windows=tuple(tried[kept][0]), tried=lengths
    )
    return chosen, {count: readings for count, (_, readings) in tried.items()}


def at_length(
    processing: LineProcessing,
    profile: Profile,
    window_receiver_count: int,
    given: Collection[str] = (),
) -> LineProcessing:
    """`processing` with windows of `window_receiver_count` receivers; a passive line's segments
    sized to them (sized_slicing: the slowest wave crossing the window SEGMENT_CROSSINGS
    times), unless the user gave them (`given`, their settings' names: SliceSegments.<field>)."""
    sized = processing.replace(
        windowing=processing.windowing.replace(receiver_count=window_receiver_count)
    )
    if processing.mode != ProcessingMode.PASSIVE or gives(given, "SliceSegments"):
        return sized
    slicing = sized_slicing(
        window_receiver_count, profile, SignalLimits().min_group_velocity_m_per_s
    )
    return sized.replace(windows=with_step(sized.windows, slicing))


def with_step(pipeline: Pipeline, step: Step) -> Pipeline:
    """`pipeline` with `step` in place of its step of the same kind."""
    return pipeline.replace(
        steps=tuple(step if type(one) is type(step) else one for one in pipeline.steps)
    )


def slicing_choices(processing: LineProcessing, given: Collection[str] = ()) -> tuple[Choice, ...]:
    """A passive line's segments as at_length sized them, as the line's choices; none on a line
    of shots, nor where the user gave them (`given`, their settings' names)."""
    slicing = processing.windows.first(SliceSegments)
    if (
        processing.mode != ProcessingMode.PASSIVE
        or slicing is None
        or gives(given, "SliceSegments")
    ):
        return ()
    why = (
        f"the slowest wave ({SignalLimits().min_group_velocity_m_per_s:g} m/s) crossing the "
        f"window {SEGMENT_CROSSINGS:g} times, segments end to end"
    )
    return (
        Choice(
            setting="SliceSegments.segment_duration_s",
            value=f"{slicing.segment_duration_s:g}",
            why=why,
        ),
        Choice(
            setting="SliceSegments.segment_step_s", value=f"{slicing.segment_step_s:g}", why=why
        ),
    )


def read_images(
    processing: LineProcessing,
    profile: Profile,
    windows: list[Window],
    records: tuple[RecordOutcome, ...],
    run_folder: Path,
    folder: Path,
    workers: int,
    exclusions: Exclusions | None = None,
    stop: threading.Event | None = None,
) -> dict[float, RidgeReading]:
    """`windows` imaged from the run's preprocessed `records` into `folder`, the run's `exclusions`
    left out, each image read (paco.workflow.reading.read_ridge), by xmid; a window whose image
    failed reads no ridge."""
    folder.mkdir(parents=True, exist_ok=True)
    outcomes = process_windows(
        processing,
        profile,
        windows,
        records,
        folder,
        workers,
        records_folder=run_folder / RECORDS_FOLDER,
        exclusions=exclusions,
        stop=stop,
    )
    passive = processing.mode == ProcessingMode.PASSIVE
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
        readings[window.xmid_m] = read_ridge(image)
    return readings


def own_ranges(
    windows: Sequence[Window],
    profile: Profile,
    mode: ProcessingMode,
    readings: Mapping[float, RidgeReading],
    snrs: Mapping[str, Snrs],
    windowing: Windowing,
    exclusions: Exclusions | None = None,
    given: Collection[str] = (),
) -> tuple[list[Window], dict[str, tuple[Choice, ...]]]:
    """Each window with its own shot range (step 1), and its choices by folder (xmid_<x>). Active:
    its nearest shot past the near field of the longest wavelength its image's ridge resolves
    (`readings`, by xmid: at_xmid), its farthest where its own traces' SNR falls under
    reach_snr_db (`snrs`), else at the line's farthest. Passive-active: its shots one to two
    window lengths away. Passive: its records as built, no choice. A bound the user gave
    (`given`, their settings' names: windowing.min_distance_m, windowing.max_distance_m) is the
    line's at every window, no choice made for it; both given, the windows as built. A range that
    leaves a window no shot the run's `exclusions` keep leaves it the line's bounds, its
    `windowing`'s (the windows built with it)."""
    near_given = "windowing.min_distance_m" in given
    far_given = "windowing.max_distance_m" in given
    if mode == ProcessingMode.PASSIVE or (near_given and far_given):
        return list(windows), {}
    bin_m = _line_span(profile) / 15
    ranged: list[Window] = []
    choices: dict[str, tuple[Choice, ...]] = {}
    for window in windows:
        near, far = (
            _correlated(window, profile)
            if mode == ProcessingMode.PASSIVE_ACTIVE
            else _imaged(
                window, at_xmid(readings, window.xmid_m), snrs, bin_m, windowing.max_distance_m
            )
        )
        near = (windowing.min_distance_m, "the user's") if near_given else near
        far = (windowing.max_distance_m, "the user's") if far_given else far
        made = with_shot_range(window, profile, near[0], far[0])
        if not made.records or (
            exclusions is not None and apply_exclusions(made, exclusions, GEOMETRIES[mode]) is None
        ):
            why = f"the line's, as its own range, {_text(near[0])} to {_text(far[0])} m, holds no usable shot"
            made = window
            near, far = (windowing.min_distance_m, why), (windowing.max_distance_m, why)
        ranged.append(made)
        bounds = (
            ("windowing.min_distance_m", near, near_given),
            ("windowing.max_distance_m", far, far_given),
        )
        choices[window_folder(window.xmid_m)] = tuple(
            Choice(setting=setting, value=_text(bound_m), why=why)
            for setting, (bound_m, why), kept in bounds
            if not kept
        )
    return ranged, choices


def _imaged(
    window: Window,
    reading: RidgeReading | None,
    snrs: Mapping[str, Snrs],
    bin_m: float,
    line_far_m: float | None,
) -> tuple[Bound, Bound]:
    """An active window's bounds: its nearest shot from its image's `reading` (nearest_shot), its
    farthest from its own traces' SNR (farthest_shot), else `line_far_m`."""
    nearest_m = nearest_shot(reading) if reading is not None else None
    near = (
        (nearest_m, "half the longest wavelength in its image, beyond the near field")
        if nearest_m is not None
        else (None, "no ridge in its image")
    )
    reach_snr_db = SignalLimits().reach_snr_db
    indices = np.array(window.receiver_indices)
    own = [
        (snrs[name][0][indices], snrs[name][1][indices]) for name in window.records if name in snrs
    ]
    farthest_m = farthest_shot(own, reach_snr_db, bin_m) if own else None
    far = (
        (farthest_m, f"where its own traces' SNR falls under {reach_snr_db:g} dB")
        if farthest_m is not None
        else (line_far_m, f"the line's: its own traces' SNR never falls under {reach_snr_db:g} dB")
    )
    return near, far


def _correlated(window: Window, profile: Profile) -> tuple[Bound, Bound]:
    """A passive-active window's bounds: one and two window lengths from its middle."""
    span_m = _geometry(window, profile)[1]
    why = "one to two window lengths from its middle, the best range on synthetic lines"
    return (span_m, why), (2 * span_m, why)


def _text(bound_m: float | None) -> str:
    """A bound as a choice's value: "none" or its metres."""
    return "none" if bound_m is None else f"{bound_m:g}"


def _line_span(profile: Profile) -> float:
    """The line's length (m), its first receiver to its last."""
    positions_m = [receiver.x_m for receiver in profile.receivers]
    return max(positions_m) - min(positions_m)


def at_xmid[T](by_xmid: Mapping[float, T], xmid_m: float) -> T | None:
    """What `by_xmid` (by window xmid, m) holds for the window at `xmid_m`: the value of the xmid
    within sigpipe's XMID_MARGIN_M of it (an xmid read back from its window's folder is one);
    None where none is."""
    return next(
        (value for key_m, value in by_xmid.items() if abs(key_m - xmid_m) <= XMID_MARGIN_M), None
    )


def _nearest(readings: dict[float, RidgeReading], xmid_m: float) -> tuple[float, RidgeReading]:
    """The xmid and the reading of the window whose xmid is nearest `xmid_m`."""
    return min(readings.items(), key=lambda item: abs(item[0] - xmid_m))


def _traces(window: Window, passive: bool) -> int:
    """The traces each of a window's images is made of: its receivers (the fewest a record gives
    it), less a passive window's first, its virtual shot's source."""
    count = (
        min(len(kept) for kept in window.receiver_indices_by_record)
        if window.receiver_indices_by_record
        else len(window.receiver_indices)
    )
    return max(1, count - 1 if passive else count)


def _geometry(window: Window, profile: Profile) -> tuple[float | None, float]:
    """A window's receiver spacing (None: a single receiver, no spacing) and span (m), which bound
    the wavelengths its image resolves."""
    x_m = np.array([profile.receivers[i].x_m for i in window.receiver_indices])
    spacing_m = float(np.median(np.abs(np.diff(x_m)))) if x_m.size > 1 else None
    return spacing_m, float(abs(x_m[-1] - x_m[0]))


# The segments a passive window's line is sliced into: the slowest wave crosses the window this
# many times in one segment. On ge_passive_p1's tuning recordings (1001 to 1008), at 7 to 13
# receivers, each window's f-k selection its own (paco.workflow.passive), 5 crossings read clean at
# more xmids than 10 (0.38 against 0.22 on average; its check recordings 0.37 against 0.30), 10
# only at 7 receivers (0.37 against 0.32; 0.46 against 0.42) (step 4's probes).
SEGMENT_CROSSINGS = 5.0


def sized_slicing(
    window_receiver_count: int, profile: Profile, min_velocity_m_per_s: float
) -> SliceSegments:
    """Segments for windows of `window_receiver_count` receivers, end to end, as long as the
    slowest wave takes to cross such a window `SEGMENT_CROSSINGS` times, within a tenth of a second
    and the shortest record."""
    positions_m = sorted(receiver.x_m for receiver in profile.receivers)
    spacing_m = float(np.median(np.diff(positions_m))) if len(positions_m) > 1 else 0.0
    shortest_s = min(record.duration_s for record in profile.records)
    segment_s = min(
        max(
            round(
                SEGMENT_CROSSINGS * (window_receiver_count - 1) * spacing_m / min_velocity_m_per_s,
                2,
            ),
            0.1,
        ),
        shortest_s,
    )
    return SliceSegments(segment_duration_s=segment_s, segment_step_s=segment_s)


def ladder(window_receiver_counts: Sequence[int], line_receiver_count: int) -> tuple[int, ...]:
    """The window lengths of `window_receiver_counts` a line of `line_receiver_count` receivers
    tries, shortest first: those up to half its receivers, longer ones losing the lateral detail
    the line was shot for; a line too short for any, the shortest that fits it."""
    fits = sorted(count for count in window_receiver_counts if count <= line_receiver_count)
    return tuple(count for count in fits if count <= line_receiver_count // 2) or tuple(fits[:1])


def with_shot_range(
    window: Window,
    profile: Profile,
    min_distance_m: float | None,
    max_distance_m: float | None,
) -> Window:
    """`window` with the shots build_windows keeps at the bounds `min_distance_m` and
    `max_distance_m` (from its middle; None: no bound), the bounds recorded on it: a window's own
    shot range, its receivers and middle unchanged. Its receiver_indices_by_record go, made for
    its former records: exclusions are applied after it."""
    receivers = tuple(profile.receivers[i] for i in window.receiver_indices)
    records, acquisitions = window_shots(
        profile, receivers, window.xmid_m, min_distance_m, max_distance_m
    )
    return window.replace(
        records=tuple(records),
        acquisitions=tuple(acquisitions),
        receiver_indices_by_record=None,
        min_distance_m=min_distance_m,
        max_distance_m=max_distance_m,
    )


def window_range(
    window: Window,
    profile: Profile,
    reading: RidgeReading,
    own: Sequence[tuple[np.ndarray, np.ndarray]],
    threshold_db: float,
    bin_m: float,
    line_far_m: float | None,
    *,
    exclusions: Exclusions | None = None,
    geometry: Geometry = "per_record",
) -> Window:
    """`window` with its own shot range (with_shot_range): its nearest shot from its image's
    `reading` (nearest_shot), its farthest how far its own traces still carry the wave
    (farthest_shot, sigpipe's snr_reach on `own`, each of its records' offsets and SNRs at its
    receivers, binned every `bin_m` m), `line_far_m` where they never fall under `threshold_db`. A
    range that would leave it no shot the run's `exclusions` keep (its records shared as
    `geometry` shares them) leaves `window` as it is."""
    far_m = farthest_shot(own, threshold_db, bin_m) if own else None
    ranged = with_shot_range(
        window, profile, nearest_shot(reading), far_m if far_m is not None else line_far_m
    )
    return _kept(ranged, window, exclusions, geometry)


def passive_active_range(
    window: Window,
    profile: Profile,
    *,
    exclusions: Exclusions | None = None,
    geometry: Geometry = "shared",
) -> Window:
    """A passive-active `window` (its shots imaged through their correlations) with its own shot
    range (with_shot_range): its shots one to two window lengths from its middle, the best range
    on the step-1 library (its image worse there with nearer or farther shots). A range that
    would leave it no shot the run's `exclusions` keep (its records shared as `geometry` shares
    them) leaves `window` as it is."""
    x_m = [profile.receivers[i].x_m for i in window.receiver_indices]
    span_m = max(x_m) - min(x_m)
    return _kept(with_shot_range(window, profile, span_m, 2 * span_m), window, exclusions, geometry)


def _kept(
    ranged: Window, window: Window, exclusions: Exclusions | None, geometry: Geometry
) -> Window:
    """`ranged`, or `window` as it is where `ranged` holds no shot the run's `exclusions` keep."""
    usable = bool(ranged.records) and (
        exclusions is None or apply_exclusions(ranged, exclusions, geometry) is not None
    )
    return ranged if usable else window

"""The assistant's steps, in the order of PAC's Computing page for each method (STEPS), and the
rows of each: the values a set shows, a row each (rows), or those the user types (own_rows). A
row's settings are with_settings' (paco.assistant.settings), a step's kind by the step's name; a
row leaving a usual rule in force leaves its setting out. The rows are drawn from the line's facts
(line_facts)."""

from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Literal

from sigpipe.algorithms.acquisition.window_length import window_length_m
from sigpipe.applications.line.processing import ProcessingMode
from sigpipe.objects.acquisition.profile import Profile
from sigpipe.objects.model import Model
from sigpipe.objects.records.cone import Cone

from paco.assistant.line import MAX_DISTANCE_SETTING, MIN_DISTANCE_SETTING, ladder
from paco.assistant.muting import Candidate, estimate_cone, mute_candidates, mute_settings
from paco.assistant.settings import RECEIVER_COUNT_SETTING
from paco.assistant.slicing import (
    SEGMENT_DURATION_SETTING,
    SEGMENT_STEP_SETTING,
    segment_settings,
)
from paco.presets import preset

# A step the assistant asks, as PAC's Computing page names it.
type StepName = Literal[
    "window_length",
    "shots_used",
    "mute",
    "image_stacking",
    "correlation_stacking",
    "slicing",
    "segment_selection",
    "whitening",
    "normalization",
]
# Each method's steps, in the order of PAC's Computing page.
STEPS: Mapping[ProcessingMode, tuple[StepName, ...]] = {
    ProcessingMode.ACTIVE: ("window_length", "shots_used", "mute", "image_stacking"),
    ProcessingMode.PASSIVE_ACTIVE: ("window_length", "shots_used", "mute", "correlation_stacking"),
    ProcessingMode.PASSIVE: (
        "window_length",
        "slicing",
        "segment_selection",
        "whitening",
        "normalization",
        "correlation_stacking",
    ),
}
# Each step's title, as PAC's Computing page writes it.
STEP_TITLES: Mapping[StepName, str] = {
    "window_length": "Window length",
    "shots_used": "Shots used",
    "mute": "Mute",
    "image_stacking": "Image stacking",
    "correlation_stacking": "Correlation stacking",
    "slicing": "Slicing",
    "segment_selection": "Segment selection",
    "whitening": "Whitening",
    "normalization": "Normalization",
}
# The shortest window sigpipe's windowing takes (Windowing.receiver_count's bound), receivers.
MIN_WINDOW_RECEIVER_COUNT = 3
# An active line's shots used: the farthest at the line's reach (the usual rule), or at these
# fractions of the survey's reach (numerator, denominator); each crossed with the nearest at none
# or at these window lengths from the window's middle.
REACH_FRACTIONS = ((1, 8), (1, 4), (1, 2), (1, 1))
NEAREST_WINDOW_LENGTHS = (None, 0.5, 1.0)
# A passive-active line's: the nearest and the farthest shot in window lengths from the window's
# middle, the nearest under the farthest (1 to 2 the usual).
CORRELATED_NEAREST_WINDOW_LENGTHS = (0.0, 0.5, 1.0)
CORRELATED_FARTHEST_WINDOW_LENGTHS = (1.0, 2.0, 3.0, 4.0)
# A passive line's segments: the slowest wave crossing the window this many times in one.
SEGMENT_CROSSING_COUNTS = (3, 5, 7, 10, 15)
# Its segments selected by their f-k energy at these thresholds, or none.
SELECTION_THRESHOLDS = (0.05, 0.1, 0.2, 0.3, 0.4)
SELECTION_THRESHOLD_SETTING = "SelectionFK.threshold"
# The mutes, as their rows name them.
MUTE_LABELS: Mapping[Candidate, str] = {
    "none": "No mute",
    "standard": "Standard",
    "wider": "Wider cone",
    "cone": "Cone",
    "tight": "Tight cone",
}
# The kinds a step's rows offer, by step (None: the step left out), as their rows name them.
KIND_LABELS: Mapping[StepName, Mapping[str | None, str]] = {
    "image_stacking": {
        "StackImagesLinear": "Linear",
        "StackImagesRoot": "Root",
        "StackImagesRidgeEntropy": "Ridge entropy",
    },
    "correlation_stacking": {
        "StackPhaseWeighted": "Phase-weighted",
        "StackLinear": "Linear",
        "StackRoot": "Root",
    },
    "whitening": {
        None: "Off",
        "WhitenOnebit": "One-bit",
        "WhitenOnebitApodized": "One-bit tapered",
    },
    "normalization": {None: "Off", "NormalizeOnebit": "One-bit"},
}


# The settings each step's rows set, by name, or by holder (a name's part before its dot): a step
# any of whose settings the user gives is theirs, asked no more (step_of).
STEP_SETTINGS: Mapping[StepName, frozenset[str]] = {
    "window_length": frozenset({RECEIVER_COUNT_SETTING}),
    "shots_used": frozenset({MIN_DISTANCE_SETTING, MAX_DISTANCE_SETTING}),
    "mute": frozenset({"Mute"}),
    "image_stacking": frozenset({"image_stacking"}),
    "correlation_stacking": frozenset({"correlation_stacking"}),
    "slicing": frozenset({"SliceSegments"}),
    "segment_selection": frozenset({"segment_selection", "SelectionFK"}),
    "whitening": frozenset({"whitening"}),
    "normalization": frozenset({"normalization"}),
}


class Row(Model):
    """A row of a step's set: its `label` and its `detail`, a few words each, as the set shows
    them, and its `settings` (with_settings' names): those of the step, a usual rule it leaves in
    force left out."""

    label: str
    detail: str
    settings: dict[str, object]


class LineFacts(Model):
    """What a line's rows are drawn from: its method (`mode`), its receivers (their count, spacing
    and positions along the line, m), the farthest a shot lies from a receiver (`survey_reach_m`;
    None without shots, a passive line), the surface waves' cone of its gathers (None: too few
    traces to read it, or no shot), its records' sampling and the shortest of them, s."""

    mode: ProcessingMode
    receiver_count: int
    receiver_spacing_m: float
    receiver_positions_m: tuple[float, ...]
    survey_reach_m: float | None
    cone: Cone | None
    sampling_frequency_hz: float
    shortest_record_s: float


def line_facts(profile: Profile, profile_folder: Path, mode: ProcessingMode) -> LineFacts:
    """The facts of `profile`'s line (its records' files in `profile_folder`) processed in
    `mode`: its cone read from its gathers as the mode's preset processes them (estimate_cone),
    none on a passive line."""
    receivers_x_m = [receiver.x_m for receiver in profile.receivers]
    sources_x_m = [record.source.x_m for record in profile.records if record.source is not None]
    shot = mode != ProcessingMode.PASSIVE and bool(sources_x_m)
    reach_m = (
        max(abs(one - source) for one in receivers_x_m for source in sources_x_m) if shot else None
    )
    return LineFacts(
        mode=mode,
        receiver_count=len(profile.receivers),
        receiver_spacing_m=profile.receiver_spacing_m,
        receiver_positions_m=tuple(receivers_x_m),
        survey_reach_m=reach_m,
        cone=estimate_cone(preset(mode), profile, profile_folder) if shot else None,
        sampling_frequency_hz=profile.records[0].sampling_frequency_hz,
        shortest_record_s=min(record.duration_s for record in profile.records),
    )


def rows(step: StepName, line: LineFacts, kept: Mapping[str, object]) -> tuple[Row, ...]:
    """The rows of `step`'s set on `line`, with the settings `kept` at the steps before (the
    window length's: the preset's until kept)."""
    length_m = _kept_length_m(line, kept)
    match step:
        case "window_length":
            return tuple(_length_row(count, line) for count in ladder(line.receiver_count))
        case "shots_used" if line.mode == ProcessingMode.PASSIVE_ACTIVE:
            return tuple(
                _correlated_row(nearest, farthest, length_m)
                for nearest in CORRELATED_NEAREST_WINDOW_LENGTHS
                for farthest in CORRELATED_FARTHEST_WINDOW_LENGTHS
                if nearest < farthest
            )
        case "shots_used":
            found = (
                _shots_row(fraction, nearest, line, length_m)
                for fraction in (None, *REACH_FRACTIONS)
                for nearest in NEAREST_WINDOW_LENGTHS
            )
            return tuple(row for row in found if _nearest_below_farthest(row.settings))
        case "mute":
            candidates = mute_candidates(line.cone, line.sampling_frequency_hz)
            return tuple(
                Row(
                    label=MUTE_LABELS[name],
                    detail=_velocities(mute.min_velocity_m_per_s, mute.max_velocity_m_per_s)
                    if mute is not None
                    else "every arrival kept",
                    settings={} if mute is None else {**mute_settings(mute)},
                )
                for name, mute in candidates.items()
            )
        case "slicing":
            return tuple(
                _slicing_row(segment_settings(length_m, line.shortest_record_s, crossings))
                for crossings in SEGMENT_CROSSING_COUNTS
            )
        case "segment_selection":
            return (
                Row(label="Off", detail="every segment kept", settings={step: None}),
                *(_selection_row(threshold) for threshold in SELECTION_THRESHOLDS),
            )
        case "image_stacking" | "correlation_stacking" | "whitening" | "normalization":
            return tuple(
                Row(label=label, detail="", settings={step: kind})
                for kind, label in KIND_LABELS[step].items()
            )


def step_of(name: str) -> StepName | None:
    """The step whose rows set setting `name` (STEP_SETTINGS); None for one no step asks."""
    holder = name.partition(".")[0]
    return next(
        (step for step, names in STEP_SETTINGS.items() if name in names or holder in names), None
    )


def given_row(step: StepName, line: LineFacts, settings: Mapping[str, object]) -> Row:
    """`step`'s row as the user gave it, said with the settings in force on `line` (`settings`:
    those kept and given): "yours" and what runs, its own settings none (those given stand over
    every row)."""
    match step:
        case "window_length":
            count = _number(settings[RECEIVER_COUNT_SETTING])
            assert count is not None  # given: the step's one setting
            length = _length_row(int(count), line)
            return Row(label=f"yours, {length.label}", detail=length.detail, settings={})
        case "shots_used":
            what = _shots(settings)
        case "mute":
            what = _velocities(
                _number(settings.get("Mute.min_velocity_m_per_s")),
                _number(settings.get("Mute.max_velocity_m_per_s")),
            )
        case "slicing":
            duration_s = _number(settings.get(SEGMENT_DURATION_SETTING))
            what = "your segments" if duration_s is None else f"{duration_s:g} s"
        case "segment_selection":
            threshold = _number(settings.get(SELECTION_THRESHOLD_SETTING))
            what = (
                "Off"
                if step in settings and settings[step] is None
                else "your selection"
                if threshold is None
                else f"threshold {threshold:g}"
            )
        case "image_stacking" | "correlation_stacking" | "whitening" | "normalization":
            kind = settings.get(step)
            what = KIND_LABELS[step].get(kind if isinstance(kind, str) else None, str(kind))
    return Row(label=f"yours, {what}", detail="", settings={})


def own_rows(
    step: StepName, values: Sequence[float | str], line: LineFacts, kept: Mapping[str, object]
) -> tuple[Row, ...]:
    """The rows of `step`'s set on `line` at the user's own `values`, with the settings `kept` at
    the steps before: window lengths (receivers, up to half the line), the farthest shot's
    distances (m, no nearest shot), segments' durations (s), selection thresholds, or the rows'
    names (a mute, a stacking, a whitening, a normalization, whatever the case). ValueError,
    saying what fits, for a value that does not."""
    match step:
        case "window_length":
            most = max(line.receiver_count // 2, ladder(line.receiver_count)[0])
            counts = _numbers(
                values,
                lambda count: count.is_integer() and MIN_WINDOW_RECEIVER_COUNT <= count <= most,
                f"A window length is a number of receivers from {MIN_WINDOW_RECEIVER_COUNT} to "
                f"{most} (half the line).",
            )
            return tuple(_length_row(int(count), line) for count in counts)
        case "shots_used":
            farthest_m = _numbers(
                values, lambda one: one > 0, "A farthest shot is a distance in metres, over 0."
            )
            return tuple(_farthest_row(one) for one in farthest_m)
        case "slicing":
            shortest_s = line.shortest_record_s
            durations_s = _numbers(
                values,
                lambda one: 0 < one <= shortest_s,
                f"A segment lasts over 0 s, at most {shortest_s:g} s (the shortest record).",
            )
            return tuple(
                _slicing_row({SEGMENT_DURATION_SETTING: one, SEGMENT_STEP_SETTING: one})
                for one in durations_s
            )
        case "segment_selection":
            thresholds = _numbers(
                values, lambda one: 0 < one <= 1, "A selection threshold is over 0, at most 1."
            )
            return tuple(_selection_row(one) for one in thresholds)
        case "mute" | "image_stacking" | "correlation_stacking" | "whitening" | "normalization":
            named = {row.label.casefold(): row for row in rows(step, line, kept)}
            if any(str(value).casefold() not in named for value in values):
                names = ", ".join(row.label for row in named.values())
                raise ValueError(f"A {STEP_TITLES[step].lower()} is one of {names}.")
            return tuple(named[str(value).casefold()] for value in values)


def _numbers(
    values: Sequence[float | str], fits: Callable[[float], bool], what_fits: str
) -> list[float]:
    """`values` as numbers, written as such or as text, each one `fits` takes. ValueError saying
    `what_fits` for any other."""
    numbers: list[float] = []
    for value in values:
        try:
            number = float(value)
        except ValueError:
            raise ValueError(what_fits) from None
        if not fits(number):
            raise ValueError(what_fits)
        numbers.append(number)
    return numbers


def _number(value: object) -> float | None:
    """`value` as a number; None for none."""
    return float(value) if isinstance(value, float | int) else None


def _kept_length_m(line: LineFacts, kept: Mapping[str, object]) -> float:
    """The window length kept, m: the preset's until kept."""
    count = kept.get(RECEIVER_COUNT_SETTING, preset(line.mode).windowing.receiver_count)
    assert isinstance(count, int)
    return window_length_m(count, line.receiver_spacing_m)


def _metres(value_m: float) -> str:
    return f"{value_m:.3g} m"


def _velocities(low_m_per_s: float | None, high_m_per_s: float | None) -> str:
    low = "0" if low_m_per_s is None else f"{low_m_per_s:,.0f}"
    high = "any" if high_m_per_s is None else f"{high_m_per_s:,.0f}"
    return f"{low} to {high} m/s"


def _length_row(count: int, line: LineFacts) -> Row:
    return Row(
        label=f"{count} receivers",
        detail=_metres(window_length_m(count, line.receiver_spacing_m)),
        settings={RECEIVER_COUNT_SETTING: count},
    )


def _shots_row(
    fraction: tuple[int, int] | None, nearest: float | None, line: LineFacts, length_m: float
) -> Row:
    """An active line's row: the farthest shot at `fraction` of the survey's reach (None: at the
    line's, the usual rule), the nearest at `nearest` window lengths from the window's middle
    (None: none)."""
    settings: dict[str, object] = {
        MIN_DISTANCE_SETTING: None if nearest is None else nearest * length_m
    }
    if fraction is None:
        farthest = "Usual reach"
    else:
        assert line.survey_reach_m is not None
        numerator, denominator = fraction
        settings[MAX_DISTANCE_SETTING] = line.survey_reach_m * numerator / denominator
        farthest = "Whole reach" if numerator == denominator else f"{numerator}/{denominator} reach"
    near = "no nearest" if nearest is None else f"nearest {nearest:g} window"
    return Row(label=f"{farthest}, {near}", detail=_shots(settings), settings=settings)


def _nearest_below_farthest(settings: Mapping[str, object]) -> bool:
    """Whether a row's nearest shot lies below its farthest, where it sets both."""
    nearest, farthest = settings.get(MIN_DISTANCE_SETTING), settings.get(MAX_DISTANCE_SETTING)
    if not isinstance(nearest, float | int) or not isinstance(farthest, float | int):
        return True
    return nearest < farthest


def _correlated_row(nearest: float, farthest: float, length_m: float) -> Row:
    """A passive-active line's row: shots `nearest` to `farthest` window lengths from the window's
    middle."""
    settings: dict[str, object] = {
        MIN_DISTANCE_SETTING: nearest * length_m if nearest > 0 else None,
        MAX_DISTANCE_SETTING: farthest * length_m,
    }
    return Row(
        label=f"{nearest:g} to {farthest:g} windows", detail=_shots(settings), settings=settings
    )


def _farthest_row(farthest_m: float) -> Row:
    settings: dict[str, object] = {MIN_DISTANCE_SETTING: None, MAX_DISTANCE_SETTING: farthest_m}
    return Row(label=f"Up to {_metres(farthest_m)}", detail=_shots(settings), settings=settings)


def _shots(settings: Mapping[str, object]) -> str:
    """A row's shots as its detail says them: from the nearest to the farthest, m."""
    nearest = _number(settings.get(MIN_DISTANCE_SETTING))
    farthest = _number(settings.get(MAX_DISTANCE_SETTING))
    start = "0 m" if nearest is None else _metres(nearest)
    end = "the line's reach" if farthest is None else _metres(farthest)
    return f"{start} to {end}"


def _slicing_row(settings: Mapping[str, float]) -> Row:
    duration_s = settings[SEGMENT_DURATION_SETTING]
    return Row(label=f"{duration_s:g} s", detail="segments end to end", settings=dict(settings))


def _selection_row(threshold: float) -> Row:
    return Row(
        label=f"Threshold {threshold:g}",
        detail="by f-k energy",
        settings={SELECTION_THRESHOLD_SETTING: threshold},
    )

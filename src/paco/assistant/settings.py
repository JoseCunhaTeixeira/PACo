"""The settings of a profile's processing as the assistant sets them, for the whole profile: a flat
mapping "<holder>.<field>": value, the holder the profile's windowing (windowing), a step of the
mode's preset by its kind (DispersionPhaseShift) or one PAC's pages add to the records where the
preset has none (Shift, Mute, FilterIIR), the inversion's prior (prior: FreeLayers) or its
sampling (sampling); and a step's kind by the step's name (KIND_CHOICES: "image_stacking":
"StackImagesRoot"; None leaves the step out); the rows a user keeps and the settings they give
alike. with_settings applies them to the mode's preset, each kept for the whole profile;
settings_schema says what each takes, its preset value and, where the assistant asks it or a usual
rule sets it unless it is given, where."""

import json
from collections.abc import Collection, Mapping
from typing import Annotated, Literal, get_args

from pydantic import Field, TypeAdapter, ValidationError
from sigpipe.algorithms.acquisition.window_length import window_receiver_count
from sigpipe.applications.profile.processing import ProcessingMode, ProfileProcessing
from sigpipe.objects.explaining import did_you_mean, explain_errors, keys
from sigpipe.objects.inversion.inversion import FreeLayers, Sampling
from sigpipe.objects.model import Model
from sigpipe.pipelines.pipeline import Pipeline, SigpipeStep
from sigpipe.pipelines.step import Step
from sigpipe.pipelines.steps.dispersion import (
    DispersionPhaseShift,
    StackImagesLinear,
    StackImagesRidgeEntropy,
    StackImagesRoot,
)
from sigpipe.pipelines.steps.files import Plot, Save
from sigpipe.pipelines.steps.records import (
    FilterIIR,
    Mute,
    NormalizeOnebit,
    SelectionFK,
    Shift,
    StackLinear,
    StackPhaseWeighted,
    StackRoot,
    WhitenOnebit,
    WhitenOnebitApodized,
)

from paco.assistant.choices import choices
from paco.presets import preset

# The layers the data choose, each bound left out found from the window's curve, Vp/Vs sigpipe's
# 1.77 (mode 0's fit barely tells one ratio from another); sigpipe's sampling. All sigpipe's
# defaults: on the tuning profiles, the chains of 466 of 478 windows converged, the other 12 (thin
# layers: too few independent samples) once run twice as long.
PRIOR = FreeLayers()
SAMPLING = Sampling()

# Where a setting the user does not give is set, by a step's row or a usual rule: once for the
# whole profile (every processing setting: every record and window on the same), or at each window
# (its inversion's).
type Chosen = Literal["profile", "window"]

# The steps writing a unit's files, which the run reads and PAC shows: none of their settings is
# the user's.
FILE_STEPS = (Save, Plot)
# The steps PAC's pages add to a profile's records where its preset has none, in the order they add
# them: a trigger's shift, a muting, a filter.
ADDED_STEPS: tuple[type[Step], ...] = (Shift, Mute, FilterIIR)
# Each step whose kind may be set, by the step's name as the assistant asks it: the kinds it may
# be. A kind set takes the place of the processing's step of these kinds (the same kind keeps its
# fields, another takes sigpipe's defaults); None leaves the step out.
KIND_CHOICES: dict[str, tuple[type[Step], ...]] = {
    "image_stacking": (StackImagesLinear, StackImagesRoot, StackImagesRidgeEntropy),
    "correlation_stacking": (StackPhaseWeighted, StackLinear, StackRoot),
    "whitening": (WhitenOnebit, WhitenOnebitApodized),
    "normalization": (NormalizeOnebit,),
    "segment_selection": (SelectionFK,),
}
# The settings the assistant fixes, left out of the schema: the waves it picks, Rayleigh waves
# (PAC's).
FIXED = frozenset({"DispersionPhaseShift.wave_type"})
# Where each setting a step's rows or a usual rule set unless given is set (the window length and
# the shots used, the trigger and mute, a passive profile's segments, selection, whitening,
# normalization and stacking, the images' band and grid, each window's inversion), by name.
CHOSEN_AT: dict[str, Chosen] = {
    "windowing.receiver_count": "profile",
    "windowing.min_distance_m": "profile",
    "windowing.max_distance_m": "profile",
    **dict.fromkeys(KIND_CHOICES, "profile"),
    "Shift.trigger_time_s": "profile",
    **{f"Mute.{field}": "profile" for field in keys(Mute)},
    "SliceSegments.segment_duration_s": "profile",
    "SliceSegments.segment_step_s": "profile",
    "SelectionFK.threshold": "profile",
    "SelectionFK.min_velocity_m_per_s": "profile",
    "SelectionFK.max_velocity_m_per_s": "profile",
    "DispersionPhaseShift.min_frequency_hz": "profile",
    "DispersionPhaseShift.max_frequency_hz": "profile",
    "DispersionPhaseShift.min_velocity_m_per_s": "profile",
    "DispersionPhaseShift.max_velocity_m_per_s": "profile",
    "prior.min_shear_velocity_m_per_s": "window",
    "prior.max_shear_velocity_m_per_s": "window",
    "prior.min_depth_m": "window",
    "prior.max_depth_m": "window",
    "sampling.iteration_count": "window",
}
# A window's receivers, and its length in metres, which a user may give instead (in_receivers).
RECEIVER_COUNT_SETTING = "windowing.receiver_count"
LENGTH_SETTING = "windowing.length_m"
# A window's length as a user may give it, m.
_LENGTH = TypeAdapter(Annotated[float, Field(gt=0, allow_inf_nan=False)])
# What settings_schema says of the length, beside the receivers: no preset, the receivers' being
# the profile's spacing apart.
_LENGTH_ENTRY: dict[str, object] = {
    "type": "number",
    "exclusiveMinimum": 0,
    "description": "instead of windowing.receiver_count: a window's length from its first "
    "receiver to its last, m, run with the receivers it spans",
    "preset": None,
    "chosen": CHOSEN_AT[RECEIVER_COUNT_SETTING],
}
# sigpipe's steps, by kind.
STEP_KINDS = frozenset(kind.__name__ for kind in get_args(SigpipeStep))


# The holders of the inversion's settings, which leave a profile's processing as it is.
INVERSION_HOLDERS = frozenset({"prior", "sampling"})


class ProfileSettings(Model):
    """A profile's settings: the mode's preset with the settings set (`processing`), the inversion's
    prior and sampling with theirs, and those settings as given (`given`: <holder>.<field>, its
    value as text), each kept for the whole profile."""

    processing: ProfileProcessing
    prior: FreeLayers
    sampling: Sampling
    given: dict[str, str]


def start_of(mode: ProcessingMode) -> ProfileProcessing:
    """The processing the assistant starts a profile in `mode` from: the preset (paco.presets), its
    images' band and phase velocities the choices' (choices.yaml), never given: the usual rules
    still cut the band to the records' usable band (cap_band)."""
    images = choices()
    return _applied(
        preset(mode),
        DispersionPhaseShift.__name__,
        {
            "min_frequency_hz": images.image_min_frequency_hz,
            "max_frequency_hz": images.image_max_frequency_hz,
            "min_velocity_m_per_s": images.image_min_velocity_m_per_s,
            "max_velocity_m_per_s": images.image_max_velocity_m_per_s,
        },
    )


def with_settings(mode: ProcessingMode, settings: Mapping[str, object]) -> ProfileSettings:
    """The processing the assistant starts a profile in `mode` from (start_of) and the inversion's
    prior and sampling (PRIOR and SAMPLING), with `settings` ("<holder>.<field>": value) for the
    whole profile, each value checked by sigpipe's model of its holder; a step PAC's pages add
    inserted where they insert it (_inserted). ValueError, a line a problem: a setting the
    assistant fixes (FIXED), an unknown holder or field, a step of another kind than the preset's
    (its steps are fixed), a value sigpipe refuses, a new step missing a required field."""
    processing, prior, sampling = start_of(mode), PRIOR, SAMPLING
    holders = _holders(mode)
    problems: list[str] = []
    fields: dict[str, dict[str, object]] = {}
    for name, value in settings.items():
        holder, _, field = name.partition(".")
        if name in FIXED:
            problems.append(f"{name}: fixed by the assistant, which picks Rayleigh waves.")
        elif name in KIND_CHOICES:
            try:
                processing = _with_kind(processing, name, value, mode)
            except ValueError as problem:
                problems.append(str(problem))
        elif holder in holders:
            fields.setdefault(holder, {})[field] = value
        else:
            problems.append(_unknown(name, mode, holders))
    # In the holders' order: the steps PAC's pages add inserted in theirs, whatever the user's.
    for holder, current in holders.items():
        if holder not in fields:
            continue
        given = fields[holder]
        try:
            if holder == "prior":
                prior = _set(prior, given)
            elif holder == "sampling":
                sampling = _set(sampling, given)
            else:
                processing = _applied(processing, holder, given)
        except ValidationError as error:
            problems += explain_errors(error, _kind(current), holder)
        except ValueError as problem:  # a step a kind set left out
            problems.append(str(problem))
    if problems:
        raise ValueError(
            f"The settings do not fit the '{mode}' processing:\n"
            + "\n".join(f"- {problem}" for problem in problems)
        )
    return ProfileSettings(
        processing=processing,
        prior=prior,
        sampling=sampling,
        given={name: _text(value) for name, value in settings.items()},
    )


def _with_kind(
    processing: ProfileProcessing, name: str, kind: object, mode: ProcessingMode
) -> ProfileProcessing:
    """`processing` with the step `name` (KIND_CHOICES) of `kind` (a kind's name, None: left out)
    in the place of its step of those kinds. ValueError for a kind not of the step's, or a
    processing holding no such step."""
    choices = KIND_CHOICES[name]
    names = [one.__name__ for one in choices]
    step_name = name.replace("_", " ")
    if kind is not None and kind not in names:
        raise ValueError(f"{name}: {kind} is no {step_name}; one of {', '.join(names)}.")
    steps = (*processing.records.steps, *processing.windows.steps)
    if not any(isinstance(step, choices) for step in steps):
        raise ValueError(f"{name}: the {mode} processing has no {step_name} step.")

    def placed(step: Step) -> tuple[Step, ...]:
        if not isinstance(step, choices):
            return (step,)
        if kind is None:
            return ()
        return (step if type(step).__name__ == kind else choices[names.index(str(kind))](),)

    return processing.replace(
        records=processing.records.replace(
            steps=tuple(one for step in processing.records.steps for one in placed(step))
        ),
        windows=processing.windows.replace(
            steps=tuple(one for step in processing.windows.steps for one in placed(step))
        ),
    )


def gives(given: Collection[str], holder: str) -> bool:
    """Whether the settings given, `given` (their names, <holder>.<field>), set a field of
    `holder` (windowing, a step's kind as Mute, prior, sampling)."""
    return any(setting.partition(".")[0] == holder for setting in given)


def applied(processing: ProfileProcessing, settings: Mapping[str, object]) -> ProfileProcessing:
    """`processing` with the profile's `settings` ("<holder>.<field>": value): its windowing's,
    those of each of its steps of a kind, a step PAC's pages add (ADDED_STEPS) inserted where they
    add it when it holds none, in their order. ValidationError for a value sigpipe refuses,
    ValueError for a holder it has none of."""
    fields: dict[str, dict[str, object]] = {}
    for name, value in settings.items():
        holder, _, field = name.partition(".")
        fields.setdefault(holder, {})[field] = value
    added = [kind.__name__ for kind in ADDED_STEPS]
    for holder in sorted(fields, key=lambda one: added.index(one) if one in added else -1):
        processing = _applied(processing, holder, fields[holder])
    return processing


def _applied(
    processing: ProfileProcessing, holder: str, given: Mapping[str, object]
) -> ProfileProcessing:
    """`processing` with the fields `given` of `holder`: its windowing's, each of its steps of that
    kind, or the step PAC's pages add (ADDED_STEPS) inserted where they add it, when it holds none
    (ValidationError for a value sigpipe refuses, ValueError for another holder)."""
    if holder == "windowing":
        return processing.replace(windowing=_set(processing.windowing, given))
    steps = (*processing.records.steps, *processing.windows.steps)
    if any(type(step).__name__ == holder for step in steps):
        return processing.replace(
            records=_set_steps(processing.records, holder, given),
            windows=_set_steps(processing.windows, holder, given),
        )
    kind = next((one for one in ADDED_STEPS if one.__name__ == holder), None)
    if kind is None:
        raise ValueError(f"{holder}: the profile's processing has no such step.")
    return processing.replace(records=_inserted(processing.records, kind.model_validate(given)))


def settings_schema(mode: ProcessingMode) -> dict[str, dict[str, object]]:
    """Each setting a user may give in `mode`, by name (<holder>.<field>): its JSON Schema as
    sigpipe's model of its holder has it (its type, its bounds, its unit in its description), its
    value in the mode's preset (`preset`; a step PAC's pages add, its value once added) and, where
    a step's rows or a usual rule set it unless it is given, where (`chosen`: profile or window).
    The preset's values the profile's start's (start_of)."""
    schema: dict[str, dict[str, object]] = {}
    for holder, current in _holders(mode).items():
        kind = _kind(current)
        properties = kind.model_json_schema()["properties"]
        values = {} if isinstance(current, type) else current.model_dump(mode="json")
        for field in keys(kind):
            name = f"{holder}.{field}"
            if name in FIXED:
                continue
            entry = {key: one for key, one in properties[field].items() if key != "title"}
            default = entry.pop("default", None)
            entry["preset"] = values.get(field, default)
            if name in CHOSEN_AT:
                entry["chosen"] = CHOSEN_AT[name]
            schema[name] = entry
            if name == RECEIVER_COUNT_SETTING:
                schema[LENGTH_SETTING] = _LENGTH_ENTRY
    processing = preset(mode)
    for name, kinds in KIND_CHOICES.items():
        held = [
            type(step).__name__
            for step in (*processing.records.steps, *processing.windows.steps)
            if isinstance(step, kinds)
        ]
        if held:
            schema[name] = {
                "enum": [*(one.__name__ for one in kinds), None],
                "description": f"the {name.replace('_', ' ')} step's kind; null: left out",
                "preset": held[0],
                "chosen": CHOSEN_AT[name],
            }
    return schema


def in_receivers(settings: Mapping[str, object], receiver_spacing_m: float) -> dict[str, object]:
    """The user's `settings` with a window's length in metres (LENGTH_SETTING) given as the
    receivers it spans `receiver_spacing_m` apart (RECEIVER_COUNT_SETTING), in its place: sigpipe's
    window_receiver_count. ValueError, naming LENGTH_SETTING: both given, a length not a positive
    finite number (a bool, which pydantic reads as 1, neither), one off the receivers' spacing."""
    if LENGTH_SETTING not in settings:
        return dict(settings)
    if RECEIVER_COUNT_SETTING in settings:
        raise ValueError(
            f"{LENGTH_SETTING} and {RECEIVER_COUNT_SETTING} give the same window: one, not both."
        )
    value = settings[LENGTH_SETTING]
    if isinstance(value, bool):
        raise ValueError(f"{LENGTH_SETTING}: a length in metres, not {value}.")
    try:
        receiver_count = window_receiver_count(_LENGTH.validate_python(value), receiver_spacing_m)
    except ValidationError as error:  # a ValueError too: first
        raise ValueError(f"{LENGTH_SETTING}: {error.errors()[0]['msg']}. Got {value!r}.") from None
    except ValueError as error:
        raise ValueError(f"{LENGTH_SETTING}: {error}") from None
    return {
        RECEIVER_COUNT_SETTING if name == LENGTH_SETTING else name: (
            receiver_count if name == LENGTH_SETTING else one
        )
        for name, one in settings.items()
    }


def _holders(mode: ProcessingMode) -> dict[str, Model | type[Step]]:
    """What holds the settings a user may give in `mode`, by holder: the profile's windowing, the
    first step of each kind of the preset's records and windows (its file steps aside), each step
    PAC's pages add that it lacks (a kind, to build), the inversion's prior and its sampling."""
    processing = start_of(mode)
    holders: dict[str, Model | type[Step]] = {"windowing": processing.windowing}
    for step in (*processing.records.steps, *processing.windows.steps):
        if not isinstance(step, FILE_STEPS):
            holders.setdefault(type(step).__name__, step)
    # PAC's pages offer a trigger's shift and a muting where the records are shots, a filter in
    # every mode.
    added = (FilterIIR,) if mode == ProcessingMode.PASSIVE else ADDED_STEPS
    for kind in added:
        holders.setdefault(kind.__name__, kind)
    return holders | {"prior": PRIOR, "sampling": SAMPLING}


def _kind(holder: Model | type[Step]) -> type[Model]:
    """The kind of `holder` (_holders): its class, or itself where it is one."""
    return holder if isinstance(holder, type) else type(holder)


def _unknown(name: str, mode: ProcessingMode, holders: Mapping[str, Model | type[Step]]) -> str:
    """Why setting `name` is refused, its holder none of `holders`: a step of sigpipe's the
    `mode` processing does not run (its steps are fixed), or no holder at all."""
    holder = name.partition(".")[0]
    held = ", ".join(one for one, current in holders.items() if keys(_kind(current)))
    if holder in STEP_KINDS:
        return (
            f"{name}: the {mode} processing has no {holder} step; its settings are those of {held}."
        )
    suggested = did_you_mean(name, list(settings_schema(mode)))
    return f"{name}: unknown setting. A setting is <holder>.<field>, of {held}.{suggested}"


def _set[M: Model](model: M, given: Mapping[str, object]) -> M:
    """`model` with the fields `given`, checked by its kind (ValidationError, an unknown field
    among its problems)."""
    values = {name: getattr(model, name) for name in type(model).model_fields}
    return type(model).model_validate(values | dict(given))


def _set_steps(steps: Pipeline, kind: str, given: Mapping[str, object]) -> Pipeline:
    """`steps` with the fields `given` set in each of its steps of `kind` (a kind's name)."""
    return steps.replace(
        steps=tuple(
            _set(step, given) if type(step).__name__ == kind else step for step in steps.steps
        )
    )


def _inserted(records: Pipeline, step: Step) -> Pipeline:
    """`records` with `step`, which PAC's pages add, where they add it (its processingOf): a
    Shift first, another step just before the first Save, last without one."""
    steps = records.steps
    saves = [index for index, one in enumerate(steps) if isinstance(one, Save)]
    at = 0 if isinstance(step, Shift) else (saves[0] if saves else len(steps))
    return records.replace(steps=(*steps[:at], step, *steps[at:]))


def _text(value: object) -> str:
    """A setting's value as text, as given: a string as it is, any other value as JSON writes
    it."""
    return value if isinstance(value, str) else json.dumps(value)

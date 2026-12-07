import json
from pathlib import Path

import pytest
from pydantic import BaseModel, TypeAdapter, ValidationError
from sigpipe.algorithms.picking.dispersion.tracking import PickingParameters
from sigpipe.algorithms.presets import (
    ActivePreset,
    PassivePreset,
    Preset,
    PresetError,
    make_preset,
    override_schema,
    resolve_preset,
    schema_size,
    transformer_kwargs,
)
from sigpipe.algorithms.registries import WHITENING_METHODS
from sigpipe.base.explaining import explain_errors
from sigpipe.objects.acquisition import LinearAcquisition
from sigpipe.objects.inversion import FixedLayers, Sampling
from sigpipe.objects.profile import Profile
from sigpipe.objects.stream import Stream
from sigpipe.objects.window import Windowing
from sigpipe.transformers import Filter, Load, Slice

# PAC's form defaults (ActiveConfigForm.tsx and PassiveConfigForm.tsx): the shots' distances left
# out, none (the nearest from 0, the farthest at any distance).
# PACo's window length is 5 receivers, where PAC's form has 3.
WINDOWING_DEFAULTS = {"length": 5, "step": 1, "min_distance": None, "max_distance": None}
DISPERSION_DEFAULTS = {
    "min_frequency": 0.0,
    "max_frequency": 100.0,
    "min_velocity": 1.0,
    "max_velocity": 1_000.0,
    "velocity_count": 1_000,
}

ACTIVE_DEFAULTS = {
    "mode": "active",
    "windowing": WINDOWING_DEFAULTS,
    # Each record's own, from its file, applied with the muting on (the trigger is part of it).
    "trigger": {"trigger_time": None},
    "muting": {"method": "none"},
    "filtering": {"method": "none"},
    "dispersion": DISPERSION_DEFAULTS,
    "image_stacking": {"method": "linear"},
}

# PAC's passive-active form: the active one, and the stacking of the shots' correlations.
PASSIVE_ACTIVE_DEFAULTS = {
    "mode": "passive-active",
    "windowing": WINDOWING_DEFAULTS,
    "trigger": {"trigger_time": None},
    "muting": {"method": "none"},
    "filtering": {"method": "none"},
    "stacking": {"method": "phase_weighted", "coherence_power": 2},
    "dispersion": DISPERSION_DEFAULTS,
}

# The passive defaults: 1 s segments end to end, the fk selection always on (0.2), whitened and
# normalized one-bit, the correlations stacked phase-weighted (power 2).
# No muting on a passive line, nor its trigger: no shot for a velocity to count from.
PASSIVE_DEFAULTS = {
    "mode": "passive",
    "windowing": WINDOWING_DEFAULTS,
    "filtering": {"method": "none"},
    "slicing": {"segment_duration": 1.0, "segment_step": 1.0},
    "selection": {"method": "fk", "threshold": 0.2, "min_velocity": None, "max_velocity": None},
    "whitening": {"method": "onebit"},
    "normalization": {"method": "onebit"},
    "stacking": {"method": "phase_weighted", "coherence_power": 2},
    "dispersion": DISPERSION_DEFAULTS,
}


# ---------------------------------------------------------------- defaults


def test_active_preset_holds_pacs_defaults() -> None:
    assert make_preset("active").model_dump(mode="json") == ACTIVE_DEFAULTS


def test_passive_preset_holds_pacs_defaults() -> None:
    assert make_preset("passive").model_dump(mode="json") == PASSIVE_DEFAULTS


def test_passive_active_preset_holds_pacs_defaults() -> None:
    assert make_preset("passive-active").model_dump(mode="json") == PASSIVE_ACTIVE_DEFAULTS


def test_an_active_profile_can_be_processed_passive_active(profiles: dict[str, Profile]) -> None:
    preset = make_preset(
        "passive-active", {"stacking": {"method": "phase_weighted", "coherence_power": 2}}
    )

    resolved = resolve_preset(preset, profiles["active_test_profile"])

    assert (resolved.mode, resolved.model_dump()["stacking"]) == (
        "passive-active",
        {"method": "phase_weighted", "coherence_power": 2.0},
    )


def test_unknown_preset_lists_the_available_ones() -> None:
    with pytest.raises(
        PresetError,
        match=r"Unknown preset 'activ'\. Available presets: active, passive, passive-active\.",
    ):
        make_preset("activ")


def test_presets_are_frozen() -> None:
    preset = make_preset("active")

    with pytest.raises(ValidationError, match="frozen"):
        preset.windowing = Windowing(length=24)


@pytest.mark.parametrize("name", ["active", "passive", "passive-active"])
def test_presets_round_trip_through_json(name: str) -> None:
    preset = make_preset(name, {"filtering": {"method": "iir", "min_frequency": 5}})

    assert TypeAdapter(Preset).validate_json(preset.model_dump_json()) == preset


# ---------------------------------------------------------------- overrides


def test_overriding_a_field_keeps_the_other_values() -> None:
    preset = make_preset(
        "passive", {"dispersion": {"max_frequency": 60}, "windowing": {"length": 24}}
    )

    assert preset.model_dump()["dispersion"] == DISPERSION_DEFAULTS | {"max_frequency": 60.0}
    assert preset.windowing.model_dump() == WINDOWING_DEFAULTS | {"length": 24}
    assert preset.model_dump(exclude={"dispersion", "windowing"}) == make_preset(
        "passive"
    ).model_dump(exclude={"dispersion", "windowing"})


@pytest.mark.parametrize(
    ("name", "stage", "override", "expected"),
    [
        (
            "active",
            "muting",
            {"method": "mute"},
            # Each bound left out (none, no stand-in value); the pulse derived: one sample.
            {
                "method": "mute",
                "min_time": None,
                "max_time": None,
                "min_velocity": None,
                "max_velocity": None,
                "pulse_duration": None,
                "taper_sample_count": 0,
            },
        ),
        (
            "active",
            "filtering",
            {"method": "iir"},
            {"method": "iir", "min_frequency": 0.0, "max_frequency": None, "order": 4},
        ),
        (
            "passive",
            "selection",
            {"method": "fk"},
            {"method": "fk", "threshold": 0.2, "min_velocity": None, "max_velocity": None},
        ),
        (
            "passive",
            "whitening",
            {"method": "onebit_apod"},
            {
                "method": "onebit_apod",
                "min_frequency": 0.0,
                "max_frequency": None,
                "taper_bandwidth": 5.0,
            },
        ),
        ("passive", "whitening", {"method": "onebit"}, {"method": "onebit"}),
        ("passive", "normalization", {"method": "onebit"}, {"method": "onebit"}),
        (
            "passive",
            "stacking",
            {"method": "phase_weighted"},
            {"method": "phase_weighted", "coherence_power": 2},
        ),
        ("passive", "stacking", {"method": "root"}, {"method": "root", "root_order": 2}),
        ("active", "image_stacking", {"method": "root"}, {"method": "root", "root_order": 2}),
    ],
    ids=lambda value: value if isinstance(value, str) else None,
)
def test_switching_a_stage_on_uses_pacs_form_values(
    name: str, stage: str, override: dict[str, object], expected: dict[str, object]
) -> None:
    preset = make_preset(name, {stage: override})

    # None marks a value derived from the profile later, by resolve_preset.
    assert getattr(preset, stage).model_dump() == expected
    assert preset.model_dump(exclude={stage}) == make_preset(name).model_dump(exclude={stage})


# One case per kind of mistake: the line the agent reads, and what it says to send instead.
INVALID_OVERRIDES = [
    pytest.param(
        "active",
        {"whitening": {"method": "onebit"}},
        "whitening: not a stage of preset 'active', only of passive. "
        "Stages: windowing, trigger, muting, filtering, dispersion, image_stacking.",
        id="stage of the other preset",
    ),
    pytest.param(
        "active",
        {"filterng": {"method": "iir"}},
        "filterng: unknown stage. Allowed: windowing, trigger, muting, filtering, dispersion, image_stacking. "
        "Did you mean filtering?",
        id="stage typo",
    ),
    pytest.param(
        "active",
        {"mode": "passive"},
        "mode: set by the preset name ('active'); leave it out.",
        id="mode",
    ),
    pytest.param(
        "active",
        {"windowing": {"lenght": 24}},
        "windowing.lenght: unknown parameter. Allowed: length, step, min_distance, max_distance. "
        "Did you mean length?",
        id="parameter typo",
    ),
    pytest.param(
        "active",
        {"filtering": {"method": "iir", "max_frequencyy": 3}},
        "filtering.max_frequencyy: unknown parameter. Allowed: min_frequency, max_frequency, order. "
        "Did you mean max_frequency?",
        id="parameter typo in a method",
    ),
    pytest.param(
        "active",
        {"filtering": {"method": "none", "min_frequency": 5}},
        "filtering.min_frequency: unknown parameter; method 'none' takes no parameters.",
        id="value on none",
    ),
    pytest.param(
        "passive",
        {"whitening": {"method": "onebit_apd"}},
        "whitening.method: unknown method 'onebit_apd'. Allowed: none, onebit, onebit_apod. "
        "Did you mean onebit_apod?",
        id="method typo",
    ),
    pytest.param(
        "passive",
        {"whitening": {"method": "savgol"}},
        "whitening.method: unknown method 'savgol'. Allowed: none, onebit, onebit_apod.",
        id="method not in PAC",
    ),
    pytest.param(
        "active",
        {"filtering": {"min_frequency": 5}},
        'filtering: missing "method". Methods: none, iir.',
        id="stage without method",
    ),
    pytest.param(
        "active",
        {"windowing": {"length": 2}},
        "windowing.length: must be >= 3 (got 2).",
        id="below bound",
    ),
    pytest.param(
        "passive",
        {"selection": {"method": "fk", "threshold": 1.5}},
        "selection.threshold: must be <= 1 (got 1.5).",
        id="above bound",
    ),
    pytest.param(
        "passive",
        {"slicing": {"segment_duration": 0}},
        "slicing.segment_duration: must be > 0 (got 0).",
        id="empty segment",
    ),
    pytest.param(
        "passive",
        {"stacking": {"method": "root", "root_order": -1}},
        "stacking.root_order: must be >= 1 (got -1).",
        id="negative root",
    ),
    pytest.param(
        "passive",
        {"stacking": {"method": "root", "root_order": 2.5}},
        "stacking.root_order: must be an integer (got 2.5).",
        id="fractional integer",
    ),
    pytest.param(
        "passive",
        {"slicing": {"segment_duration": "long"}},
        "slicing.segment_duration: must be a number (got 'long').",
        id="text for a number",
    ),
    pytest.param(
        "passive",
        {"filtering": "iir"},
        "filtering: must be an object (got 'iir'). Methods: none, iir.",
        id="method name for a stage",
    ),
    pytest.param(
        "active",
        {"windowing": 24},
        "windowing: must be an object (got 24). Parameters: length, step, min_distance, max_distance.",
        id="number for an object",
    ),
    pytest.param(
        "active",
        {"filtering": {"method": "iir", "min_frequency": 50, "max_frequency": 20}},
        "filtering: max_frequency (20) must be greater than min_frequency (50).",
        id="inverted band",
    ),
    pytest.param(
        "active",
        {"muting": {"method": "mute", "min_time": 1, "max_time": 0.5}},
        "muting: max_time (0.5) must be greater than min_time (1).",
        id="inverted times",
    ),
    pytest.param(
        "active",
        {"dispersion": {"min_frequency": 50, "max_frequency": 20}},
        "dispersion: max_frequency (20) must be greater than min_frequency (50).",
        id="inverted dispersion",
    ),
    pytest.param(
        "active",
        {"windowing": {"min_distance": 50, "max_distance": 10}},
        "windowing: max_distance (10) must be greater than min_distance (50).",
        id="inverted distances",
    ),
]


@pytest.mark.parametrize(("name", "overrides", "line"), INVALID_OVERRIDES)
def test_invalid_overrides_are_explained_for_the_agent(
    name: str, overrides: dict[str, object], line: str
) -> None:
    with pytest.raises(PresetError) as caught:
        make_preset(name, overrides)

    assert str(caught.value) == f"Invalid overrides for preset '{name}':\n- {line}"
    # pydantic's own error stays attached, for debugging.
    assert isinstance(caught.value.__cause__, ValidationError)


def test_every_problem_gets_its_own_line() -> None:
    overrides = {"whitening": {"method": "onebit_apd"}, "windowing": {"lenght": 24}}

    with pytest.raises(PresetError) as caught:
        make_preset("passive", overrides)

    assert str(caught.value).splitlines() == [
        "Invalid overrides for preset 'passive':",
        "- windowing.lenght: unknown parameter. Allowed: length, step, min_distance, max_distance. "
        "Did you mean length?",
        "- whitening.method: unknown method 'onebit_apd'. Allowed: none, onebit, onebit_apod. "
        "Did you mean onebit_apod?",
    ]


SAMPLING_NAMES = "iteration_count, burn_in_count, chain_count"
LAYER_NAMES = (
    "min_shear_velocity, max_shear_velocity, fixed_shear_velocity, min_thickness, "
    "max_thickness, fixed_thickness"
)
HALF_SPACE = {"min_thickness": None, "max_thickness": None}

# The tools' other arguments (picking, thresholds, the inversion's prior and sampling) get the
# same explanations.
INVALID_PARAMETERS = [
    pytest.param(
        Sampling,
        {"n_iterations": 2_000},
        f"parameters.n_iterations: unknown parameter. Allowed: {SAMPLING_NAMES}. "
        "Did you mean iteration_count?",
        id="parameter typo",
    ),
    pytest.param(
        Sampling,
        {"sampling": {"iteration_count": 2_000}},
        f"parameters.sampling: unknown parameter. Allowed: {SAMPLING_NAMES}.",
        id="wrapped in a key",
    ),
    pytest.param(
        FixedLayers,
        {"layers": [{"min_shear_velocty": 50}, HALF_SPACE]},
        "parameters.layers[0].min_shear_velocty: unknown parameter. "
        f"Allowed: {LAYER_NAMES}. Did you mean min_shear_velocity?",
        id="parameter typo in an item",
    ),
    pytest.param(
        FixedLayers,
        {"layers": [{}, HALF_SPACE | {"min_shear_velocity": -5}]},
        "parameters.layers[1].min_shear_velocity: must be > 0 (got -5).",
        id="below bound in an item",
    ),
    pytest.param(
        FixedLayers,
        {"layers": [100, HALF_SPACE]},
        f"parameters.layers[0]: must be an object (got 100). Parameters: {LAYER_NAMES}.",
        id="item not an object",
    ),
    pytest.param(
        FixedLayers,
        {"layers": 5},
        "parameters.layers: must be a list (got 5).",
        id="not a list",
    ),
    pytest.param(
        FixedLayers,
        {"layers": [{"min_shear_velocity": 500, "max_shear_velocity": 200}, HALF_SPACE]},
        "parameters.layers[0]: max_shear_velocity must be greater than min_shear_velocity.",
        id="check of an item",
    ),
    pytest.param(
        FixedLayers,
        {"layers": [{}, {}]},
        "parameters: the half-space, the last layer, has no thickness: its min_thickness and "
        "max_thickness none.",
        id="check of the whole",
    ),
    pytest.param(
        PickingParameters,
        {"max_modes": "two"},
        "parameters.max_modes: must be an integer (got 'two').",
        id="wrong type",
    ),
]


@pytest.mark.parametrize(("model", "values", "line"), INVALID_PARAMETERS)
def test_invalid_parameters_are_explained_for_the_agent(
    model: type[BaseModel], values: dict[str, object], line: str
) -> None:
    with pytest.raises(ValidationError) as caught:
        model.model_validate(values)

    assert explain_errors(caught.value, model, "parameters") == [line]


# ---------------------------------------------------------------- resolution against a profile


@pytest.mark.parametrize(
    ("profile", "name"), [("active_test_profile", "active"), ("passive_test_profile", "passive")]
)
def test_resolving_the_defaults_changes_nothing(
    profiles: dict[str, Profile], profile: str, name: str
) -> None:
    # Every derived value belongs to a stage that is off by default.
    preset = make_preset(name)

    assert resolve_preset(preset, profiles[profile]) == preset


@pytest.mark.parametrize(
    ("profile", "name", "stage", "override", "field", "expected"),
    [
        # The muting's pulse: one sample, 0.5 ms at 2000 Hz (a passive line has no muting).
        (
            "active_test_profile",
            "active",
            "muting",
            {"method": "mute", "max_velocity": 1_500.0},
            "pulse_duration",
            0.0005,
        ),
        # 0.95 x Nyquist, just below sigpipe's limit.
        ("active_test_profile", "active", "filtering", {"method": "iir"}, "max_frequency", 950.0),
        ("passive_test_profile", "passive", "filtering", {"method": "iir"}, "max_frequency", 237.5),
        # Nyquist, as in PAC.
        (
            "passive_test_profile",
            "passive",
            "whitening",
            {"method": "onebit_apod"},
            "max_frequency",
            250.0,
        ),
    ],
)
def test_values_derived_from_the_profile(
    profiles: dict[str, Profile],
    profile: str,
    name: str,
    stage: str,
    override: dict[str, object],
    field: str,
    expected: float,
) -> None:
    resolved = resolve_preset(make_preset(name, {stage: override}), profiles[profile])

    assert getattr(getattr(resolved, stage), field) == pytest.approx(expected)


def test_explicit_values_are_kept(profiles: dict[str, Profile]) -> None:
    passive = make_preset(
        "passive", {"filtering": {"method": "iir", "min_frequency": 5, "max_frequency": 100}}
    )
    active = make_preset(
        "active", {"muting": {"method": "mute", "max_time": 1.0, "pulse_duration": 0.01}}
    )

    resolved_passive = resolve_preset(passive, profiles["passive_test_profile"]).model_dump()
    resolved_active = resolve_preset(active, profiles["active_test_profile"]).model_dump()

    assert resolved_passive["filtering"] == passive.model_dump()["filtering"]
    assert resolved_active["muting"] == active.model_dump()["muting"]


def test_resolving_twice_changes_nothing(profiles: dict[str, Profile]) -> None:
    preset = make_preset(
        "passive", {"filtering": {"method": "iir"}, "whitening": {"method": "onebit_apod"}}
    )
    resolved = resolve_preset(preset, profiles["passive_test_profile"])

    assert resolve_preset(resolved, profiles["passive_test_profile"]) == resolved


def test_derived_filter_band_passes_sigpipe_where_pacs_default_fails(
    profiles: dict[str, Profile], demo_input_dir: Path
) -> None:
    profile = profiles["active_test_profile"]
    record = profile.records[0]
    assert record.source is not None
    acquisition = LinearAcquisition(source=record.source, receivers=profile.receivers)
    stream = Load(
        file_paths=[demo_input_dir / profile.name / record.name],
        data_type="seismic",
        params={"acquisitions": [acquisition]},
    ).transform()[0]
    assert isinstance(stream, Stream)

    preset = resolve_preset(make_preset("active", {"filtering": {"method": "iir"}}), profile)
    Filter(**transformer_kwargs(preset, "filtering")).transform([stream])

    # PAC's form default, max_frequency at Nyquist, is what sigpipe's filter rejects.
    with pytest.raises(ValueError, match=r"max_frequency < sampling_frequency/2"):
        Filter(
            method="iir",
            params={"min_frequency": 0.0, "max_frequency": profile.nyquist_frequency, "order": 4},
        ).transform([stream])


# ---------------------------------------------------------------- errors against a profile


@pytest.mark.parametrize("max_frequency", [250.0, 300.0])
def test_filter_max_frequency_at_or_above_nyquist_is_rejected(
    profiles: dict[str, Profile], max_frequency: float
) -> None:
    preset = make_preset(
        "passive", {"filtering": {"method": "iir", "max_frequency": max_frequency}}
    )

    with pytest.raises(
        PresetError,
        match=r"must be below the Nyquist frequency of profile 'passive_test_profile' \(250 Hz\)",
    ):
        resolve_preset(preset, profiles["passive_test_profile"])


@pytest.mark.parametrize(
    ("profile", "name", "stage", "override", "message"),
    [
        (
            "passive_test_profile",
            "passive",
            "filtering",
            {"method": "iir", "min_frequency": 240},
            r"filtering\.min_frequency \(240 Hz\) must be below filtering\.max_frequency, "
            r"which defaults to 237\.5 Hz",
        ),
        (
            "passive_test_profile",
            "passive",
            "whitening",
            {"method": "onebit_apod", "min_frequency": 260},
            r"whitening\.min_frequency \(260 Hz\) must be below whitening\.max_frequency, "
            r"which defaults to 250 Hz",
        ),
        (
            "active_test_profile",
            "active",
            "muting",
            {"method": "mute", "min_time": 3},
            r"muting\.min_time \(3 s\) is past the end of record \S+'s data once moved by its "
            r"trigger \(\d\.\d\d s\)",
        ),
    ],
)
def test_a_derived_value_clashing_with_an_override_is_explained(
    profiles: dict[str, Profile],
    profile: str,
    name: str,
    stage: str,
    override: dict[str, object],
    message: str,
) -> None:
    with pytest.raises(PresetError, match=message):
        resolve_preset(make_preset(name, {stage: override}), profiles[profile])


@pytest.mark.parametrize(
    ("profile", "name", "message"),
    [
        (
            "passive_test_profile",
            "active",
            r"Preset 'active' does not fit passive profile 'passive_test_profile': use 'passive'\.",
        ),
        (
            "active_test_profile",
            "passive",
            r"Preset 'passive' does not fit active profile 'active_test_profile': use 'active' or "
            r"'passive-active'\.",
        ),
        (
            "passive_test_profile",
            "passive-active",
            r"Preset 'passive-active' does not fit passive profile 'passive_test_profile': use 'passive'\.",
        ),
    ],
)
def test_preset_must_match_the_profile_kind(
    profiles: dict[str, Profile], profile: str, name: str, message: str
) -> None:
    with pytest.raises(PresetError, match=message):
        resolve_preset(make_preset(name), profiles[profile])


def test_resolution_keeps_the_preset_type(profiles: dict[str, Profile]) -> None:
    assert isinstance(
        resolve_preset(make_preset("active"), profiles["active_test_profile"]), ActivePreset
    )
    assert isinstance(
        resolve_preset(make_preset("passive"), profiles["passive_test_profile"]), PassivePreset
    )


# ---------------------------------------------------------------- sigpipe's rules, before any work

PASSIVE_RULES = [
    pytest.param(
        {"slicing": {"segment_duration": 200, "segment_step": 200}},
        "slicing.segment_duration (200 s) must not exceed the shortest record of profile "
        "'passive_test_profile' (119.998 s).",
        id="segments longer than a record",
    ),
    pytest.param(
        {"slicing": {"segment_duration": 0.1, "segment_step": 0.2}},
        "slicing.segment_step (0.2 s) must not exceed slicing.segment_duration (0.1 s).",
        id="step longer than segments",
    ),
    pytest.param(
        {
            "whitening": {
                "method": "onebit_apod",
                "min_frequency": 10,
                "max_frequency": 40,
                "taper_bandwidth": 30,
            }
        },
        "whitening.taper_bandwidth (30 Hz) must be smaller than the band "
        "max_frequency - min_frequency (30 Hz).",
        id="taper wider than the band",
    ),
    pytest.param(
        {
            "slicing": {"segment_duration": 0.1, "segment_step": 0.1},
            "whitening": {
                "method": "onebit_apod",
                "min_frequency": 10,
                "max_frequency": 25,
                "taper_bandwidth": 1,
            },
        },
        "whitening: the band max_frequency - min_frequency (15 Hz) must span at least 2 "
        "frequency steps of the 0.1 s segments (19.6 Hz). Widen the band or lengthen "
        "slicing.segment_duration.",
        id="band narrower than two frequency steps",
    ),
    pytest.param(
        {"dispersion": {"min_frequency": 300, "max_frequency": 400}},
        "dispersion.min_frequency (300 Hz) must be below the Nyquist frequency of profile "
        "'passive_test_profile' (250 Hz).",
        id="dispersion above Nyquist",
    ),
]


@pytest.mark.parametrize(("overrides", "line"), PASSIVE_RULES)
def test_sigpipes_rules_are_checked_before_any_work(
    profiles: dict[str, Profile], overrides: dict[str, object], line: str
) -> None:
    with pytest.raises(PresetError) as caught:
        resolve_preset(make_preset("passive", overrides), profiles["passive_test_profile"])

    assert (
        str(caught.value)
        == f"Preset 'passive' does not fit profile 'passive_test_profile':\n- {line}"
    )


def test_every_problem_with_the_profile_is_listed(profiles: dict[str, Profile]) -> None:
    overrides = {
        "filtering": {"method": "iir", "max_frequency": 260},
        "slicing": {"segment_duration": 125, "segment_step": 130},
        "dispersion": {"min_frequency": 251, "max_frequency": 300},
    }

    with pytest.raises(PresetError) as caught:
        resolve_preset(make_preset("passive", overrides), profiles["passive_test_profile"])

    lines = str(caught.value).splitlines()
    assert lines[0] == "Preset 'passive' does not fit profile 'passive_test_profile':"
    assert [line.split(" (")[0] for line in lines[1:]] == [
        "- filtering.max_frequency",
        "- slicing.segment_step",
        "- slicing.segment_duration",
        "- dispersion.min_frequency",
    ]


def test_dispersion_max_frequency_above_nyquist_is_left_to_sigpipe(
    profiles: dict[str, Profile],
) -> None:
    # sigpipe lowers it to Nyquist, with a warning, as PAC does.
    preset = make_preset("passive", {"dispersion": {"max_frequency": 300}})

    resolved = resolve_preset(preset, profiles["passive_test_profile"])

    assert resolved.model_dump()["dispersion"]["max_frequency"] == 300.0


@pytest.mark.parametrize("duration", [0.1, 0.37, 1.0])
def test_whitening_band_rule_agrees_with_sigpipe(
    profiles: dict[str, Profile], demo_input_dir: Path, duration: float
) -> None:
    # PACo recomputes sigpipe's frequency step for a segment: compare on real segments, around
    # the two-step limit, so a change in sigpipe's arithmetic shows up here.
    profile = profiles["passive_test_profile"]
    record = profile.records[1]
    acquisition = LinearAcquisition(source=profile.receivers[0], receivers=profile.receivers)
    stream = Load(
        file_paths=[demo_input_dir / profile.name / record.name],
        data_type="seismic",
        params={"acquisitions": [acquisition]},
    ).transform()[0]
    assert isinstance(stream, Stream)
    segment = Slice(params={"segment_duration": duration, "segment_step": duration}).transform(
        [stream]
    )[0]
    df = profile.sampling_frequency / (round(duration * profile.sampling_frequency) + 1)

    for band in [k * df / 4 for k in range(6, 11)]:
        whitening = {
            "method": "onebit_apod",
            "min_frequency": 0.0,
            "max_frequency": band,
            "taper_bandwidth": band / 10,
        }
        overrides = {"slicing": {"segment_duration": duration, "segment_step": duration}}
        try:
            WHITENING_METHODS["onebit_apod"](
                segment, **{k: v for k, v in whitening.items() if k != "method"}
            )
            sigpipe_accepts = True
        except ValueError:
            sigpipe_accepts = False
        try:
            resolve_preset(make_preset("passive", overrides | {"whitening": whitening}), profile)
            paco_accepts = True
        except PresetError:
            paco_accepts = False

        assert paco_accepts == sigpipe_accepts, f"band {band:.2f} Hz"


# ---------------------------------------------------------------- the schema the agent reads

# Characters of each override schema, written compactly: the lean sizes plus a small margin.
# The schema travels with every request to a model with an 8-16k context, so growing it has to
# be a deliberate choice: raise the budget here if it is worth it.
SCHEMA_BUDGET = {
    # image_stacking: the root stack the user can ask for; the muting's pulse, its bounds and the
    # shots' distances left out, "null: none": no stand-in values. The parameters named in full
    # (min_frequency, pulse_duration...) added some 200 characters to each schema.
    "active": 4_380,
    # No muting nor trigger on a passive line: no shot to count from. Its fk selection and
    # phase-weighted stack are on by default.
    "passive": 6_040,
    # No surface-wave mute of its own before correlating: the preprocessing's muting cuts.
    "passive-active": 4_680,
}


@pytest.mark.parametrize("name", ["active", "passive", "passive-active"])
def test_override_schema_stays_within_budget(name: str) -> None:
    assert schema_size(override_schema(name)) <= SCHEMA_BUDGET[name]


@pytest.mark.parametrize("name", ["active", "passive", "passive-active"])
def test_override_schema_keeps_what_the_agent_needs(name: str) -> None:
    schema = override_schema(name)
    full = make_preset(name).model_json_schema()

    # Only the noise is gone: pydantic's titles, and the mode the preset name sets.
    assert '"title"' not in json.dumps(schema)
    assert set(schema["properties"]) == set(full["properties"]) - {"mode"}
    assert set(schema["$defs"]) == set(full["$defs"])
    assert schema["properties"]["dispersion"]["default"] == DISPERSION_DEFAULTS
    # A value the profile fills says so, instead of showing a bare null.
    max_frequency = schema["$defs"]["FilteringIir"]["properties"]["max_frequency"]
    assert max_frequency["default"] is None
    assert max_frequency["description"] == "Hz; null: from the profile"


def test_override_schema_of_an_unknown_preset() -> None:
    with pytest.raises(
        PresetError,
        match=r"Unknown preset 'activ'\. Available presets: active, passive, passive-active\.",
    ):
        override_schema("activ")

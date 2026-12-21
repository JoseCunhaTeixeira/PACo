"""The settings of a profile's processing (paco.assistant.settings): applied to the mode's preset
for the whole profile, a step PAC's pages add where they add it, each value checked by sigpipe,
every problem said on a line of its own; the schema saying where what is not given is set."""

from pathlib import Path

import pytest
from sigpipe.applications.profile.processing import ProcessingMode
from sigpipe.pipelines.steps.dispersion import DispersionPhaseShift
from sigpipe.pipelines.steps.records import FilterIIR, Mute, Shift

from paco.assistant.profile import MAX_FREQUENCY_SETTING, MIN_FREQUENCY_SETTING, cap_band
from paco.assistant.settings import (
    CHOSEN_AT,
    FIXED,
    applied,
    in_receivers,
    settings_schema,
    with_settings,
)
from paco.presets import preset
from paco.settings import get_settings


def test_settings_apply_to_the_preset_for_the_whole_profile() -> None:
    chosen = with_settings(
        ProcessingMode.ACTIVE,
        {
            "windowing.receiver_count": "12",
            "DispersionPhaseShift.max_frequency_hz": 60,
            "prior.max_depth_m": 30,
            "sampling.iteration_count": 50_000,
        },
    )

    assert chosen.processing.windowing.receiver_count == 12
    imaging = chosen.processing.windows.first(DispersionPhaseShift)
    assert imaging is not None and imaging.max_frequency_hz == pytest.approx(60)
    assert chosen.prior.max_depth_m == pytest.approx(30)
    assert chosen.sampling.iteration_count == 50_000
    # As given, each value as text: the record's.
    assert chosen.given == {
        "windowing.receiver_count": "12",
        "DispersionPhaseShift.max_frequency_hz": "60",
        "prior.max_depth_m": "30",
        "sampling.iteration_count": "50000",
    }


def test_the_images_start_from_the_choices_band_and_velocities_never_given(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "choices.yaml").write_text(
        "image_min_frequency_hz: 5.0\nimage_max_frequency_hz: 40.0\n"
        "image_min_velocity_m_per_s: 50.0\nimage_max_velocity_m_per_s: 2000.0\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("PACO_ASSISTANT_CHOICES_FILE", str(tmp_path / "choices.yaml"))
    get_settings.cache_clear()

    chosen = with_settings(ProcessingMode.ACTIVE, {})

    imaging = chosen.processing.windows.first(DispersionPhaseShift)
    assert imaging is not None
    assert (imaging.min_frequency_hz, imaging.max_frequency_hz) == (5.0, 40.0)
    assert (imaging.min_velocity_m_per_s, imaging.max_velocity_m_per_s) == (50.0, 2_000.0)
    # The profile's start, not the user's: none given, the usual rule still cuts the band to the
    # records' usable band.
    assert chosen.given == {}
    assert cap_band(imaging, [(10.0, 30.0)], 500.0)[0] == {
        MAX_FREQUENCY_SETTING: 30.0,
        MIN_FREQUENCY_SETTING: 10.0,
    }
    # What the chat's model is told the profile starts from.
    assert settings_schema(ProcessingMode.ACTIVE)[MAX_FREQUENCY_SETTING]["preset"] == 40.0
    # A value given in the chat stands over the choices'.
    given = with_settings(ProcessingMode.ACTIVE, {MAX_FREQUENCY_SETTING: 60})
    assert given.processing.windows.first(DispersionPhaseShift) == imaging.replace(
        max_frequency_hz=60.0
    )


def test_a_shift_a_mute_and_a_filter_go_where_pacs_pages_put_them() -> None:
    # Given in another order than PAC's stages: they go in theirs.
    chosen = with_settings(
        ProcessingMode.ACTIVE,
        {
            "FilterIIR.max_frequency_hz": 80,
            "Mute.max_velocity_m_per_s": 600,
            "Shift.trigger_time_s": 0,
        },
    )

    records = chosen.processing.records.steps
    kinds = [type(step).__name__ for step in records]
    # The shift first, the muting and the filter after the detrends, just before the first Save.
    assert kinds[0] == "Shift"
    assert kinds[kinds.index("Save") - 2 : kinds.index("Save")] == ["Mute", "FilterIIR"]
    assert chosen.processing.records.first(Shift) == Shift(trigger_time_s=0)
    assert chosen.processing.records.first(Mute) == Mute(max_velocity_m_per_s=600)
    assert chosen.processing.records.first(FilterIIR) == FilterIIR(max_frequency_hz=80)
    # None given, the preset as it is: no shift, no muting.
    assert with_settings(ProcessingMode.ACTIVE, {}).processing == preset(ProcessingMode.ACTIVE)


def test_changes_apply_to_a_profiles_processing_as_flat_settings() -> None:
    processing = preset(ProcessingMode.ACTIVE)
    changed = applied(
        processing,
        {
            "Mute.min_velocity_m_per_s": 145.9,
            "Shift.trigger_time_s": None,
            "windowing.receiver_count": 17,
            "DispersionPhaseShift.max_velocity_m_per_s": 900.0,
        },
    )

    assert changed.windowing.receiver_count == 17
    imaging = changed.windows.first(DispersionPhaseShift)
    assert imaging is not None and imaging.max_velocity_m_per_s == pytest.approx(900)
    # The steps the profile holds none of where PAC's pages put them: the shift first, the mute
    # just before the first Save.
    kinds = [type(step).__name__ for step in changed.records.steps]
    assert kinds[0] == "Shift" and kinds[kinds.index("Save") - 1] == "Mute"
    assert changed.records.first(Shift) == Shift(trigger_time_s=None)
    assert changed.records.first(Mute) == Mute(min_velocity_m_per_s=145.9)
    # The processing given stays as it was.
    assert processing == preset(ProcessingMode.ACTIVE)


def test_every_setting_refused_is_said_on_a_line_of_its_own() -> None:
    with pytest.raises(ValueError, match="do not fit the 'active' processing") as refused:
        with_settings(
            ProcessingMode.ACTIVE,
            {
                "receiver_count": 12,  # no holder
                "windowing.receiver_cont": 12,  # no such field
                "StackImagesRoot.root_order": 2,  # another stacking than the preset's
                "Mute.max_velocity_m_per_s": -3,  # a value sigpipe refuses
                "sampling.chain_count": 1,
            },
        )

    problems = str(refused.value).splitlines()[1:]
    assert problems == [
        "- receiver_count: unknown setting. A setting is <holder>.<field>, of windowing, "
        "DispersionPhaseShift, Shift, Mute, FilterIIR, prior, sampling. Did you mean "
        "windowing.receiver_count?",
        "- StackImagesRoot.root_order: the active processing has no StackImagesRoot step; its "
        "settings are those of windowing, DispersionPhaseShift, Shift, Mute, FilterIIR, prior, "
        "sampling.",
        "- windowing.receiver_cont: unknown parameter. Allowed: receiver_count, receiver_step, "
        "min_distance_m, max_distance_m. Did you mean receiver_count?",
        "- Mute.max_velocity_m_per_s: must be > 0 (got -3).",
        "- sampling.chain_count: must be >= 2 (got 1).",
    ]


def test_a_passive_profile_takes_no_shift_nor_mute() -> None:
    with pytest.raises(ValueError, match="passive processing has no Shift step"):
        with_settings(ProcessingMode.PASSIVE, {"Shift.trigger_time_s": 0})

    assert "Mute.max_velocity_m_per_s" not in settings_schema(ProcessingMode.PASSIVE)
    assert "FilterIIR.max_frequency_hz" in settings_schema(ProcessingMode.PASSIVE)


def test_the_schema_says_where_each_setting_not_given_is_set() -> None:
    schemas = {mode: settings_schema(mode) for mode in ProcessingMode}
    named = {name for schema in schemas.values() for name in schema}

    # Each of CHOSEN_AT's, in every mode that has it, said chosen where CHOSEN_AT says.
    for name, chosen in CHOSEN_AT.items():
        for schema in schemas.values():
            if name in schema:
                assert schema[name]["chosen"] == chosen, name
    # No name of CHOSEN_AT a setting no mode takes.
    assert set(CHOSEN_AT) <= named
    assert not FIXED & named  # the waves the assistant picks are not the user's
    # Every processing setting set, the profile's: one set for every record and window; the
    # inversion's, each window's.
    mute = schemas[ProcessingMode.ACTIVE]["Mute.max_velocity_m_per_s"]
    assert mute["chosen"] == "profile" and mute["preset"] is None
    assert mute["description"] == "m/s; None: none"
    grid = schemas[ProcessingMode.ACTIVE]["DispersionPhaseShift.max_velocity_m_per_s"]
    assert grid["chosen"] == "profile"
    assert {
        CHOSEN_AT[name] for name in CHOSEN_AT if not name.startswith(("prior.", "sampling."))
    } == {"profile"}
    assert schemas[ProcessingMode.ACTIVE]["prior.max_depth_m"]["chosen"] == "window"
    # A setting left as the preset has it: no `chosen`.
    for name in ("windowing.receiver_step", "DispersionPhaseShift.velocity_count"):
        assert "chosen" not in schemas[ProcessingMode.ACTIVE][name], name


def test_a_window_in_metres_is_the_receivers_it_spans_on_the_profile() -> None:
    given = {"windowing.length_m": 16, "Mute.max_velocity_m_per_s": 1_500}

    assert in_receivers(given, 2.0) == {
        "windowing.receiver_count": 9,
        "Mute.max_velocity_m_per_s": 1_500,
    }
    # As the other settings, a number written as text.
    assert in_receivers({"windowing.length_m": "16"}, 2.0) == {"windowing.receiver_count": 9}
    assert in_receivers({"Mute.max_velocity_m_per_s": 1_500}, 2.0) == {
        "Mute.max_velocity_m_per_s": 1_500
    }


def test_a_window_in_both_or_not_in_a_number_is_refused() -> None:
    with pytest.raises(ValueError, match="not both"):
        in_receivers({"windowing.length_m": 16, "windowing.receiver_count": 9}, 2.0)
    # A bool too, which pydantic would read as 1.
    for value in ("16 m", True, None, -16):
        with pytest.raises(ValueError, match=r"windowing\.length_m"):
            in_receivers({"windowing.length_m": value}, 2.0)
    with pytest.raises(ValueError, match=r"windowing\.length_m: .*24 m \(13 receivers\)"):
        in_receivers({"windowing.length_m": 25}, 2.0)


def test_the_settings_offer_the_window_in_metres() -> None:
    entry = settings_schema(ProcessingMode.ACTIVE)["windowing.length_m"]

    assert (entry["type"], entry["preset"], entry["chosen"]) == ("number", None, "profile")


def test_a_step_s_kind_is_set_by_the_step_s_name_in_the_place_of_the_preset_s() -> None:
    preset_kinds = [type(step).__name__ for step in preset(ProcessingMode.ACTIVE).windows.steps]

    root = with_settings(ProcessingMode.ACTIVE, {"image_stacking": "StackImagesRoot"})

    assert [type(step).__name__ for step in root.processing.windows.steps] == [
        "StackImagesRoot" if kind == "StackImagesLinear" else kind for kind in preset_kinds
    ]
    # None: the step left out.
    passive = with_settings(
        ProcessingMode.PASSIVE,
        {"whitening": None, "normalization": None, "segment_selection": None},
    )
    kinds = {type(step).__name__ for step in passive.processing.windows.steps}
    assert not kinds & {"WhitenOnebit", "NormalizeOnebit", "SelectionFK"}
    assert passive.given == {
        "whitening": "null",
        "normalization": "null",
        "segment_selection": "null",
    }


def test_a_kind_not_the_step_s_is_refused_naming_the_step_s() -> None:
    with pytest.raises(ValueError) as refused:
        with_settings(
            ProcessingMode.ACTIVE, {"image_stacking": "StackRoot", "whitening": "WhitenOnebit"}
        )

    assert str(refused.value).splitlines()[1:] == [
        "- image_stacking: StackRoot is no image stacking; one of StackImagesLinear, "
        "StackImagesRoot, StackImagesRidgeEntropy.",
        "- whitening: the active processing has no whitening step.",
    ]


def test_the_schema_says_each_step_s_kinds() -> None:
    whitening = settings_schema(ProcessingMode.PASSIVE)["whitening"]

    assert whitening["enum"] == ["WhitenOnebit", "WhitenOnebitApodized", None]
    assert whitening["preset"] == "WhitenOnebit" and whitening["chosen"] == "profile"
    assert "whitening" not in settings_schema(ProcessingMode.ACTIVE)
    assert settings_schema(ProcessingMode.ACTIVE)["image_stacking"]["preset"] == "StackImagesLinear"

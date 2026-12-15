"""The settings a user gives the workflow in the chat (paco.workflow.settings): applied to the
mode's preset for the whole line, a step PAC's pages add where they add it, each value checked
by sigpipe, every problem said on a line of its own; the schema saying where the workflow chooses
what it is not given."""

import pytest
from sigpipe.applications.line.processing import ProcessingMode
from sigpipe.pipelines.steps.dispersion import DispersionPhaseShift
from sigpipe.pipelines.steps.records import FilterIIR, Mute, Shift

from paco.presets import preset
from paco.workflow.run import CHOSEN
from paco.workflow.settings import (
    CHOSEN_AT,
    FIXED,
    applied,
    in_receivers,
    settings_schema,
    with_settings,
)


def test_settings_apply_to_the_preset_for_the_whole_line() -> None:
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


def test_the_workflows_changes_apply_to_a_lines_processing_as_flat_settings() -> None:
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
    # The steps the line holds none of where PAC's pages put them: the shift first, the mute
    # just before the first Save.
    kinds = [type(step).__name__ for step in changed.records.steps]
    assert kinds[0] == "Shift" and kinds[kinds.index("Save") - 1] == "Mute"
    assert changed.records.first(Shift) == Shift(trigger_time_s=None)
    assert changed.records.first(Mute) == Mute(min_velocity_m_per_s=145.9)
    # The processing given stays as it was.
    assert processing == preset(ProcessingMode.ACTIVE)


def test_every_setting_refused_is_said_on_a_line_of_its_own() -> None:
    with pytest.raises(ValueError, match="do not fit the 'active' workflow") as refused:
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
        "- StackImagesRoot.root_order: the active workflow has no StackImagesRoot step; its "
        "settings are those of windowing, DispersionPhaseShift, Shift, Mute, FilterIIR, prior, "
        "sampling.",
        "- windowing.receiver_cont: unknown parameter. Allowed: receiver_count, receiver_step, "
        "min_distance_m, max_distance_m. Did you mean receiver_count?",
        "- Mute.max_velocity_m_per_s: must be > 0 (got -3).",
        "- sampling.chain_count: must be >= 2 (got 1).",
    ]


def test_a_passive_line_takes_no_shift_nor_mute() -> None:
    with pytest.raises(ValueError, match="passive workflow has no Shift step"):
        with_settings(ProcessingMode.PASSIVE, {"Shift.trigger_time_s": 0})

    assert "Mute.max_velocity_m_per_s" not in settings_schema(ProcessingMode.PASSIVE)
    assert "FilterIIR.max_frequency_hz" in settings_schema(ProcessingMode.PASSIVE)


def test_the_schema_says_where_the_workflow_chooses_each_setting_it_chooses() -> None:
    schemas = {mode: settings_schema(mode) for mode in ProcessingMode}
    named = {name for schema in schemas.values() for name in schema}

    # Each of run.py's choices, in every mode that has it, said chosen where CHOSEN_AT says.
    for holder, fields in CHOSEN.items():
        for field in fields:
            name = f"{holder}.{field}"
            assert name in CHOSEN_AT, name
            for schema in schemas.values():
                if name in schema:
                    assert schema[name]["chosen"] == CHOSEN_AT[name], name
    # No name of CHOSEN_AT a setting no mode takes.
    assert set(CHOSEN_AT) <= named
    assert not FIXED & named  # the waves the workflow picks are not the user's
    # Every processing setting the workflow chooses, the line's: one set for every record and
    # window; the inversion's, each window's.
    mute = schemas[ProcessingMode.ACTIVE]["Mute.max_velocity_m_per_s"]
    assert mute["chosen"] == "line" and mute["preset"] is None
    assert mute["description"] == "m/s; None: none"
    grid = schemas[ProcessingMode.ACTIVE]["DispersionPhaseShift.max_velocity_m_per_s"]
    assert grid["chosen"] == "line"
    assert {
        CHOSEN_AT[name] for name in CHOSEN_AT if not name.startswith(("prior.", "sampling."))
    } == {"line"}
    assert schemas[ProcessingMode.ACTIVE]["prior.max_depth_m"]["chosen"] == "window"
    # A setting the workflow leaves as the preset has it: no `chosen`.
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

    assert (entry["type"], entry["preset"], entry["chosen"]) == ("number", None, "line")

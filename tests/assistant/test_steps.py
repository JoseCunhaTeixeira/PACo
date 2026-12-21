"""The assistant's steps, in the order of PAC's Computing page, and each step's rows: the values a
set shows (rows), or those the user types (own_rows)."""

import re
from pathlib import Path

import pytest
import yaml
from assistant_profiles import Profiles
from sigpipe.applications.profile.processing import ProcessingMode
from sigpipe.objects.records.cone import Cone

from paco.assistant.choices import Choices
from paco.assistant.muting import mute_candidates, mute_settings
from paco.assistant.steps import (
    STEP_TITLES,
    STEPS,
    ProfileFacts,
    StepName,
    own_rows,
    profile_facts,
    rows,
)
from paco.settings import get_settings

# The receivers' spacing of the profiles below, m; a profile's cone; its records' sampling, Hz.
SPACING_M = 1.5
CONE = Cone(
    min_velocity_m_per_s=100.0,
    median_velocity_m_per_s=200.0,
    max_velocity_m_per_s=400.0,
    trace_count=50,
)
SAMPLING_HZ = 1_000.0
# The window length kept: 13 receivers, 18 m.
KEPT = {"windowing.receiver_count": 13}
KEPT_LENGTH_M = 18.0
# How far two distances or durations may differ and be the same, m or s.
MARGIN = 1e-9


def _facts(receiver_count: int = 96, mode: ProcessingMode = ProcessingMode.ACTIVE) -> ProfileFacts:
    """A profile of `receiver_count` receivers SPACING_M apart, processed in `mode`: shot along its
    length, its farthest shot 160 m from a receiver, its cone CONE (a passive profile: neither)."""
    passive = mode == ProcessingMode.PASSIVE
    return ProfileFacts(
        mode=mode,
        receiver_count=receiver_count,
        receiver_spacing_m=SPACING_M,
        receiver_positions_m=tuple(SPACING_M * index for index in range(receiver_count)),
        survey_reach_m=None if passive else 160.0,
        cone=None if passive else CONE,
        sampling_frequency_hz=SAMPLING_HZ,
        shortest_record_s=60.0,
    )


def _setting(row_settings: dict[str, object], name: str) -> float | None:
    value = row_settings[name]
    assert value is None or isinstance(value, float)
    return value


def test_each_method_s_steps_follow_pac_s_page() -> None:
    assert STEPS == {
        ProcessingMode.ACTIVE: ("window_length", "shots_used", "mute", "image_stacking"),
        ProcessingMode.PASSIVE_ACTIVE: (
            "window_length",
            "shots_used",
            "mute",
            "correlation_stacking",
        ),
        ProcessingMode.PASSIVE: (
            "window_length",
            "slicing",
            "segment_selection",
            "whitening",
            "normalization",
            "correlation_stacking",
        ),
    }
    assert STEP_TITLES == {
        "window_length": "Window length",
        "shots_used": "Shots used",
        "mute": "Signal muting",
        "image_stacking": "Dispersion image stacking",
        "correlation_stacking": "Correlation stacking",
        "slicing": "Slicing",
        "segment_selection": "Segment selection",
        "whitening": "Spectral whitening",
        "normalization": "Temporal normalization",
    }


def test_the_window_length_rows_are_the_ladder_up_to_half_the_profile() -> None:
    found = rows("window_length", _facts(96), {})

    counts = (5, 7, 9, 11, 13, 15, 17, 21, 25, 33, 41, 47)
    assert [row.label for row in found] == [f"{count} receivers" for count in counts]
    assert found[0].detail == "6 m" and found[-1].detail == "69 m"
    assert [row.settings for row in found] == [
        {"windowing.receiver_count": count} for count in counts
    ]


def test_a_profile_too_short_for_two_lengths_has_one_row() -> None:
    (row,) = rows("window_length", _facts(9), {})

    assert row.settings == {"windowing.receiver_count": 5}


def test_active_shots_used_rows() -> None:
    found = rows("shots_used", _facts(), KEPT)

    assert len(found) == 15
    # The first: each place's own reach (the usual rule), no nearest shot.
    assert "windowing.max_distance_m" not in found[0].settings
    assert found[0].settings["windowing.min_distance_m"] is None
    farthest = {
        _setting(row.settings, "windowing.max_distance_m")
        for row in found
        if "windowing.max_distance_m" in row.settings
    }
    assert sorted(one for one in farthest if one is not None) == pytest.approx(
        [20.0, 40.0, 80.0, 160.0], abs=MARGIN
    )
    nearest = [_setting(row.settings, "windowing.min_distance_m") for row in found[:3]]
    assert nearest[0] is None
    assert nearest[1:] == pytest.approx([KEPT_LENGTH_M / 2, KEPT_LENGTH_M], abs=MARGIN)
    assert len({row.label for row in found}) == len(found)


def test_a_nearest_shot_beyond_the_farthest_is_no_row() -> None:
    # A window of 41 receivers, 60 m: the farthest shot at 1/8 of the reach, 20 m, is nearer.
    found = rows("shots_used", _facts(), {"windowing.receiver_count": 41})

    for row in found:
        nearest = row.settings.get("windowing.min_distance_m")
        farthest = row.settings.get("windowing.max_distance_m")
        if isinstance(nearest, float) and isinstance(farthest, float):
            assert nearest < farthest, row.label
    assert len(found) < 15


def test_passive_active_shots_used_rows() -> None:
    found = rows("shots_used", _facts(mode=ProcessingMode.PASSIVE_ACTIVE), KEPT)

    assert len(found) == 11
    ranges = [
        (
            _setting(row.settings, "windowing.min_distance_m") or 0.0,
            _setting(row.settings, "windowing.max_distance_m"),
        )
        for row in found
    ]
    assert all(far is not None and near < far for near, far in ranges)
    # The usual one: shots 1 to 2 window lengths from the window's middle.
    assert any(
        far is not None
        and abs(near - KEPT_LENGTH_M) <= MARGIN
        and abs(far - 2 * KEPT_LENGTH_M) <= MARGIN
        for near, far in ranges
    )


def test_mute_rows() -> None:
    found = rows("mute", _facts(), KEPT)

    assert [row.label for row in found] == [
        "No mute",
        "Standard",
        "Wider cone",
        "Cone",
        "Tight cone",
    ]
    candidates = list(mute_candidates(CONE, SAMPLING_HZ).values())
    assert found[0].settings == {} and candidates[0] is None
    for row, mute in zip(found[1:], candidates[1:], strict=True):
        assert mute is not None and row.settings == mute_settings(mute)
    standard = found[1].settings
    assert (standard["Mute.min_velocity_m_per_s"], standard["Mute.max_velocity_m_per_s"]) == (
        80.0,
        1_500.0,
    )
    # Thousands grouped as every number PACo says.
    assert found[1].detail == "80 to 1_500 m/s"


def test_a_profile_without_a_cone_offers_no_cone_mutes() -> None:
    facts = _facts().replace(cone=None)

    assert [row.label for row in rows("mute", facts, KEPT)] == ["No mute", "Standard"]


def test_stacking_rows() -> None:
    images = rows("image_stacking", _facts(), KEPT)
    correlations = rows("correlation_stacking", _facts(mode=ProcessingMode.PASSIVE_ACTIVE), KEPT)

    assert [row.settings for row in images] == [
        {"image_stacking": kind}
        for kind in ("StackImagesLinear", "StackImagesRoot", "StackImagesRidgeEntropy")
    ]
    assert [row.settings for row in correlations] == [
        {"correlation_stacking": kind}
        for kind in ("StackPhaseWeighted", "StackLinear", "StackRoot")
    ]


def test_passive_rows() -> None:
    facts = _facts(mode=ProcessingMode.PASSIVE)

    slicing = rows("slicing", facts, KEPT)
    # The slowest wave, 80 m/s, crossing the window: to the hundredth of a second.
    durations_s = [round(crossings * KEPT_LENGTH_M / 80.0, 2) for crossings in (3, 5, 7, 10, 15)]
    assert [row.settings["SliceSegments.segment_duration_s"] for row in slicing] == pytest.approx(
        durations_s, abs=MARGIN
    )
    assert all(
        row.settings["SliceSegments.segment_step_s"]
        == row.settings["SliceSegments.segment_duration_s"]
        for row in slicing
    )
    selection = rows("segment_selection", facts, KEPT)
    assert [row.settings for row in selection] == [
        {"segment_selection": None},
        *({"SelectionFK.threshold": threshold} for threshold in (0.05, 0.1, 0.2, 0.3, 0.4)),
    ]
    assert [row.settings for row in rows("whitening", facts, KEPT)] == [
        {"whitening": None},
        {"whitening": "WhitenOnebit"},
        {"whitening": "WhitenOnebitApodized"},
    ]
    assert [row.settings for row in rows("normalization", facts, KEPT)] == [
        {"normalization": None},
        {"normalization": "NormalizeOnebit"},
    ]


def test_own_values() -> None:
    facts = _facts(96)

    found = own_rows("window_length", [19, 23], facts, {})
    assert [row.label for row in found] == ["19 receivers", "23 receivers"]
    # Outside what fits: refused, saying what fits.
    with pytest.raises(ValueError, match="48"):
        own_rows("window_length", [200], facts, {})
    with pytest.raises(ValueError, match="No mute, Standard, Wider cone, Cone, Tight cone"):
        own_rows("mute", ["Narrow"], facts, KEPT)
    # A mute named as its row is, whatever the case.
    assert own_rows("mute", ["cone"], facts, KEPT) == rows("mute", facts, KEPT)[3:4]


def test_a_profile_s_facts_are_read_from_its_receivers_and_records(profiles: Profiles) -> None:
    _, profile, folder = profiles["active"]

    facts = profile_facts(profile, folder, ProcessingMode.ACTIVE)

    # 24 receivers 2 m apart from 0 m, shots from -20 m to 56 m: the farthest 66 m from a receiver.
    assert (facts.receiver_count, facts.receiver_spacing_m) == (24, pytest.approx(2.0))
    assert facts.receiver_positions_m == pytest.approx([2.0 * index for index in range(24)])
    assert facts.survey_reach_m == pytest.approx(66.0)
    assert facts.cone is not None
    assert facts.cone.min_velocity_m_per_s < facts.cone.max_velocity_m_per_s
    assert facts.sampling_frequency_hz == pytest.approx(500.0)
    assert facts.shortest_record_s == min(record.duration_s for record in profile.records)
    # A passive processing reads no shots.
    passive = profile_facts(profile, folder, ProcessingMode.PASSIVE)
    assert (passive.survey_reach_m, passive.cone) == (None, None)


# Each of the assistant's choices of rows, a value a person may write in its place, and the set
# whose rows it makes, on a profile processed in that method.
CHOICES: dict[str, tuple[object, StepName, ProcessingMode]] = {
    "window_receiver_counts": ([9, 19], "window_length", ProcessingMode.ACTIVE),
    "reach_fractions": ([[1, 3]], "shots_used", ProcessingMode.ACTIVE),
    "nearest_window_lengths": ([2.0], "shots_used", ProcessingMode.ACTIVE),
    "correlated_nearest_window_lengths": ([0.25], "shots_used", ProcessingMode.PASSIVE_ACTIVE),
    "correlated_farthest_window_lengths": ([5.0], "shots_used", ProcessingMode.PASSIVE_ACTIVE),
    "standard_mute_min_velocity_m_per_s": (100.0, "mute", ProcessingMode.ACTIVE),
    "standard_mute_max_velocity_m_per_s": (1_200.0, "mute", ProcessingMode.ACTIVE),
    "mute_cone_widening": (2.0, "mute", ProcessingMode.ACTIVE),
    "segment_crossing_counts": ([4], "slicing", ProcessingMode.PASSIVE),
    "selection_thresholds": ([0.5], "segment_selection", ProcessingMode.PASSIVE),
}


def _choose(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, text: str) -> Path:
    """The settings naming a file of `text` as the assistant's choices over PACo's: the file."""
    path = tmp_path / "choices.yaml"
    path.write_text(text, encoding="utf-8")
    monkeypatch.setenv("PACO_ASSISTANT_CHOICES_FILE", str(path))
    get_settings.cache_clear()
    return path


# The choices not of which rows a set shows: where it shows them (test_session's places follow
# it), and what every set's images span (test_settings: the profile starts from them).
NOT_OF_ROWS = {
    "place_count",
    "image_min_frequency_hz",
    "image_max_frequency_hz",
    "image_min_velocity_m_per_s",
    "image_max_velocity_m_per_s",
}


def test_every_choice_is_tried_below() -> None:
    assert CHOICES.keys() == Choices.model_fields.keys() - NOT_OF_ROWS


@pytest.mark.parametrize("name", CHOICES)
def test_a_choice_a_file_gives_makes_its_sets_rows(
    name: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    value, step, mode = CHOICES[name]
    pacos = rows(step, _facts(mode=mode), KEPT)

    _choose(monkeypatch, tmp_path, yaml.safe_dump({name: value}))

    assert rows(step, _facts(mode=mode), KEPT) != pacos


def test_a_file_of_a_few_choices_leaves_the_others_pacos(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    pacos = rows("shots_used", _facts(), KEPT)

    # A profile commented out, PAC's way: PACo's.
    _choose(
        monkeypatch, tmp_path, "#reach_fractions: [[1, 3]]\nwindow_receiver_counts: [19, 9, 13]\n"
    )

    lengths = rows("window_length", _facts(), {})
    assert [row.label for row in lengths] == ["9 receivers", "13 receivers", "19 receivers"]
    assert rows("shots_used", _facts(), KEPT) == pacos


def test_a_wrong_choice_is_refused_naming_its_file(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    path = _choose(monkeypatch, tmp_path, "window_receiver_counts: [2, 9]\n")

    with pytest.raises(ValueError, match=f"{re.escape(str(path))}:\n- window_receiver_counts"):
        rows("window_length", _facts(), {})

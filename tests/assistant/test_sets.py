"""A set's rows imaged at the same places along the profile (paco.assistant.sets): plain pictures of
the images with their extents, a row's window that does not fit a place left empty, nothing made
twice (the records of each records' processing, the pictures)."""

from collections.abc import Callable, Collection, Mapping, Sequence
from itertools import pairwise
from pathlib import Path

import numpy as np
import pytest
from assistant_profiles import WORKERS, Profiles, selection_at
from matplotlib.image import imread
from sigpipe.applications.profile.processing import ProcessingMode, ProfileProcessing
from sigpipe.io.profile_folder import read_profile
from sigpipe.objects.acquisition.profile import Profile
from sigpipe.objects.dispersion.dispersion import DispersionImage

from paco.assistant.profile import MAX_VELOCITY_SETTING
from paco.assistant.sets import (
    MAX_PICTURE_PX,
    NO_SEGMENT_SAID,
    PICTURES_FOLDER,
    RECORDS_FOLDER,
    ImageSet,
    SetRow,
    draw_picture,
    make_set,
    places,
)
from paco.assistant.settings import with_settings
from paco.assistant.steps import SELECTION_THRESHOLD_SETTING, Row, StepName, profile_facts, rows

# How far two positions may differ and be the same, m; two thresholds.
MARGIN_M = 1e-6
THRESHOLD_MARGIN = 1e-9


def _processing_of(
    mode: ProcessingMode, kept: Mapping[str, object]
) -> Callable[[Row], ProfileProcessing]:
    """A row's processing: the mode's preset with the settings `kept` and the row's."""
    return lambda row: with_settings(mode, {**kept, **row.settings}).processing


def _set(
    folder: Path,
    profile_and_folder: tuple[Profile, Path],
    step: StepName,
    row_indices: slice,
    place_count: int,
    *,
    mode: ProcessingMode = ProcessingMode.ACTIVE,
    kept: Mapping[str, object] | None = None,
    told: list[str] | None = None,
    fallbacks: Sequence[Row] = (),
    given: Collection[str] = (),
) -> ImageSet:
    """The set of `step`'s rows `row_indices` on `profile_and_folder` (a profile and its folder),
    at `place_count` places for the longest of them (the kept length where they set none), its
    progress told into `told`, its segment selection lowered to `fallbacks` where it keeps no
    segment, the settings `given` the user's."""
    profile, profile_folder = profile_and_folder
    kept = kept or {}
    facts = profile_facts(profile, profile_folder, mode)
    chosen = rows(step, facts, kept)[row_indices]
    longest = max(
        int(str({**kept, **row.settings}.get("windowing.receiver_count", 5))) for row in chosen
    )
    return make_set(
        folder,
        step,
        chosen,
        _processing_of(mode, kept),
        places(facts, longest, place_count),
        profile,
        profile_folder,
        workers=WORKERS,
        on_progress=None if told is None else told.append,
        selection_fallbacks=fallbacks,
        given=given,
    )


def _passive(test_records_dir: Path) -> tuple[Profile, Path]:
    """The passive test profile and its folder."""
    folder = test_records_dir / "test_passive_profile"
    return read_profile(folder), folder


def _passive_set(
    folder: Path, profile_and_folder: tuple[Profile, Path], fallbacks: Sequence[Row] = ()
) -> ImageSet:
    """The window length set of windows of 5 receivers on the passive `profile_and_folder`, at 2
    places, its segment selection lowered to `fallbacks` where it keeps no segment."""
    kept = {"windowing.receiver_count": 5}
    mode = ProcessingMode.PASSIVE
    return _set(
        folder,
        profile_and_folder,
        "window_length",
        slice(0, 1),
        2,
        mode=mode,
        kept=kept,
        fallbacks=fallbacks,
    )


def _selections(profile_and_folder: tuple[Profile, Path]) -> dict[str, Row]:
    """The segment selection's rows on the passive `profile_and_folder` (a profile and its
    folder), by label."""
    return {
        row.label: row
        for row in rows(
            "segment_selection", profile_facts(*profile_and_folder, ProcessingMode.PASSIVE), {}
        )
    }


def _every_picture_made(image_set: ImageSet) -> bool:
    return all(picture is not None for row in image_set.rows for picture in row.pictures)


def _stored(profiles: Profiles) -> tuple[Profile, Path]:
    """The stored profile and its folder."""
    _, profile, folder = profiles["active"]
    return profile, folder


def _imaged(told: list[str]) -> list[str]:
    """What the progress told of windows imaged."""
    return [stage for stage in told if stage.startswith("imaging")]


def test_places_spread_evenly_on_receivers(profiles: Profiles) -> None:
    _, profile, folder = profiles["active"]
    facts = profile_facts(profile, folder, ProcessingMode.ACTIVE)

    found = places(facts, 5, 12)

    assert len(found) == 12
    assert all(left < right for left, right in pairwise(found))
    assert all(
        any(abs(place - receiver) <= MARGIN_M for receiver in facts.receiver_positions_m)
        for place in found
    )
    # The first and the last windows of 5 receivers 2 m apart, from 0 m to 46 m.
    assert (found[0], found[-1]) == (pytest.approx(4.0), pytest.approx(42.0))


def test_a_profile_holding_fewer_windows_than_places_shows_each_window_once(
    profiles: Profiles,
) -> None:
    _, profile, folder = profiles["active"]
    facts = profile_facts(profile, folder, ProcessingMode.ACTIVE)

    # 24 receivers 2 m apart: 4 windows of 21 receivers, for 12 places asked.
    found = places(facts, 21, 12)

    assert found == pytest.approx((20.0, 22.0, 24.0, 26.0))


def test_a_count_far_over_the_profiles_windows_costs_no_more_than_its_windows(
    profiles: Profiles,
) -> None:
    _, profile, folder = profiles["active"]
    facts = profile_facts(profile, folder, ProcessingMode.ACTIVE)

    # The same 4 windows, for a count mistyped a million million: as cheap as 4.
    found = places(facts, 21, 10**12)

    assert found == pytest.approx((20.0, 22.0, 24.0, 26.0))


def test_fewer_than_two_places_are_refused(profiles: Profiles) -> None:
    _, profile, folder = profiles["active"]

    with pytest.raises(ValueError, match="2"):
        places(profile_facts(profile, folder, ProcessingMode.ACTIVE), 5, count=1)


def test_a_picture_is_the_image_alone(tmp_path: Path) -> None:
    # 400 frequencies, 500 velocities: each frequency's energy on its fastest velocity.
    frequencies_hz = np.linspace(5.0, 85.0, 400)
    velocities_m_per_s = np.linspace(50.0, 1_000.0, 500)
    energies = np.zeros((frequencies_hz.size, velocities_m_per_s.size), dtype=np.float32)
    energies[:, -1] = 1.0
    image = DispersionImage(
        energies=energies,
        frequencies_hz=frequencies_hz,
        velocities_m_per_s=velocities_m_per_s,
        wave_type="rayleigh",
        velocity_type="phase",
        acquisition=None,
        position=None,
    )

    picture = draw_picture(image, tmp_path, "pictures/one.png", xmid_m=12.0)

    pixels = imread(tmp_path / "pictures" / "one.png")
    assert max(pixels.shape[:2]) <= MAX_PICTURE_PX
    assert pixels.shape[:2] == (MAX_PICTURE_PX, MAX_PICTURE_PX)
    # The fastest velocity at the top: its row the colour of the most energy, the others white.
    assert np.all(pixels[0, :, :3] < 0.1) and np.all(pixels[-1, :, :3] > 0.9)
    assert (picture.min_frequency_hz, picture.max_frequency_hz) == (5.0, 85.0)
    assert (picture.min_velocity_m_per_s, picture.max_velocity_m_per_s) == (50.0, 1_000.0)
    assert (picture.file, picture.xmid_m) == ("pictures/one.png", 12.0)


def test_a_window_that_does_not_fit_is_left_empty(profiles: Profiles, tmp_path: Path) -> None:
    _, profile, folder = profiles["active"]
    facts = profile_facts(profile, folder, ProcessingMode.ACTIVE)
    lengths = rows("window_length", facts, {})
    shortest, longest = lengths[0], lengths[-1]  # 5 and 11 receivers

    found = make_set(
        tmp_path,
        "window_length",
        (shortest, longest),
        _processing_of(ProcessingMode.ACTIVE, {}),
        places(facts, 5, 3),
        profile,
        folder,
        workers=WORKERS,
    )

    # 11 receivers centred 4 m from the profile's first receiver reach past it: left empty.
    assert [picture is None for picture in found.rows[0].pictures] == [False, False, False]
    assert [picture is None for picture in found.rows[1].pictures] == [True, False, True]


def test_a_set_s_pictures(profiles: Profiles, tmp_path: Path) -> None:
    _, profile, folder = profiles["active"]
    facts = profile_facts(profile, folder, ProcessingMode.ACTIVE)
    chosen = [row for row in rows("window_length", facts, {}) if row.label != "7 receivers"]
    chosen = chosen[:2]  # 5 and 9 receivers

    found = make_set(
        tmp_path,
        "window_length",
        chosen,
        _processing_of(ProcessingMode.ACTIVE, {}),
        places(facts, 9, 4),
        profile,
        folder,
        workers=WORKERS,
    )

    assert found.step == "window_length" and len(found.places_m) == 4
    assert [row.label for row in found.rows] == ["5 receivers", "9 receivers"]
    pictures = [picture for row in found.rows for picture in row.pictures]
    assert all(picture is not None for picture in pictures)
    assert len(list((tmp_path / PICTURES_FOLDER).glob("*.png"))) == 8
    for picture, place_m in zip(pictures, [*found.places_m, *found.places_m], strict=True):
        assert picture is not None
        assert abs(picture.xmid_m - place_m) <= MARGIN_M
        pixels = imread(tmp_path / picture.file)
        assert min(pixels.shape[:2]) >= 1 and max(pixels.shape[:2]) <= MAX_PICTURE_PX
        assert 0 < picture.min_frequency_hz < picture.max_frequency_hz
        assert 0 < picture.min_velocity_m_per_s < picture.max_velocity_m_per_s


def test_a_picture_made_before_is_not_made_again(profiles: Profiles, tmp_path: Path) -> None:
    told: list[str] = []
    first = _set(tmp_path, _stored(profiles), "window_length", slice(0, 2), 2, told=told)
    assert _imaged(told)
    made = {path: path.stat().st_mtime_ns for path in (tmp_path / PICTURES_FOLDER).iterdir()}

    told.clear()
    again = _set(tmp_path, _stored(profiles), "window_length", slice(0, 2), 2, told=told)

    assert again == first
    assert _imaged(told) == []
    assert {
        path: path.stat().st_mtime_ns for path in (tmp_path / PICTURES_FOLDER).iterdir()
    } == made


def test_a_picture_made_with_a_grid_edge_given_is_its_own(
    profiles: Profiles, tmp_path: Path
) -> None:
    told: list[str] = []
    _set(tmp_path, _stored(profiles), "window_length", slice(0, 1), 2)

    # The highest velocity given, the value the profile starts from: the same processing, but an
    # edge PACo no longer raises, so another picture.
    _set(
        tmp_path,
        _stored(profiles),
        "window_length",
        slice(0, 1),
        2,
        told=told,
        given={MAX_VELOCITY_SETTING},
    )

    assert _imaged(told)


def test_a_mute_set_processes_each_mute_s_records_once(profiles: Profiles, tmp_path: Path) -> None:
    told: list[str] = []
    found = _set(tmp_path, _stored(profiles), "mute", slice(0, 5), 2, told=told)

    assert len(found.rows) == 5
    # The unmuted records (No mute's, and those every mute starts from) and the four mutes'.
    assert len(list((tmp_path / RECORDS_FOLDER).iterdir())) == 5
    told.clear()
    _set(tmp_path, _stored(profiles), "mute", slice(0, 5), 2, told=told)
    assert [stage for stage in told if stage.startswith("preprocessing")] == []
    assert len(list((tmp_path / RECORDS_FOLDER).iterdir())) == 5


@pytest.mark.parametrize(
    ("mode", "next_step", "next_rows"),
    [
        (ProcessingMode.ACTIVE, "shots_used", slice(0, 2)),
        # 0 to 4 and 1/2 to 4 window lengths: the shot beyond the profile's start within them.
        (ProcessingMode.PASSIVE_ACTIVE, "shots_used", slice(3, 8, 4)),
        (ProcessingMode.PASSIVE, "slicing", slice(0, 2)),
    ],
)
def test_each_recipe_s_sets_are_made(
    mode: ProcessingMode,
    next_step: StepName,
    next_rows: slice,
    profiles: Profiles,
    request: pytest.FixtureRequest,
    tmp_path: Path,
) -> None:
    profile_and_folder = _stored(profiles)
    if mode == ProcessingMode.PASSIVE:
        passive = request.getfixturevalue("test_records_dir") / "test_passive_profile"
        profile_and_folder = (read_profile(passive), passive)
    kept = {"windowing.receiver_count": 5}
    sets: tuple[tuple[StepName, slice, Mapping[str, object]], ...] = (
        ("window_length", slice(0, 2), {}),
        (next_step, next_rows, kept),
    )

    for step, indices, kept_here in sets:
        made = _set(tmp_path, profile_and_folder, step, indices, 2, mode=mode, kept=kept_here)
        assert sum(picture is not None for row in made.rows for picture in row.pictures) == 4
        told: list[str] = []
        _set(tmp_path, profile_and_folder, step, indices, 2, mode=mode, kept=kept_here, told=told)
        assert _imaged(told) == []


def test_a_window_that_fails_says_why(test_records_dir: Path, tmp_path: Path) -> None:
    # A threshold no segment passes: every window's selection keeps none.
    kept = {"windowing.receiver_count": 5, "SelectionFK.threshold": 1.0}

    made = _set(
        tmp_path,
        _passive(test_records_dir),
        "window_length",
        slice(0, 1),
        2,
        mode=ProcessingMode.PASSIVE,
        kept=kept,
    )

    (row,) = made.rows
    assert row.pictures == (None, None) and len(row.errors) == 2
    # In the pages' words.
    assert row.errors == (NO_SEGMENT_SAID, NO_SEGMENT_SAID)


def test_a_set_lowers_its_selection_where_it_kept_no_segment(
    test_records_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    profile_and_folder = _passive(test_records_dir)
    selections = _selections(profile_and_folder)
    selection_at(monkeypatch, 1.0)  # no segment passes it

    made = _passive_set(
        tmp_path, profile_and_folder, (selections["Threshold 0.2"], selections["Off"])
    )

    assert made.lowered is not None and made.lowered.row.label == "Threshold 0.2"
    assert abs(made.lowered.threshold - 1.0) <= THRESHOLD_MARGIN
    assert made.lowered.failed_count == made.lowered.window_count == 2
    # Which: the places whose window kept no segment.
    assert made.lowered.failed_m == made.places_m
    assert _every_picture_made(made)
    # Keeping a row keeps its own settings, never the lowered threshold.
    assert all(SELECTION_THRESHOLD_SETTING not in row.settings for row in made.rows)

    off = _passive_set(tmp_path, profile_and_folder, (selections["Off"],))

    assert off.lowered is not None and off.lowered.row.label == "Off"
    assert _every_picture_made(off)


def test_a_set_keeps_the_profile_s_selection_where_it_keeps_segments(
    test_records_dir: Path, tmp_path: Path
) -> None:
    profile_and_folder = _passive(test_records_dir)
    selections = _selections(profile_and_folder)

    made = _passive_set(
        tmp_path, profile_and_folder, (selections["Threshold 0.1"], selections["Off"])
    )

    assert made.lowered is None
    assert _every_picture_made(made)


def test_a_set_lowers_nothing_for_another_failure(test_records_dir: Path, tmp_path: Path) -> None:
    profile, folder = _passive(test_records_dir)
    selections = _selections((profile, folder))
    # Its second receiver moved half a spacing: the first window's f-k selection refuses its
    # uneven receivers, which no lower threshold mends.
    receivers = list(profile.receivers)
    receivers[1] = receivers[1].replace(x_m=receivers[1].x_m + profile.receiver_spacing_m / 2)
    uneven = profile.replace(receivers=tuple(receivers))

    made = _passive_set(
        tmp_path, (uneven, folder), (selections["Threshold 0.1"], selections["Off"])
    )

    assert made.lowered is None
    (row,) = made.rows
    first, last = row.errors
    assert first is not None and first.startswith("The FK selection needs evenly spaced receivers")
    assert last is None and row.pictures[-1] is not None


def test_a_question_saved_before_opens() -> None:
    saved = {"label": "5 receivers", "detail": "", "settings": {}, "pictures": [None]}

    assert SetRow.model_validate(saved).errors == ()


def test_a_row_no_window_fits_is_left_out(profiles: Profiles, tmp_path: Path) -> None:
    _, profile, profile_folder = profiles["active"]
    facts = profile_facts(profile, profile_folder, ProcessingMode.ACTIVE)
    # Shots within a metre of a window's middle: none on the stored profile.
    nowhere = Row(label="Within 1 m", detail="", settings={"windowing.max_distance_m": 1.0})
    usual = rows("shots_used", facts, {})[0]

    image_set = make_set(
        tmp_path,
        "shots_used",
        (nowhere, usual),
        _processing_of(ProcessingMode.ACTIVE, {}),
        places(facts, 5, 2),
        profile,
        profile_folder,
        workers=WORKERS,
    )

    assert [row.label for row in image_set.rows] == [usual.label]
    with pytest.raises(ValueError, match="valid shot"):
        make_set(
            tmp_path,
            "shots_used",
            (nowhere,),
            _processing_of(ProcessingMode.ACTIVE, {}),
            places(facts, 5, 2),
            profile,
            profile_folder,
            workers=WORKERS,
        )

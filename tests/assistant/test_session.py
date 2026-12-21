"""The assistant's session (paco.assistant.session): what the user kept at each step and gave, on
disk in the profile's processing folder, resumed by profile; its questions as files
(paco.assistant.questions)."""

import re
import shutil
from pathlib import Path

import pytest
from assistant_profiles import WORKERS, Profiles
from sigpipe.applications.profile.processing import ProcessingMode
from sigpipe.objects.records.cone import Cone
from sigpipe.pipelines.steps.dispersion import DispersionPhaseShift

from paco import folders
from paco.assistant.questions import Question, ask, set_question
from paco.assistant.session import (
    SESSION_FILE,
    SESSIONS_FOLDER,
    AssistantSession,
    back,
    end_replaced,
    give,
    keep,
    keep_records,
    load,
    next_step,
    processing,
    replaced_runs,
    save,
    session_folder,
    sessions_folder,
    set_places,
    settings_of,
    start,
)
from paco.assistant.sets import RECORDS_FOLDER, ImageSet, make_set, places
from paco.assistant.steps import ProfileFacts, profile_facts, rows
from paco.presets import preset
from paco.settings import Settings, get_settings

ACTIVE = ProcessingMode.ACTIVE


def _facts(receiver_count: int = 96) -> ProfileFacts:
    """A profile of `receiver_count` receivers 1.5 m apart, shot along its length, its farthest shot
    160 m from a receiver."""
    return ProfileFacts(
        mode=ACTIVE,
        receiver_count=receiver_count,
        receiver_spacing_m=1.5,
        receiver_positions_m=tuple(1.5 * index for index in range(receiver_count)),
        survey_reach_m=160.0,
        cone=Cone(
            min_velocity_m_per_s=100.0,
            median_velocity_m_per_s=200.0,
            max_velocity_m_per_s=400.0,
            trace_count=50,
        ),
        sampling_frequency_hz=1_000.0,
        shortest_record_s=2.0,
    )


def _session(tmp_path: Path) -> AssistantSession:
    return start("profile", ACTIVE, tmp_path)


def _kept_length(session: AssistantSession, count: int) -> AssistantSession:
    """`session` with the window length of `count` receivers kept."""
    (row,) = [
        row for row in rows("window_length", _facts(), {}) if row.label == f"{count} receivers"
    ]
    return keep(session, row, "user")


def test_a_session_starts_at_the_first_step(tmp_path: Path) -> None:
    session = _session(tmp_path)

    assert next_step(session) == "window_length"
    assert (session.profile, session.mode, session.kept, session.given) == (
        "profile",
        ACTIVE,
        (),
        {},
    )
    assert (session_folder(session, tmp_path) / "session.json").is_file()
    assert session_folder(session, tmp_path).parent == tmp_path / "profile" / SESSIONS_FOLDER


def test_keeping_a_row_moves_to_the_next_step(tmp_path: Path) -> None:
    session = _kept_length(_session(tmp_path), 13)

    assert next_step(session) == "shots_used"
    assert processing(session).windowing.receiver_count == 13


def test_going_back_drops_the_later_steps(tmp_path: Path) -> None:
    session = _kept_length(_session(tmp_path), 13)
    session = keep(session, rows("shots_used", _facts(), settings_of(session))[0], "user")
    session = keep(session, rows("mute", _facts(), settings_of(session))[1], "user")
    assert next_step(session) == "image_stacking"

    again = back(session, "shots_used")

    assert [one.step for one in again.kept] == ["window_length"]
    assert next_step(again) == "shots_used"
    with pytest.raises(ValueError, match="slicing"):
        back(session, "slicing")  # not an active profile's


def test_a_run_the_profile_drops_is_kept_marked_replaced(tmp_path: Path) -> None:
    session = _kept_length(_session(tmp_path), 13).replace(run="20261218-090457-f4f2")
    save(session, tmp_path)

    again = back(session, "window_length")
    save(again, tmp_path)

    assert again.run is None and again.replaced_runs == ("20261218-090457-f4f2",)
    assert replaced_runs(again.profile, tmp_path) == {"20261218-090457-f4f2"}
    # A profile with no run drops none.
    assert back(again, "window_length").replaced_runs == again.replaced_runs


def test_a_setting_not_chosen_yet_is_the_preset_s(tmp_path: Path) -> None:
    session = _kept_length(_session(tmp_path), 13)

    # Before the mute's step, the preset's: an active profile's preset has none.
    assert processing(session).records.steps == preset(ACTIVE).records.steps
    muted = keep(session, rows("shots_used", _facts(), settings_of(session))[0], "user")
    muted = keep(muted, rows("mute", _facts(), settings_of(muted))[1], "user")
    assert len(processing(muted).records.steps) == len(preset(ACTIVE).records.steps) + 1


def test_given_settings_hold_over_every_row(tmp_path: Path) -> None:
    session = give(_session(tmp_path), {"DispersionPhaseShift.max_frequency_hz": 40.0})

    for row in rows("window_length", _facts(), {}):
        imaging = processing(session, row).windows.first(DispersionPhaseShift)
        assert imaging is not None and imaging.max_frequency_hz == 40.0
    save(session, tmp_path)
    assert load("profile", session.id, tmp_path).given == {
        "DispersionPhaseShift.max_frequency_hz": 40.0
    }


def test_an_unknown_setting_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="Mutee"):
        give(_session(tmp_path), {"Mutee.min_velocity_m_per_s": 80.0})


def test_a_setting_the_assistant_fixes_is_refused(tmp_path: Path) -> None:
    # The waves it picks are Rayleigh waves, PAC's: not a setting to give.
    with pytest.raises(ValueError, match=r"DispersionPhaseShift\.wave_type"):
        give(_session(tmp_path), {"DispersionPhaseShift.wave_type": "love"})


def test_a_question_file_holds_the_set(tmp_path: Path) -> None:
    session = _session(tmp_path)
    image_set = ImageSet(step="window_length", places_m=(4.0, 42.0), rows=())
    question = set_question(session, image_set)

    session, path = ask(session, question, tmp_path)

    assert path == session_folder(session, tmp_path) / "questions" / "1.json"
    assert Question.load(path) == question
    assert (question.number, question.kind, question.step) == (1, "set", "window_length")
    assert (question.step_number, question.step_count, question.title) == (1, 5, "Window length")
    assert question.session == f"profile/{SESSIONS_FOLDER}/{session.id}"
    assert session.question_count == 1
    assert load("profile", session.id, tmp_path).question_count == 1
    kept = _kept_length(session, 13)
    assert [(one.title, one.label) for one in set_question(kept, image_set).kept] == [
        ("Window length", "13 receivers")
    ]
    # The settings given that no step asks: a step's shows as its row kept.
    given = {"windowing.receiver_count": 21, "DispersionPhaseShift.max_frequency_hz": 40}
    assert set_question(kept.replace(given=given), image_set).given == {
        "DispersionPhaseShift.max_frequency_hz": 40
    }


def test_later_sets_are_at_the_kept_length_s_places(tmp_path: Path) -> None:
    session = _session(tmp_path)
    facts = _facts()

    assert set_places(session, facts) == places(facts, 5, 12)
    assert set_places(_kept_length(session, 13), facts) == places(facts, 13, 12)


def test_a_profiles_places_are_the_choices_until_it_asks_its_own(tmp_path: Path) -> None:
    session = _session(tmp_path)
    facts = _facts()

    # A session started takes no count of its own: its sets read the choices' (choices.yaml's 12).
    assert session.place_count is None
    assert len(set_places(session, facts)) == 12
    assert len(set_places(session.replace(place_count=6), facts)) == 6


def test_a_profiles_places_follow_the_choices_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The settings' choices file says 5: the next set reads it, the profile asking none of its own.
    (tmp_path / "choices.yaml").write_text("place_count: 5\n", encoding="utf-8")
    monkeypatch.setenv("PACO_ASSISTANT_CHOICES_FILE", str(tmp_path / "choices.yaml"))
    get_settings.cache_clear()

    assert len(set_places(_session(tmp_path), _facts())) == 5


def test_a_session_that_cannot_be_read_is_never_resumed(tmp_path: Path) -> None:
    first = start("profile", ProcessingMode.ACTIVE, tmp_path)
    # A later session's file broken, another's folder left without one.
    (sessions_folder("profile", tmp_path) / "2").mkdir()
    (sessions_folder("profile", tmp_path) / "2" / SESSION_FILE).write_text("{")
    (sessions_folder("profile", tmp_path) / "3").mkdir()

    assert start("profile", ProcessingMode.ACTIVE, tmp_path) == first


def test_an_unended_session_is_resumed_and_afresh_starts_anew(tmp_path: Path) -> None:
    first = _kept_length(_session(tmp_path), 13)
    save(first, tmp_path)
    # A set's preprocessed records, as the sets keep them while the profile is asked.
    (session_folder(first, tmp_path) / RECORDS_FOLDER / "0a1b").mkdir(parents=True)

    assert start("profile", ACTIVE, tmp_path) == first
    # Another method's session is another.
    other = start("profile", ProcessingMode.PASSIVE_ACTIVE, tmp_path)
    assert other.id != first.id
    fresh = start("profile", ACTIVE, tmp_path, afresh=True)
    assert fresh.id != first.id and fresh.kept == ()
    assert start("profile", ACTIVE, tmp_path) == fresh

    assert end_replaced(fresh, tmp_path) == fresh
    # The one it replaces ended, its sets' records removed; the other method's goes on.
    assert load("profile", first.id, tmp_path).ended
    assert not (session_folder(first, tmp_path) / RECORDS_FOLDER).exists()
    assert not load("profile", other.id, tmp_path).ended
    # None left unended, a new one.
    save(fresh.replace(ended=True), tmp_path)
    assert start("profile", ACTIVE, tmp_path).id not in (first.id, fresh.id)


def test_records_the_cleaning_left_out_can_be_kept(profiles: Profiles, tmp_path: Path) -> None:
    _, profile, profile_folder = profiles["active"]
    facts = profile_facts(profile, profile_folder, ACTIVE)
    session = start("profile", ACTIVE, tmp_path)
    shortest = rows("window_length", facts, {})[:1]

    def made(kept: AssistantSession) -> tuple[ImageSet, list[str]]:
        told: list[str] = []
        image_set = make_set(
            session_folder(kept, tmp_path),
            "window_length",
            shortest,
            lambda row: processing(kept, row),
            places(facts, 5, 2),
            profile,
            profile_folder,
            workers=WORKERS,
            given=set(settings_of(kept)),
            kept_records=kept.records_kept,
            on_progress=told.append,
        )
        return image_set, told

    image_set, _ = made(session)
    # The stored profile's cleaning leaves out some of its shots, keeps others.
    records_left_out = tuple(image_set.left_out.records)
    left_out = records_left_out[0]
    cleaned = next(one.name for one in profile.records if one.name not in records_left_out)
    session = session.replace(records_left_out=records_left_out)
    with pytest.raises(ValueError, match=re.escape(cleaned)):
        keep_records(session, [cleaned])

    kept = keep_records(session, [left_out])

    assert kept.records_kept == (left_out,)
    again, told = made(kept)
    # The windows imaged again, with the record.
    assert [stage for stage in told if stage.startswith("imaging")]
    assert again.left_out == image_set.left_out


def test_run_lists_ignore_the_assistant_folder(profiles: Profiles, tmp_path: Path) -> None:
    shutil.copytree(profiles["active"][2], tmp_path / "records" / "profile")
    session = start("profile", ACTIVE, tmp_path / "processing")
    settings = Settings(
        records_dir=tmp_path / "records",
        modeling_dir=tmp_path / "modeling",
        processing_dir=tmp_path / "processing",
        workers=1,
    )

    assert session_folder(session, tmp_path / "processing").is_dir()
    assert folders.runs(settings, "profile") == []

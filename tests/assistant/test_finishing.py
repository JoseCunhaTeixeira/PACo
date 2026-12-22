"""The profile's end (paco.assistant.finishing): computed with the rows kept, every window's picks
asked, a stretch picked again within a band or left out, a hand pick taken as it is, and mode 0
inverted alone on the windows not left out, its choices recorded, the models the checks refuse
left out of the profile's section."""

import hashlib
import shutil
import threading
import time
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pytest
from assistant_profiles import KEPT_LENGTH, WORKERS, Profiles
from sigpipe.applications.profile.folder import being_computed, computing, load_image
from sigpipe.applications.profile.inversion import (
    RESULT_FILE,
    InversionSection,
    load_result,
    load_section_left_out,
)
from sigpipe.applications.profile.manifest import MANIFEST_FILE, RunManifest
from sigpipe.applications.profile.picking import (
    CURVES_FILE,
    PseudoSections,
    load_curves,
    load_mode_0,
    remove_pick,
    save_pick,
)
from sigpipe.applications.profile.products import load_product
from sigpipe.pipelines.steps.records import Mute
from sigpipe.running.tasks import Stopped

from paco.assistant import finishing, inversion
from paco.assistant.asking import question_said
from paco.assistant.checks.retries import Judgement
from paco.assistant.finishing import (
    INVERTED_BY_HAND,
    StoppedInversion,
    compute_profile,
    fix_picks,
    invert,
    picks_question,
    standing_models,
)
from paco.assistant.questions import QUESTIONS_FOLDER
from paco.assistant.record import (
    ASSISTANT_FILE,
    AssistantRun,
    Failure,
    Mark,
    Retry,
    WindowCheck,
    read_assistant_record,
    write_assistant_record,
)
from paco.assistant.session import (
    AssistantSession,
    PickFix,
    session_folder,
)
from paco.assistant.sets import RECORDS_FOLDER
from paco.folders import run_summary

# How far two frequencies may differ and be the same, Hz; two positions, m.
MARGIN_HZ = 1e-6
MARGIN_M = 1e-6


def _copy(
    computed: tuple[Path, AssistantSession], tmp_path: Path
) -> tuple[Path, Path, AssistantSession]:
    """The computed profile copied into `tmp_path`: its processing folder, its run's, the
    session."""
    processing_folder, session = computed
    shutil.copytree(processing_folder, tmp_path / "processing")
    assert session.run is not None
    return tmp_path / "processing", tmp_path / "processing" / "profile" / session.run, session


def _windows(run_folder: Path) -> list[tuple[float, str]]:
    """The run's windows that succeeded, by xmid, in order: (xmid, folder)."""
    manifest = RunManifest.load(run_folder / "run.json")
    return sorted((one.xmid_m, one.folder) for one in manifest.windows if one.status == "succeeded")


def _picked(run_folder: Path) -> list[tuple[float, str]]:
    """The run's windows holding a curve of mode 0, by xmid."""
    return [
        (xmid_m, folder)
        for xmid_m, folder in _windows(run_folder)
        if any(curve.mode == 0 for curve in load_curves(run_folder / folder))
    ]


def _all_but(run_folder: Path, inverted: list[tuple[float, str]]) -> list[float]:
    """The xmids of every window but `inverted`: those left out."""
    return [xmid_m for xmid_m, folder in _windows(run_folder) if (xmid_m, folder) not in inverted]


def test_the_profile_is_computed_with_the_kept_rows(
    computed: tuple[Path, AssistantSession],
) -> None:
    processing_folder, session = computed
    assert session.run is not None

    manifest = RunManifest.load(processing_folder / "profile" / session.run / "run.json")

    assert manifest.ended == "completed"
    assert manifest.processing.windowing.receiver_count == 9
    mute = manifest.processing.records.first(Mute)
    assert mute is not None
    assert (mute.min_velocity_m_per_s, mute.max_velocity_m_per_s) == (80.0, 1_500.0)


def test_the_profile_record_starts_with_the_sessions_history(
    computed: tuple[Path, AssistantSession],
) -> None:
    processing_folder, session = computed
    assert session.run is not None

    record = read_assistant_record(processing_folder / "profile" / session.run)

    # The rows kept, the settings given, then the profile computed.
    assert record is not None and record.session == f"profile/assistant/{session.id}"
    # Each said with who decided it: the user, or PACo.
    assert [(event.kind, event.by) for event in record.history] == [
        ("step", "user"),
        ("step", "user"),
        ("step", "user"),
        ("step", "user"),
        ("given", "user"),
        ("profile", "paco"),
        ("picks", "paco"),
    ]
    assert record.history[0].said == f"Window length: {KEPT_LENGTH}"
    # Each setting of the profile with its origin: yours, or a row's.
    origins = {one.setting: (one.value, one.origin) for one in record.settings}
    assert origins["sampling.iteration_count"] == ("1_500", "you")
    assert origins["windowing.receiver_count"] == ("9", "row")
    why = {one.setting: one.why for one in record.settings}
    assert why["windowing.receiver_count"] == f"Window length: {KEPT_LENGTH}"


def test_the_profile_s_history_says_its_failed_windows(
    computed: tuple[Path, AssistantSession],
    profiles: Profiles,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    processing_folder, run_folder, session = _copy(computed, tmp_path)
    # The profile's run with a window failed, as its runner leaves one.
    manifest = RunManifest.load(run_folder / "run.json")
    failed, *others = manifest.windows
    failed = failed.replace(status="failed", error="NoSegmentSelected: none kept.")
    manifest.replace(windows=(failed, *others)).save(run_folder / "run.json")

    def ran(*_: object, **__: object) -> Path:
        return run_folder  # the run as its runner left it

    monkeypatch.setattr(finishing, "run_chosen", ran)
    _, profile, profile_folder = profiles["active"]

    computed_again = compute_profile(
        session, profile, profile_folder, processing_folder, workers=WORKERS
    )

    assert computed_again.run == run_folder.name
    (said,) = [event.said for event in _record(run_folder).history if event.kind == "profile"]
    assert said.endswith(f"{len(manifest.windows)} windows, 1 failed.")


def test_the_picks_question_shows_every_window(
    computed: tuple[Path, AssistantSession], tmp_path: Path
) -> None:
    processing_folder, run_folder, session = _copy(computed, tmp_path)
    # The middles as an arc length leaves them, a hair off their round values.
    manifest = RunManifest.load(run_folder / MANIFEST_FILE)
    noisy = tuple(window.replace(xmid_m=window.xmid_m + 3e-15) for window in manifest.windows)
    manifest.replace(windows=noisy).save(run_folder / MANIFEST_FILE)

    question = picks_question(session, processing_folder)

    # Written without the floats' noise.
    written = question.model_dump_json()
    assert "000000000" not in written and "999999999" not in written

    windows = _windows(run_folder)
    assert (question.kind, question.step, question.run) == ("picks", None, f"profile/{session.run}")
    assert question.places_m == pytest.approx([xmid_m for xmid_m, _ in windows], abs=MARGIN_M)
    (row,) = question.rows
    assert len(row.pictures) == len(windows)
    for picture, (xmid_m, _) in zip(row.pictures, windows, strict=True):
        assert picture is not None and abs(picture.xmid_m - xmid_m) <= MARGIN_M
        assert (processing_folder / question.session / picture.file).is_file()
    assert (question.step_number, question.step_count) == (5, 5)


def test_a_window_that_failed_says_why_at_the_picks(
    computed: tuple[Path, AssistantSession], tmp_path: Path
) -> None:
    processing_folder, run_folder, session = _copy(computed, tmp_path)
    # A window failed, as the run's manifest says one did.
    manifest = RunManifest.load(run_folder / "run.json")
    failed, *others = manifest.windows
    why = "The FK selection kept none of the 30 segments (|FK ratio| > 0.2). Lower its threshold."
    failed = failed.replace(status="failed", error=f"NoSegmentSelected: {why}")
    manifest.replace(windows=(failed, *others)).save(run_folder / "run.json")

    question = picks_question(session, processing_folder)

    (row,) = question.rows
    errors = dict(zip(question.places_m, row.errors, strict=True))
    # In the page's words: its step as the pages name it.
    said = "Segment selection kept no segment."
    assert errors.pop(failed.xmid_m) == said
    assert set(errors.values()) == {None}
    # Said with the picks, as a set says it.
    assert f"1 of {len(row.errors)} windows failed: {said}" in question_said(question)


def test_the_picks_say_in_how_many_windows_mode_0_is_picked(
    computed: tuple[Path, AssistantSession], tmp_path: Path
) -> None:
    processing_folder, run_folder, session = _copy(computed, tmp_path)
    # A window's mode 0 taken out, as PAC's picking page does.
    (_, folder), *others = _picked(run_folder)
    remove_pick(run_folder / folder, load_image(run_folder / folder), 0)

    question = picks_question(session, processing_folder)

    assert question.picked_m == pytest.approx([xmid_m for xmid_m, _ in others], abs=MARGIN_M)
    said = question_said(question)
    assert f"mode 0 picked in {len(others)} of {len(question.places_m)} windows" in said
    # Where they are, for the model to name them: their middles, evenly spaced.
    first_m, second_m, *_, last_m = question.places_m
    assert f"xmid {first_m:g} to {last_m:g} m every {second_m - first_m:g} m" in said


def test_a_cut_stretch_is_picked_again_within_its_band(
    computed: tuple[Path, AssistantSession], tmp_path: Path
) -> None:
    processing_folder, run_folder, session = _copy(computed, tmp_path)
    picked = _picked(run_folder)
    (first_m, _), (second_m, _) = picked[:2]
    before = {folder: load_curves(run_folder / folder) for _, folder in picked[2:]}
    highest = max(
        float(curve.frequencies_hz.max())
        for _, folder in picked[:2]
        for curve in load_curves(run_folder / folder)
        if curve.mode == 0
    )
    cut_hz = highest / 2

    fixed = fix_picks(
        session,
        [PickFix(from_m=first_m, to_m=second_m, max_frequency_hz=cut_hz)],
        processing_folder,
        workers=WORKERS,
    )

    assert fixed.fixes == (PickFix(from_m=first_m, to_m=second_m, max_frequency_hz=cut_hz),)
    for _, folder in picked[:2]:
        for curve in load_curves(run_folder / folder):
            if curve.mode == 0:
                assert float(curve.frequencies_hz.max()) <= cut_hz + MARGIN_HZ
    # The other windows' picks as they were.
    assert {folder: load_curves(run_folder / folder) for _, folder in picked[2:]} == before


def test_a_stretch_left_out_is_not_inverted(
    computed: tuple[Path, AssistantSession], tmp_path: Path
) -> None:
    processing_folder, run_folder, session = _copy(computed, tmp_path)
    picked = _picked(run_folder)
    (left_out_m, left_out), (inverted_m, inverted) = picked[:2]
    after_m = [xmid_m for xmid_m, _ in _windows(run_folder) if xmid_m > inverted_m + MARGIN_M]
    # Every window with a curve but the second left out by typed fixes.
    fixed = fix_picks(
        session,
        [
            PickFix(from_m=left_out_m, to_m=left_out_m, max_frequency_hz=None),
            PickFix(from_m=after_m[0], to_m=after_m[-1], max_frequency_hz=None),
        ],
        processing_folder,
        workers=WORKERS,
    )
    assert fixed.left_out_m == pytest.approx([left_out_m, *after_m])

    ended = invert(fixed, processing_folder, workers=WORKERS)

    assert ended.ended
    assert load_result(run_folder / left_out) is None
    assert load_result(run_folder / inverted) is not None
    assert inverted_m not in ended.left_out_m


def test_the_windows_left_out_at_the_inversion_are_in_place_of_those_before(
    computed: tuple[Path, AssistantSession], tmp_path: Path
) -> None:
    processing_folder, run_folder, session = _copy(computed, tmp_path)
    picked = _picked(run_folder)
    (typed_m, typed), (_, inverted) = picked[:2]
    # Left out by a typed fix, then taken back on the picks page, which gives every window left
    # out.
    fixed = fix_picks(
        session,
        [PickFix(from_m=typed_m, to_m=typed_m, max_frequency_hz=None)],
        processing_folder,
        workers=WORKERS,
    )
    assert picks_question(fixed, processing_folder).left_out_m == pytest.approx(
        sorted([typed_m, *_refused_m(run_folder)])
    )

    ended = invert(fixed, processing_folder, _all_but(run_folder, picked[:2]), workers=WORKERS)

    assert load_result(run_folder / typed) is not None
    assert load_result(run_folder / inverted) is not None
    assert typed_m not in ended.left_out_m


def test_a_window_left_out_that_the_profile_has_not_is_refused(
    computed: tuple[Path, AssistantSession], tmp_path: Path
) -> None:
    processing_folder, run_folder, session = _copy(computed, tmp_path)
    (first_m, _), (second_m, _) = _windows(run_folder)[:2]

    # Midway between two windows' middles: the two named, nothing inverted.
    with pytest.raises(ValueError, match=f"{first_m:g} m and {second_m:g} m"):
        invert(session, processing_folder, [(first_m + second_m) / 2], workers=WORKERS)

    assert all(load_result(run_folder / folder) is None for _, folder in _windows(run_folder))


def test_a_stretch_holding_no_window_is_refused(
    computed: tuple[Path, AssistantSession], tmp_path: Path
) -> None:
    processing_folder, run_folder, session = _copy(computed, tmp_path)
    last_m = _windows(run_folder)[-1][0]

    with pytest.raises(ValueError, match=f"{last_m:g} m"):
        fix_picks(
            session,
            [PickFix(from_m=last_m + 100, to_m=last_m + 200, max_frequency_hz=None)],
            processing_folder,
            workers=WORKERS,
        )


def test_a_fix_saves_the_profile_and_is_said(
    computed: tuple[Path, AssistantSession], tmp_path: Path
) -> None:
    processing_folder, run_folder, session = _copy(computed, tmp_path)
    picked = _picked(run_folder)
    (first_m, _), (second_m, _), (left_out_m, _) = picked[:3]

    fixed = fix_picks(
        session,
        [
            PickFix(from_m=first_m, to_m=second_m, max_frequency_hz=20.0),
            PickFix(from_m=left_out_m, to_m=left_out_m, max_frequency_hz=None),
        ],
        processing_folder,
        workers=WORKERS,
    )

    # The profile along the windows, as PAC's picks page shows it, saved again.
    assert load_product(run_folder, PseudoSections) is not None
    cut = [
        xmid_m
        for xmid_m, _ in _windows(run_folder)
        if first_m - MARGIN_M <= xmid_m <= second_m + MARGIN_M
    ]
    said = question_said(picks_question(fixed, processing_folder))
    assert f"Picked again below 20 Hz, your band: {len(cut)} windows" in said
    assert f"left out: {left_out_m:g} m" in said


def test_a_fix_whose_band_holds_nothing_keeps_the_curves(
    computed: tuple[Path, AssistantSession], tmp_path: Path
) -> None:
    # Below 0.5 Hz no image holds a ridge: the curves stay, said so, none refused.
    processing_folder, run_folder, session = _copy(computed, tmp_path)
    picked = _picked(run_folder)
    (first_m, first), (second_m, second) = picked[:2]
    before = {folder: load_mode_0(run_folder / folder) for folder in (first, second)}

    fixed = fix_picks(
        session,
        [PickFix(from_m=first_m, to_m=second_m, max_frequency_hz=0.5)],
        processing_folder,
        workers=WORKERS,
    )

    assert {folder: load_mode_0(run_folder / folder) for folder in before} == before
    question = picks_question(fixed, processing_folder)
    said = question_said(question)
    assert "Nothing below 0.5 Hz to pick again, its curve kept: 2 windows" in said
    kept = [one for one in question.windows if abs(one.xmid_m - first_m) <= MARGIN_M]
    assert kept and kept[0].verdict != "refused"


def test_only_the_fixes_standing_are_said(
    computed: tuple[Path, AssistantSession], tmp_path: Path
) -> None:
    # The same stretch fixed twice: the second fix stands, the first is no longer said.
    processing_folder, run_folder, session = _copy(computed, tmp_path)
    (first_m, _), (second_m, _) = _picked(run_folder)[:2]
    for max_frequency_hz in (20.0, 25.0):
        session = fix_picks(
            session,
            [PickFix(from_m=first_m, to_m=second_m, max_frequency_hz=max_frequency_hz)],
            processing_folder,
            workers=WORKERS,
        )

    said = question_said(picks_question(session, processing_folder))

    assert "below 25 Hz" in said and "below 20 Hz" not in said


def test_a_fix_of_no_stretch_is_refused(
    computed: tuple[Path, AssistantSession], tmp_path: Path
) -> None:
    processing_folder, _, session = _copy(computed, tmp_path)

    with pytest.raises(ValueError, match="No stretch given"):
        fix_picks(session, [], processing_folder, workers=WORKERS)


def test_an_ended_session_keeps_no_records_of_its_sets(
    computed: tuple[Path, AssistantSession], tmp_path: Path
) -> None:
    # A set's preprocessed records, as the sets keep them while the profile is asked (a copy of the
    # records a row's preprocessing made, by its key), beside a question.
    processing_folder, run_folder, session = _copy(computed, tmp_path)
    folder = session_folder(session, processing_folder)
    (folder / RECORDS_FOLDER / "0a1b").mkdir(parents=True)
    (folder / RECORDS_FOLDER / "0a1b" / "1.mseed").write_bytes(b"preprocessed")
    (folder / QUESTIONS_FOLDER).mkdir(exist_ok=True)
    (folder / QUESTIONS_FOLDER / "1.json").write_text("{}")

    ended = invert(
        session, processing_folder, _all_but(run_folder, _picked(run_folder)[:1]), workers=WORKERS
    )

    # Gone with the session's end (the run keeps its own records); its questions kept.
    assert ended.ended
    assert not (folder / RECORDS_FOLDER).exists()
    assert (folder / QUESTIONS_FOLDER / "1.json").is_file()


def test_nothing_to_invert_is_refused(
    computed: tuple[Path, AssistantSession], tmp_path: Path
) -> None:
    processing_folder, run_folder, session = _copy(computed, tmp_path)
    every_m = [xmid_m for xmid_m, _ in _windows(run_folder)]

    with pytest.raises(ValueError, match="Nothing to invert: every window picked is left out"):
        invert(session, processing_folder, every_m, workers=WORKERS)

    assert not any(load_result(run_folder / folder) for _, folder in _windows(run_folder))


def test_a_hand_pick_is_what_the_inversion_takes(
    computed: tuple[Path, AssistantSession], tmp_path: Path
) -> None:
    processing_folder, run_folder, session = _copy(computed, tmp_path)
    (xmid_m, folder) = _picked(run_folder)[0]
    # The user's own pick, as PAC's picking page saves it: mode 0, 10 % faster.
    (curve,) = [one for one in load_curves(run_folder / folder) if one.mode == 0]
    hand = curve.replace(velocities_m_per_s=curve.velocities_m_per_s * 1.1)
    save_pick(run_folder / folder, load_image(run_folder / folder), hand)

    invert(session, processing_folder, _all_but(run_folder, [(xmid_m, folder)]), workers=WORKERS)

    result = load_result(run_folder / folder)
    assert result is not None
    (observed,) = result.observed_curves
    np.testing.assert_allclose(observed.velocities_m_per_s, hand.velocities_m_per_s)


def test_the_inversion_record_keeps_its_choices(
    computed: tuple[Path, AssistantSession], tmp_path: Path
) -> None:
    processing_folder, run_folder, session = _copy(computed, tmp_path)
    (xmid_m, folder) = _picked(run_folder)[0]

    invert(session, processing_folder, _all_but(run_folder, [(xmid_m, folder)]), workers=WORKERS)

    record = read_assistant_record(run_folder)
    assert record is not None
    choices = record.windows[folder]
    assert choices and all(choice.why for choice in choices)
    assert {choice.setting for choice in choices} >= {"prior.max_depth_m"}
    # The iterations the user gave: the chains' own, none chosen.
    assert "sampling.iteration_count" not in {choice.setting for choice in choices}
    # Every other window left out by the user, as PAC's pages show it.
    assert record.left_out == tuple(one for _, one in _windows(run_folder) if one != folder)
    # Its model's check, and its file as PACo saved it: one inverted again since is the user's.
    assert set(record.models) == {folder}
    saved = (run_folder / folder / RESULT_FILE).read_bytes()
    assert record.model_digests == {folder: hashlib.sha256(saved).hexdigest()}


def test_a_stretch_given_backwards_is_the_same_stretch(
    computed: tuple[Path, AssistantSession], tmp_path: Path
) -> None:
    processing_folder, run_folder, session = _copy(computed, tmp_path)
    (first_m, _), (second_m, _) = _picked(run_folder)[:2]

    fixed = fix_picks(
        session,
        [PickFix(from_m=second_m, to_m=first_m, max_frequency_hz=None)],
        processing_folder,
        workers=WORKERS,
    )

    assert fixed.left_out_m == pytest.approx([first_m, second_m])


def test_the_picks_question_says_each_windows_check(
    computed: tuple[Path, AssistantSession], tmp_path: Path
) -> None:
    processing_folder, run_folder, session = _copy(computed, tmp_path)
    _refuse_last(run_folder)

    question = picks_question(session, processing_folder)

    # Each window as its checks judged it, in order along the profile.
    record = _record(run_folder)
    checks = [record.curves[folder] for _, folder in _windows(run_folder)]
    assert [state.xmid_m for state in question.windows] == pytest.approx(question.places_m)
    assert [(state.verdict, state.marks, state.repicked) for state in question.windows] == [
        (check.verdict, check.marks, bool(check.retries)) for check in checks
    ]
    assert (record.history[-1].kind, record.history[-1].by) == ("picks", "paco")
    refused = sum(check.verdict == "refused" for check in checks)
    assert f"{refused} refused" in question_said(question)


def test_a_refused_window_starts_left_out(
    computed: tuple[Path, AssistantSession], tmp_path: Path
) -> None:
    processing_folder, run_folder, session = _copy(computed, tmp_path)
    refused_m = [_refuse_last(run_folder)]

    assert picks_question(session, processing_folder).left_out_m == pytest.approx(refused_m)
    # Inverted with no window named, as the chat may: left out still.
    invert(session, processing_folder, workers=WORKERS)
    for xmid_m, folder in _windows(run_folder):
        refused = any(abs(xmid_m - one) <= MARGIN_M for one in refused_m)
        assert (load_result(run_folder / folder) is None) == refused


def test_a_refused_window_inverted_anyway_is_recorded_as_taken_back(
    computed: tuple[Path, AssistantSession], tmp_path: Path
) -> None:
    processing_folder, run_folder, session = _copy(computed, tmp_path)
    refused_m = _refuse_last(run_folder)
    (refused,) = [
        folder for xmid_m, folder in _windows(run_folder) if abs(xmid_m - refused_m) <= MARGIN_M
    ]

    # It alone inverted: every other window left out, it taken back.
    invert(
        session, processing_folder, _all_but(run_folder, [(refused_m, refused)]), workers=WORKERS
    )

    record = _record(run_folder)
    assert record.taken_back == (refused,)
    assert (record.history[-1].kind, record.history[-1].by) == ("inversion", "paco")


def test_an_inversion_s_history_counts_the_windows_that_failed(
    computed: tuple[Path, AssistantSession], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    processing_folder, run_folder, session = _copy(computed, tmp_path)
    inverted = _windows(run_folder)[:2]
    real = finishing.invert_windows

    def failing_the_last(
        run_folder: Path, units: Sequence[str], *args: object, **kwargs: object
    ) -> object:
        # The last window's inversion failed, the other inverted.
        choices, models, failures = real(run_folder, units[:-1], *args, **kwargs)  # pyright: ignore[reportArgumentType]
        return choices, models, (*failures, Failure(where=units[-1], error="RuntimeError: died"))

    monkeypatch.setattr(finishing, "invert_windows", failing_the_last)

    invert(session, processing_folder, _all_but(run_folder, inverted), workers=WORKERS)

    said = _record(run_folder).history[-1].said
    assert said.startswith("The profile inverted: 2 windows, 1 failed, ")


def test_a_hand_pick_after_the_checks_is_trusted(
    computed: tuple[Path, AssistantSession], tmp_path: Path
) -> None:
    processing_folder, run_folder, session = _copy(computed, tmp_path)
    refused_m = _refuse_last(run_folder)
    (folder,) = [one for xmid_m, one in _windows(run_folder) if abs(xmid_m - refused_m) <= MARGIN_M]
    # Picked by hand on PAC's picking page once checked: its curve saved after the checks'.
    curve = load_mode_0(run_folder / folder)
    hand = curve.replace(velocities_m_per_s=0.9 * curve.velocities_m_per_s)
    save_pick(run_folder / folder, load_image(run_folder / folder), hand)

    question = picks_question(session, processing_folder)

    (state,) = [one for one in question.windows if abs(one.xmid_m - refused_m) <= MARGIN_M]
    assert state.verdict == "passed" and [mark.check for mark in state.marks] == ["by_hand"]
    # Passed, it no longer starts left out.
    assert not any(abs(one - refused_m) <= MARGIN_M for one in question.left_out_m)


def test_a_run_copied_without_its_files_times_keeps_its_checks(
    computed: tuple[Path, AssistantSession], tmp_path: Path
) -> None:
    processing_folder, session = computed
    # Copied as cp -r or scp -r copy: every file written anew, none of its times kept.
    shutil.copytree(processing_folder, tmp_path / "processing", copy_function=shutil.copy)
    assert session.run is not None
    run_folder = tmp_path / "processing" / "profile" / session.run

    question = picks_question(session, tmp_path / "processing")

    # PACo's checks as they were: none taken for the user's.
    checks = _record(run_folder).curves
    assert [(state.verdict, state.marks) for state in question.windows] == [
        (checks[folder].verdict, checks[folder].marks) for _, folder in _windows(run_folder)
    ]


def test_a_curve_taken_out_by_hand_keeps_no_check(
    computed: tuple[Path, AssistantSession], tmp_path: Path
) -> None:
    processing_folder, run_folder, session = _copy(computed, tmp_path)
    (xmid_m, folder), *_ = _picked(run_folder)
    # Mode 0 taken out on PAC's picking page once checked: nothing left to judge.
    remove_pick(run_folder / folder, load_image(run_folder / folder), 0)

    question = picks_question(session, processing_folder)

    assert not any(abs(state.xmid_m - xmid_m) <= MARGIN_M for state in question.windows)


def test_a_fixed_stretch_is_checked_again_within_the_users_band(
    computed: tuple[Path, AssistantSession], tmp_path: Path
) -> None:
    processing_folder, run_folder, session = _copy(computed, tmp_path)
    (first_m, first), (second_m, second) = _picked(run_folder)[:2]

    fixed = fix_picks(
        session,
        [PickFix(from_m=first_m, to_m=second_m, max_frequency_hz=20.0)],
        processing_folder,
        workers=WORKERS,
    )

    # Their checks the new curves': PACo's re-pick, not taken for the user's.
    record = _record(run_folder)
    for folder in (first, second):
        saved = hashlib.sha256((run_folder / folder / CURVES_FILE).read_bytes()).hexdigest()
        assert record.curve_digests[folder] == saved
        # No retry changes the band the user gave.
        bands = [
            set(retry.settings) & {"min_frequency_hz", "max_frequency_hz"}
            for retry in record.curves[folder].retries
        ]
        assert not any(bands)
    states = picks_question(fixed, processing_folder).windows
    assert not any(mark.check == "by_hand" for state in states for mark in state.marks)
    assert record.history[-1].kind == "picks" and "below 20 Hz" in record.history[-1].said
    assert record.history[-1].by == "user"  # the stretch the user asked to pick again


def test_a_profile_stopped_while_checked_records_the_choices_that_made_it(
    computed: tuple[Path, AssistantSession],
    tmp_path: Path,
    profiles: Profiles,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    processing_folder, run_folder, session = _copy(computed, tmp_path)
    (run_folder / ASSISTANT_FILE).unlink()
    _, profile, profile_folder = profiles["active"]
    stop = threading.Event()

    def computed_then_stopped(*_: object, **__: object) -> Path:
        # The profile computed, then stopped while its curves are checked.
        stop.set()
        return run_folder

    monkeypatch.setattr(finishing, "run_chosen", computed_then_stopped)

    with pytest.raises(Stopped) as raised:
        compute_profile(
            session.replace(run=None),
            profile,
            profile_folder,
            processing_folder,
            workers=WORKERS,
            stop=stop,
        )

    # The run computed whole, as the stop says it: its windows kept.
    kept = raised.value.kept
    assert isinstance(kept, RunManifest) and kept.run_id == run_folder.name
    # Its record: the choices that made it, then the stop; no window checked.
    record = read_assistant_record(run_folder)
    assert record is not None and record.curves == {}
    assert record.history[:-1] == session.history
    finished = sum(window.status == "succeeded" for window in kept.windows)
    assert (record.history[-1].kind, record.history[-1].by) == ("profile", "user")
    assert record.history[-1].said == (
        f"The profile stopped: run {run_folder.name}, {finished} windows finished."
    )


def test_a_profile_stopped_while_computed_records_the_choices_that_made_it(
    computed: tuple[Path, AssistantSession],
    tmp_path: Path,
    profiles: Profiles,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    processing_folder, run_folder, session = _copy(computed, tmp_path)
    (run_folder / ASSISTANT_FILE).unlink()
    _, profile, profile_folder = profiles["active"]

    def stopped(*_: object, **__: object) -> Path:
        # The profile's run stopped as its windows are computed: its manifest kept.
        raise Stopped(RunManifest.load(run_folder / MANIFEST_FILE))

    monkeypatch.setattr(finishing, "run_chosen", stopped)

    with pytest.raises(Stopped):
        compute_profile(
            session.replace(run=None),
            profile,
            profile_folder,
            processing_folder,
            workers=WORKERS,
            stop=threading.Event(),
        )

    record = read_assistant_record(run_folder)
    assert record is not None and record.curves == {}
    assert record.history[:-1] == session.history
    assert record.history[-1].said.startswith(f"The profile stopped: run {run_folder.name}, ")


def test_the_profile_s_record_is_written_while_the_run_is_held(
    computed: tuple[Path, AssistantSession],
    tmp_path: Path,
    profiles: Profiles,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # A page reading the run between the checks and the record would see the record half done.
    processing_folder, run_folder, session = _copy(computed, tmp_path)
    (run_folder / ASSISTANT_FILE).unlink()
    _, profile, profile_folder = profiles["active"]
    monkeypatch.setattr(finishing, "run_chosen", lambda *_, **__: run_folder)  # pyright: ignore[reportUnknownLambdaType]
    held: list[bool] = []
    writing = finishing.write_assistant_record

    def write(record: AssistantRun, folder: Path) -> None:
        held.append(being_computed(folder))
        writing(record, folder)

    monkeypatch.setattr(finishing, "write_assistant_record", write)

    compute_profile(
        session.replace(run=None), profile, profile_folder, processing_folder, workers=WORKERS
    )

    assert held == [True]
    held.clear()
    updating = finishing.update_assistant_record

    def update(folder: Path, *args: object, **kwargs: object) -> None:
        held.append(being_computed(folder))
        updating(folder, *args, **kwargs)  # pyright: ignore[reportArgumentType]

    monkeypatch.setattr(finishing, "update_assistant_record", update)
    invert(
        session, processing_folder, _all_but(run_folder, _picked(run_folder)[:1]), workers=WORKERS
    )
    assert held == [True]


def test_a_run_held_a_moment_by_a_page_is_waited_for(tmp_path: Path) -> None:
    # A page asking whether the run is being computed holds it a moment: PACo waits, then holds it.
    run_folder = tmp_path / "run"
    run_folder.mkdir()
    holding = threading.Event()

    def page() -> None:
        with computing(run_folder):
            holding.set()
            time.sleep(0.3)

    reader = threading.Thread(target=page)
    reader.start()
    assert holding.wait(5)
    with finishing.held(run_folder):
        assert being_computed(run_folder)
    reader.join()


def _record(run_folder: Path) -> AssistantRun:
    record = read_assistant_record(run_folder)
    assert record is not None
    return record


def _refuse_last(run_folder: Path) -> float:
    """The run's last window refused, as PACo's checks refuse the air wave, in its record (its
    curve the one they checked): its xmid."""
    xmid_m, folder = _windows(run_folder)[-1]
    record = _record(run_folder)
    said = "57 % of its wavelength range at 330-345 m/s: the air wave."
    refused = WindowCheck(
        verdict="refused", marks=(Mark(check="air_wave", said=said, refuses=True),)
    )
    write_assistant_record(record.replace(curves={**record.curves, folder: refused}), run_folder)
    return xmid_m


def _refused_m(run_folder: Path) -> list[float]:
    """The xmids of the run's windows its checks refused, in order."""
    record = _record(run_folder)
    return [
        xmid_m
        for xmid_m, folder in _windows(run_folder)
        if folder in record.curves and record.curves[folder].verdict == "refused"
    ]


def test_a_stopped_reinversion_keeps_the_windows_finished(
    computed: tuple[Path, AssistantSession], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    processing_folder, run_folder, session = _copy(computed, tmp_path)
    before = read_assistant_record(run_folder)
    stop = threading.Event()

    def judged(*_: object) -> Judgement:
        # Every model asks a wider bound, the stop set as they are judged: the re-inversions
        # stopped.
        stop.set()
        retry = Retry(checks=("at_vs_bound",), settings={"prior.min_shear_velocity_m_per_s": 10.0})
        return Judgement(marks=(Mark(check="at_vs_bound", said="Piled."),), retries=(retry,))

    monkeypatch.setattr(inversion, "judge_model", judged)

    with pytest.raises(Stopped) as stopped:
        invert(session, processing_folder, workers=WORKERS, stop=stop)

    # Each window's first inversion kept, and recorded with its check: the record's inversion
    # said stopped, its windows those first inverted.
    inverted = {
        folder for _, folder in _picked(run_folder) if load_result(run_folder / folder) is not None
    }
    record = _record(run_folder)
    assert isinstance(stopped.value.kept, StoppedInversion)
    assert inverted and set(stopped.value.kept.windows) == set(record.models) == inverted
    assert before is not None and record.history[: len(before.history)] == before.history
    assert "stopped" in record.history[-1].said


def test_a_stopped_inversion_records_the_windows_it_inverted(
    computed: tuple[Path, AssistantSession], tmp_path: Path
) -> None:
    processing_folder, run_folder, session = _copy(computed, tmp_path)
    inverted = _picked(run_folder)[:3]
    stop = threading.Event()

    # Stopped as the first window ends.
    with pytest.raises(Stopped) as stopped:
        invert(
            session,
            processing_folder,
            _all_but(run_folder, inverted),
            workers=WORKERS,
            stop=stop,
            on_progress=lambda _: stop.set(),
        )

    # The windows it inverted said, each checked as PACo's, not the user's.
    assert isinstance(stopped.value.kept, StoppedInversion)
    kept = stopped.value.kept.windows
    assert kept and set(kept) <= {folder for _, folder in inverted}
    record = _record(run_folder)
    assert set(record.models) == set(kept)
    assert standing_models(run_folder, record) == {folder: record.models[folder] for folder in kept}
    assert "stopped" in record.history[-1].said


def test_an_inversion_after_a_stopped_one_keeps_the_models_it_left_and_says_so(
    computed: tuple[Path, AssistantSession], tmp_path: Path
) -> None:
    processing_folder, run_folder, session = _copy(computed, tmp_path)
    picked = _picked(run_folder)
    first, then = picked[:3], picked[3:5]
    stop = threading.Event()
    with pytest.raises(Stopped) as stopped:
        invert(
            session,
            processing_folder,
            _all_but(run_folder, first),
            workers=WORKERS,
            stop=stop,
            on_progress=lambda _: stop.set(),
        )
    assert isinstance(stopped.value.kept, StoppedInversion)
    kept = stopped.value.kept.windows
    before = _record(run_folder).models

    # Other windows inverted, the first ones left out: the models the stop kept stay, each with
    # its check, and the history says so.
    invert(session, processing_folder, _all_but(run_folder, then), workers=WORKERS)

    record = _record(run_folder)
    assert {folder for _, folder in then} <= set(record.models)
    assert {folder: record.models[folder] for folder in kept} == {
        folder: before[folder] for folder in kept
    }
    assert f"{len(kept)} inverted before kept" in record.history[-1].said
    # Said to the chat with the run's summary, which counts every model.
    assert run_summary(run_folder).last_done == record.history[-1].said


def test_a_refused_model_is_left_out_of_the_profiles_section(
    computed: tuple[Path, AssistantSession], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    processing_folder, run_folder, session = _copy(computed, tmp_path)
    inverted = _picked(run_folder)[:3]
    (_, refused), *kept = inverted

    # Every model passing its own checks, the first refused along the profile: the checks stood in
    # for.
    def judged(*_: object) -> Judgement:
        return Judgement(marks=(), retries=())

    def along(_: Path, units: Sequence[str]) -> dict[str, tuple[Mark, ...]]:
        mark = Mark(check="prior_only", said="The data inform no depth.", refuses=True)
        return {refused: (mark,)} if refused in units else {}

    monkeypatch.setattr(inversion, "judge_model", judged)
    monkeypatch.setattr(inversion, "check_profile_models", along)

    invert(session, processing_folder, _all_but(run_folder, inverted), workers=WORKERS)

    # Its inversion kept, out of the profile's section, the others in it.
    assert _record(run_folder).models[refused].verdict == "refused"
    assert load_result(run_folder / refused) is not None
    assert load_section_left_out(run_folder) == {refused}
    section = load_product(run_folder, InversionSection)
    assert section is not None and section.plain is not None
    assert [one.position_m for one in section.plain.windows] == pytest.approx(
        [xmid_m for xmid_m, _ in kept]
    )


def test_a_model_inverted_again_by_hand_is_the_users(
    computed: tuple[Path, AssistantSession], tmp_path: Path
) -> None:
    _, run_folder, _ = _copy(computed, tmp_path)
    (_, standing), (_, by_hand) = _picked(run_folder)[:2]
    # Two windows' results as PACo saved them, the second inverted again since (PAC's page).
    for folder in (standing, by_hand):
        (run_folder / folder / RESULT_FILE).write_bytes(folder.encode())
    digests = {
        folder: hashlib.sha256(folder.encode()).hexdigest() for folder in (standing, by_hand)
    }
    (run_folder / by_hand / RESULT_FILE).write_bytes(b"inverted again")
    mark = Mark(check="prior_only", said="The data inform no depth.", refuses=True)
    check = WindowCheck(verdict="refused", marks=(mark,))
    record = AssistantRun(models={standing: check, by_hand: check}, model_digests=digests)

    # PACo's check where its model stands, the user's where it changed; none where none inverted.
    assert standing_models(run_folder, record) == {standing: check, by_hand: INVERTED_BY_HAND}
    # A window alone: judged alone.
    assert standing_models(run_folder, record, (by_hand,)) == {by_hand: INVERTED_BY_HAND}

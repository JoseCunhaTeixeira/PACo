"""The line's end (paco.assistant.finishing): computed with the rows kept, every window's picks
asked, a stretch picked again within a band or left out, a hand pick taken as it is, and mode 0
inverted alone on the windows not left out, its choices recorded."""

import shutil
from pathlib import Path

import numpy as np
import pytest
from assistant_lines import SHORT_SAMPLING, WORKERS, Lines
from sigpipe.applications.line.folder import load_image
from sigpipe.applications.line.inversion import load_result
from sigpipe.applications.line.manifest import RunManifest
from sigpipe.applications.line.picking import PseudoSections, load_curves, remove_pick, save_pick
from sigpipe.applications.line.processing import ProcessingMode
from sigpipe.applications.line.products import load_product
from sigpipe.pipelines.steps.records import Mute

from paco.assistant.asking import question_said
from paco.assistant.finishing import compute_line, fix_picks, invert, picks_question
from paco.assistant.questions import QUESTIONS_FOLDER
from paco.assistant.record import read_assistant_record
from paco.assistant.session import (
    AssistantSession,
    PickFix,
    give,
    keep,
    save,
    session_folder,
    settings_of,
    start,
)
from paco.assistant.sets import RECORDS_FOLDER
from paco.assistant.steps import line_facts, rows

# How far two frequencies may differ and be the same, Hz; two positions, m.
MARGIN_HZ = 1e-6
MARGIN_M = 1e-6
# The rows kept: the window length of 9 receivers, then each step's first, the standard mute.
KEPT_LENGTH = "9 receivers"


@pytest.fixture(scope="module")
def computed(
    lines: Lines, tmp_path_factory: pytest.TempPathFactory
) -> tuple[Path, AssistantSession]:
    """The stored line computed once with its rows kept, in a processing folder of its own: the
    folder and the session."""
    _, profile, profile_folder = lines["active"]
    processing_folder = tmp_path_factory.mktemp("finishing") / "processing"
    facts = line_facts(profile, profile_folder, ProcessingMode.ACTIVE)
    session = start("line", ProcessingMode.ACTIVE, processing_folder)
    (length,) = [row for row in rows("window_length", facts, {}) if row.label == KEPT_LENGTH]
    session = keep(session, length)
    session = keep(session, rows("shots_used", facts, settings_of(session))[0])
    session = keep(session, rows("mute", facts, settings_of(session))[1])  # the standard
    session = keep(session, rows("image_stacking", facts, settings_of(session))[0])
    session = give(
        session,
        {
            "sampling.iteration_count": SHORT_SAMPLING.iteration_count,
            "sampling.chain_count": SHORT_SAMPLING.chain_count,
        },
    )
    session = compute_line(session, profile, profile_folder, processing_folder, workers=WORKERS)
    save(session, processing_folder)
    return processing_folder, session


def _copy(
    computed: tuple[Path, AssistantSession], tmp_path: Path
) -> tuple[Path, Path, AssistantSession]:
    """The computed line copied into `tmp_path`: its processing folder, its run's, the session."""
    processing_folder, session = computed
    shutil.copytree(processing_folder, tmp_path / "processing")
    assert session.run is not None
    return tmp_path / "processing", tmp_path / "processing" / "line" / session.run, session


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


def test_the_line_is_computed_with_the_kept_rows(computed: tuple[Path, AssistantSession]) -> None:
    processing_folder, session = computed
    assert session.run is not None

    manifest = RunManifest.load(processing_folder / "line" / session.run / "run.json")

    assert manifest.ended == "completed"
    assert manifest.processing.windowing.receiver_count == 9
    mute = manifest.processing.records.first(Mute)
    assert mute is not None
    assert (mute.min_velocity_m_per_s, mute.max_velocity_m_per_s) == (80.0, 1_500.0)


def test_the_line_record_starts_with_the_sessions_history(
    computed: tuple[Path, AssistantSession],
) -> None:
    processing_folder, session = computed
    assert session.run is not None

    record = read_assistant_record(processing_folder / "line" / session.run)

    # The rows kept, the settings given, then the line computed.
    assert record is not None and record.session == f"line/assistant/{session.id}"
    assert [event.kind for event in record.history] == [
        "step",
        "step",
        "step",
        "step",
        "given",
        "line",
    ]
    assert record.history[0].said == f"Window length: {KEPT_LENGTH}"
    # Each setting of the line with its origin: yours, or a row's.
    origins = {one.setting: (one.value, one.origin) for one in record.settings}
    assert origins["sampling.iteration_count"] == ("1_500", "you")
    assert origins["windowing.receiver_count"] == ("9", "row")
    why = {one.setting: one.why for one in record.settings}
    assert why["windowing.receiver_count"] == f"Window length: {KEPT_LENGTH}"


def test_the_picks_question_shows_every_window(
    computed: tuple[Path, AssistantSession], tmp_path: Path
) -> None:
    processing_folder, run_folder, session = _copy(computed, tmp_path)

    question = picks_question(session, processing_folder)

    windows = _windows(run_folder)
    assert (question.kind, question.step, question.run) == ("picks", None, f"line/{session.run}")
    assert question.places_m == pytest.approx([xmid_m for xmid_m, _ in windows], abs=MARGIN_M)
    (row,) = question.rows
    assert len(row.pictures) == len(windows)
    for picture, (xmid_m, _) in zip(row.pictures, windows, strict=True):
        assert picture is not None and abs(picture.xmid_m - xmid_m) <= MARGIN_M
        assert (processing_folder / question.session / picture.file).is_file()
    assert (question.step_number, question.step_count) == (5, 5)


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
    assert picks_question(fixed, processing_folder).left_out_m == pytest.approx([typed_m])

    ended = invert(fixed, processing_folder, _all_but(run_folder, picked[:2]), workers=WORKERS)

    assert load_result(run_folder / typed) is not None
    assert load_result(run_folder / inverted) is not None
    assert typed_m not in ended.left_out_m


def test_a_window_left_out_that_the_line_has_not_is_refused(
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


def test_a_fix_saves_the_line_and_is_said(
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

    # The line along the windows, as PAC's picks page shows it, saved again.
    assert load_product(run_folder, PseudoSections) is not None
    cut = [
        xmid_m
        for xmid_m, _ in _windows(run_folder)
        if first_m - MARGIN_M <= xmid_m <= second_m + MARGIN_M
    ]
    said = question_said(picks_question(fixed, processing_folder), fixed.fixes)
    assert f"{len(cut)} picked again below 20 Hz" in said
    assert f"left out: {left_out_m:g} m" in said


def test_an_ended_session_keeps_no_records_of_its_sets(
    computed: tuple[Path, AssistantSession], tmp_path: Path
) -> None:
    # A set's preprocessed records, as the sets keep them while the line is asked (a copy of the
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

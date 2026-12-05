"""The coherence rules for S2 and a line processed the QC way: the band capped by what the
records keep usable, the window length from the ladder of trial windows, the line judged up to
G4 with the rules' changes in the log."""

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import pytest
from sigpipe.algorithms.picking.dispersion.tracking import PickingParameters
from sigpipe.algorithms.presets import make_preset, stage_kwargs
from sigpipe.algorithms.windowing.building import build_windows
from sigpipe.base.acquisition import UNKNOWN_ACQUISITION
from sigpipe.base.dispersion_curve import VelocityType
from sigpipe.base.dispersion_image import DispersionImage
from sigpipe.base.profile import Profile
from sigpipe.base.window import Exclusions, MASWParameters, MASWWindow
from sigpipe.base.workspace import Folders
from sigpipe.dataio.profile import load_profile
from sigpipe.dataio.run import find_run, load_manifest

from paco.qc import QCConfig, coherence, latest, read_attempts, summarize_report
from paco.qc.coherence import (
    COHERENCE_FILE,
    CoherenceRules,
    LengthChoice,
    LengthTrial,
    TrialJudge,
    cap_band,
    choose_length,
    describe_lengths,
    given_length,
    length_hint,
    shot_ranges,
    trial_indices,
)
from paco.qc.g3_curve import CurveThresholds
from paco.qc.line import process_line
from paco.qc.report import QCReport
from paco.qc.segments import SEGMENTS_FILE
from paco.settings import Settings
from paco.workflow.reading import RidgeReading
from paco.workflow.windows import with_shot_range

# Three rungs and three trial windows: the ladder of the test line in a few seconds.
QUICK = QCConfig(coherence=CoherenceRules(lengths=(5, 24, 32), trials=3))


def test_the_band_is_capped_by_the_records_and_nyquist_never_widened() -> None:
    preset = make_preset("active", {"dispersion": {"fmin": 0.0, "fmax": 500.0}})

    # The records' median usable band, not the worst record's.
    overrides, notes = cap_band(preset, [(0.0, 349.5), (0.0, 324.0), None], nyquist=1_000.0)
    assert overrides == {"dispersion": {"fmax": 336.8}}
    assert notes == (
        "dispersion fmax 500 Hz is above the records' median usable band (up to 336.8 Hz): set "
        "to 336.8.",
    )
    # One record usable only from 24 Hz among many from 2: the line is not cut there.
    many = [(2.0, 300.0)] * 8 + [(24.0, 86.0)]
    assert cap_band(preset, many, 1_000.0)[0] == {"dispersion": {"fmin": 2.0, "fmax": 300.0}}
    # PAC's 100 Hz is within: nothing changes, though the records go higher.
    assert cap_band(make_preset("active", None), [(0.0, 324.0)], 1_000.0) == ({}, ())
    # A usable band starting above fmin raises it; Nyquist caps when no record says more.
    overrides, _ = cap_band(preset, [(5.0, 800.0)], nyquist=400.0)
    assert overrides == {"dispersion": {"fmax": 400.0, "fmin": 5.0}}
    # A band wholly below the usable one would be empty: the one case fmax goes up.
    overrides, notes = cap_band(make_preset("active", None), [(122.4, 480.0)], 2_400.0)
    assert overrides == {"dispersion": {"fmin": 122.4, "fmax": 480.0}}
    assert notes[-1] == (
        "dispersion fmax 100 Hz lies below the records' median usable band (122.4-480.0 Hz): set to "
        "480.0."
    )


def test_the_ladder_defaults_to_27_trials_and_four_fifths() -> None:
    # 27 sample windows over the whole line for every trial, the autonomous search's lengths
    # shorter than the line.
    rules = CoherenceRules()
    assert rules.trials == 27
    assert rules.lengths == (5, 7, 9, 11, 13, 15, 17, 21, 25, 33, 41, 47)


def test_the_trial_windows_cover_the_whole_line() -> None:
    # 27 spread evenly, the ends included: their share passing G3 is the line's.
    assert CoherenceRules().trials == 27
    assert trial_indices(92, 9) == [0, 11, 23, 34, 46, 57, 68, 80, 91]
    assert len(trial_indices(92, 27)) == 27
    assert trial_indices(4, 9) == [0, 1, 2, 3]
    assert trial_indices(0, 9) == []


def test_the_users_length_is_read_from_the_overrides() -> None:
    assert given_length({"masw": {"length": 24, "step": 4}}) == 24
    assert given_length({"masw": {"step": 4}}) is None
    assert given_length(None) is None


def _line(
    demo_input_dir: Path, root: Path, overrides: dict[str, object], config: QCConfig
) -> tuple[Path, QCReport]:
    settings = Settings(input_dir=demo_input_dir, output_dir=root / "outputs", workers=2)
    with pytest.MonkeyPatch.context() as patch:
        patch.chdir(root)
        report = process_line("active_test_profile", overrides, settings, config)
    return find_run(report.run_id, settings), report


@pytest.mark.slow
def test_an_active_line_gets_one_length_too(demo_input_dir: Path, tmp_path: Path) -> None:
    # No window length given: one for the whole line, as on a passive line, chosen from every
    # window's image at each length.
    run_folder, report = _line(demo_input_dir, tmp_path, {"masw": {"step": 24}}, QUICK)

    choice = json.loads((run_folder / COHERENCE_FILE).read_text(encoding="utf-8"))
    settings = Settings(input_dir=demo_input_dir, output_dir=run_folder.parents[1])
    manifest = load_manifest(report.run_id, settings)
    assert manifest.preset.masw.length == choice["length"]
    assert [trial["length"] for trial in choice["trials"]] == [5, 24, 32]
    line = latest(read_attempts(run_folder), "line", "phase_shift")
    assert line is not None
    assert any(
        note.startswith(f"masw length {choice['length']} for the whole line, the images read clean")
        for note in line.notes
    )
    assert set(report.counts) == {"G1", "G2"}


@pytest.mark.slow
def test_each_window_keeps_its_own_shot_range(demo_input_dir: Path, tmp_path: Path) -> None:
    run_folder, report = _line(demo_input_dir, tmp_path, {"masw": {"step": 24}}, QUICK)

    settings = Settings(input_dir=demo_input_dir, output_dir=run_folder.parents[1])
    outcomes = load_manifest(report.run_id, settings).windows
    assert outcomes
    # Windows have their own range (a window whose range would leave it no shot keeps its own).
    assert any(o.distance_min is not None or o.distance_max is not None for o in outcomes)
    for outcome in outcomes:
        # run.json keeps each window's range, its window.json the shots it took.
        saved = (run_folder / outcome.folder / "window.json").read_text(encoding="utf-8")
        window = MASWWindow.model_validate_json(saved)
        assert (window.distance_min, window.distance_max) == (
            outcome.distance_min,
            outcome.distance_max,
        )
        for acquisition in window.acquisitions:
            distance = abs(acquisition.source.x - window.xmid)
            assert window.distance_min is None or distance > window.distance_min
            assert window.distance_max is None or distance < window.distance_max


@pytest.mark.slow
def test_a_passive_active_window_keeps_its_own_shot_range_too(
    demo_input_dir: Path, tmp_path: Path
) -> None:
    # The shots correlated as PAC correlates them, each window from those in its own range.
    run_folder, report = _line(
        demo_input_dir, tmp_path, {"mode": "passive-active", "masw": {"step": 24}}, QUICK
    )

    settings = Settings(input_dir=demo_input_dir, output_dir=run_folder.parents[1])
    outcomes = load_manifest(report.run_id, settings).windows
    assert any(o.distance_min is not None or o.distance_max is not None for o in outcomes)
    # A window the signal checks leave no record (the shared geometry) fails, with no window.json.
    for outcome in (o for o in outcomes if o.status == "succeeded"):
        saved = (run_folder / outcome.folder / "window.json").read_text(encoding="utf-8")
        window = MASWWindow.model_validate_json(saved)
        for acquisition in window.acquisitions:
            distance = abs(acquisition.source.x - window.xmid)
            assert window.distance_min is None or distance > window.distance_min
            assert window.distance_max is None or distance < window.distance_max


@pytest.mark.slow
def test_a_given_length_is_kept_as_it_is(demo_input_dir: Path, tmp_path: Path) -> None:
    # Given, the length stays whatever its images read (the ladder proposes, a length given
    # decides), with nothing to compare: 32 receivers, a length the ladder never tries.
    strict = QCConfig(coherence=CoherenceRules(lengths=(5, 24), trials=3))
    run_folder, report = _line(
        demo_input_dir, tmp_path, {"masw": {"length": 32, "step": 24}}, strict
    )

    choice = json.loads((run_folder / COHERENCE_FILE).read_text(encoding="utf-8"))
    assert [trial["length"] for trial in choice["trials"]] == [32]
    assert choice["length"] == 32
    settings = Settings(input_dir=demo_input_dir, output_dir=run_folder.parents[1])
    assert load_manifest(report.run_id, settings).preset.masw.length == 32
    line = latest(read_attempts(run_folder), "line", "phase_shift")
    assert line is not None
    assert line.notes[1].startswith(
        "masw length 32 for the whole line, as given: its images read clean at "
    )
    # At 32 receivers, the mute trial keeps a mute, the shots' trigger before it, after the
    # windows' notes (the length, each window's shot range) in the order of PAC's page; the line
    # loop's tries after them.
    assert line.notes[2].startswith("masw distance_min and distance_max window by window")
    assert line.notes[3].startswith("trigger t0 ")
    assert line.notes[4].startswith("muting mute ")


@pytest.mark.slow
def test_a_record_g1_rejects_goes_into_no_window(demo_input_dir: Path, tmp_path: Path) -> None:
    # 101.dat's median SNR is 4.6 dB, under G1's 6 dB; the traces of 117.dat, and of 133.dat and
    # 165.dat once muted by the tight cone the mute trial keeps, correlate under its 0.5: a
    # filter or a mute would measure the same, so each record is rejected at once and left out
    # of every window.
    run_folder, report = _line(
        demo_input_dir, tmp_path, {"masw": {"length": 24, "step": 24}}, QUICK
    )

    # The records' verdicts: the line's own G1 result (its receivers) is not one of them.
    assert report.counts["G1"] == {"pass": 3, "reject": 4}
    settings = Settings(input_dir=demo_input_dir, output_dir=run_folder.parents[1])
    assert load_manifest(report.run_id, settings).exclusions.records == (
        "101.dat",
        "117.dat",
        "133.dat",
        "165.dat",
    )
    assert (
        "Changes at preprocessing, 101.dat, 117.dat, 133.dat, 165.dat: left out of every window\n"
    ) in summarize_report(report)


@pytest.mark.slow
def test_an_active_profile_is_processed_passive_active(
    demo_input_dir: Path, tmp_path: Path
) -> None:
    # PAC's third mode: interferometry on the shots, chosen with "mode". G1 judges the records
    # as shots (their trigger corrected in this mode too), and each window images the stack of
    # its shots' correlations.
    run_folder, report = _line(
        demo_input_dir,
        tmp_path,
        {"mode": "passive-active", "masw": {"length": 24, "step": 24}},
        QUICK,
    )

    # The records judged as in active mode (test_a_record_g1_rejects_goes_into_no_window), under
    # the wider cone this mode's mute trial keeps: 4 kept; 101.dat, 117.dat and 133.dat left out.
    assert report.counts["G1"] == {"pass": 4, "reject": 3}
    settings = Settings(input_dir=demo_input_dir, output_dir=run_folder.parents[1])
    manifest = load_manifest(report.run_id, settings)
    assert manifest.preset.mode == "passive-active"
    assert [window.status for window in manifest.windows] == ["succeeded"] * 4
    for window in manifest.windows:
        folder = run_folder / window.folder
        assert (folder / "Stream_0000.hdf5").exists()  # the stacked correlation gather
        assert (folder / "DispersionImage_0000.hdf5").exists()


RIDGE_FS = np.linspace(5.0, 50.0, 10)


def _readings(clean: int, count: int = 3, wander: int | None = None) -> tuple[RidgeReading, ...]:
    """`count` readings, the first `clean` of them clean, on one ridge; the one at `wander` 30 %
    faster (its ridges then change from one position to the next)."""
    return tuple(
        RidgeReading(
            RIDGE_FS, (1.3 if i == wander else 1.0) * (200.0 + 1_000.0 / RIDGE_FS), 1.0, 0, True,
            i < clean,
        )
        for i in range(count)
    )  # fmt: skip


def test_the_length_is_the_one_clean_at_most_xmids(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clean = {5: 1, 7: 3, 9: 3, 16: 3, 48: 1}
    wander = {7: 1}

    def tried(*args: Any) -> LengthTrial:  # noqa: ANN401
        length = cast(int, args[6])
        readings = _readings(clean[length], wander=wander.get(length))
        return LengthTrial(
            length=length,
            xmids=(1.0, 2.0, 3.0),
            verdicts=tuple("clean" if r.clean else "unclean" for r in readings),
            passed=clean[length],
            readings=readings,
        )

    monkeypatch.setattr(coherence, "_try_length", tried)
    line = cast(
        Profile, SimpleNamespace(receivers=[SimpleNamespace(x=0.25 * k) for k in range(96)])
    )
    judge = TrialJudge(
        CoherenceRules(lengths=(5, 7, 9, 16, 48), trials=3), CurveThresholds(), PickingParameters()
    )

    def choose() -> tuple[int, list[int]]:
        choice = choose_length(line, make_preset("active", None), (), tmp_path, judge, 1)
        return choice.length, [trial.length for trial in choice.trials]

    # Every length tried; 7, 9 and 16 read clean at 3 of 3, 7's ridges change from one position
    # to the next: 9, the shorter of the two consistent ones.
    assert choose() == (9, [5, 7, 9, 16, 48])
    # 48 clean at 3 too, as consistent: still the shorter.
    clean[48] = 3
    assert choose() == (9, [5, 7, 9, 16, 48])
    # 9 and 16 wander too: 48.
    wander.update({9: 1, 16: 1})
    assert choose() == (48, [5, 7, 9, 16, 48])


def test_no_pick_is_made_to_choose_a_length(
    demo_input_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Every window of each length imaged and read: neither the picking nor G3 runs.
    vs = np.linspace(100.0, 800.0, 141)
    ridge = 200.0 + 1_000.0 / RIDGE_FS
    values = np.maximum(0.05, 0.97 * np.exp(-(((vs[None, :] - ridge[:, None]) / 15.0) ** 2)))
    image = DispersionImage(
        fv_map=values, fs=RIDGE_FS, vs=vs, type=VelocityType.PHASE, acquisition=UNKNOWN_ACQUISITION
    )
    imaged: dict[int, int] = {}

    def processed(preset: Any, windows: list[Any], *_args: Any, **_kwargs: Any) -> list[Any]:  # noqa: ANN401
        imaged[preset.masw.length] = len(windows)
        return [SimpleNamespace(status="succeeded", folder=f"w{k}") for k in range(len(windows))]

    def picked(*_args: Any) -> None:  # noqa: ANN401
        raise AssertionError("a curve was picked to choose the length")

    def fixed(*args: Any) -> Any:  # noqa: ANN401
        return args[3]  # the outcomes, as they are

    def loaded(_folder: Path) -> DispersionImage:
        return image

    monkeypatch.setattr(coherence, "process_windows", processed)
    monkeypatch.setattr(coherence, "_fix_grids", fixed)
    monkeypatch.setattr(coherence, "load_image", loaded)
    monkeypatch.setattr(coherence, "trial_pick", picked)
    profile = load_profile(
        "active_test_profile",
        Folders(input_dir=demo_input_dir, output_dir=tmp_path / "outputs", workers=1),
    )
    judge = TrialJudge(CoherenceRules(lengths=(5, 24, 32)), CurveThresholds(), PickingParameters())

    choice = choose_length(profile, make_preset("active", None), (), tmp_path, judge, 1)

    # Every window, at the run's step: as many as the line holds at each length.
    assert {t.length: len(t.xmids) for t in choice.trials} == imaged
    # The same image at every length, read as each window resolves it (receivers 1.5 m apart):
    # 5 receivers span 6 m, the ridge's top frequencies alone, 24 and 32 all but its 5 Hz. Each
    # image reads clean on its own; beside the longer ones, the 5's do not: 24, the shorter.
    assert all(t.passed == len(t.xmids) for t in choice.trials)
    assert choice.length == 24
    compared = len(choice.trials[-1].xmids)
    assert f"0/{compared} at 5, {compared}/{compared} at 24" in choice.notes[0]


def test_a_range_that_would_leave_no_shot_keeps_the_windows_shots(demo_input_dir: Path) -> None:
    # Ridges as long as 2 km: a nearest shot of 1 km, past every shot of the test line.
    profile = load_profile(
        "active_test_profile", Folders(input_dir=demo_input_dir, output_dir=demo_input_dir)
    )
    windows = build_windows(profile, MASWParameters(length=11, step=24))
    far = RidgeReading(RIDGE_FS, 2_000.0 * RIDGE_FS / RIDGE_FS.min(), 1.0, 0, False, False)
    trial = LengthTrial(
        length=11, xmids=tuple(w.xmid for w in windows), verdicts=(), passed=0,
        readings=tuple(far for _ in windows),
    )  # fmt: skip
    choice = LengthChoice(length=11, trials=(trial,), notes=())

    ranged = shot_ranges(windows, profile, choice, {}, 10.0, None)

    assert [w.selected_files for w in ranged] == [w.selected_files for w in windows]
    assert all(w.selected_files for w in ranged)


def test_a_range_whose_shots_the_checks_exclude_keeps_the_windows_shots(
    demo_input_dir: Path,
) -> None:
    # A nearest shot of 30 m (the longest wavelength read, 60 m), and every record past it left
    # out by the signal checks: the range would leave the window nothing to image.
    profile = load_profile(
        "active_test_profile", Folders(input_dir=demo_input_dir, output_dir=demo_input_dir)
    )
    windows = build_windows(profile, MASWParameters(length=11, step=24))
    reading = RidgeReading(np.array([5.0, 10.0]), np.array([300.0, 250.0]), 1.0, 0, True, True)
    trial = LengthTrial(
        length=11, xmids=tuple(w.xmid for w in windows), verdicts=(), passed=0,
        readings=tuple(reading for _ in windows),
    )  # fmt: skip
    choice = LengthChoice(length=11, trials=(trial,), notes=())
    window = windows[1]
    far_ones = with_shot_range(window, profile, 30.0, None).selected_files
    assert far_ones and len(far_ones) < len(window.selected_files)
    excluded = Exclusions(records=tuple(path.name for path in far_ones))

    ranged = shot_ranges(
        windows, profile, choice, {}, 10.0, None, exclusions=excluded, geometry="per_record"
    )

    assert ranged[1].selected_files == window.selected_files


def test_the_hint_keeps_the_ladders_length_whatever_the_request() -> None:
    # The test line's ladder with no settings: 11 receivers chosen among 5 to 16. The best curves
    # first: a request for depth or lateral detail keeps it.
    def trial(length: int, passed: int, longest: float | None = None) -> LengthTrial:
        return LengthTrial(
            length=length,
            xmids=tuple(float(x) for x in range(27)),
            verdicts=("pass",) * passed + ("reject",) * (27 - passed),
            passed=passed,
            wavelengths_m=(5.0, longest) if longest is not None else None,
        )

    choice = LengthChoice(
        length=11,
        trials=tuple(trial(n, k, w) for n, k, w in ((5, 17, 9.0), (11, 23, 16.4), (16, 25, 22.0))),
        notes=(),
    )
    then = "pick comes next for run_id 20260926-050000-abcd."

    assert length_hint(choice, then) == (
        "The window length is the ladder's (11 receivers), the clearest images of the lengths "
        "tried, its images' ridges reaching about 8.2 m deep: kept, whatever depth or detail the "
        "request asks. pick comes next for run_id 20260926-050000-abcd."
    )
    # No wavelength known: the depth left out.
    alone = choice.model_copy(update={"length": 5, "trials": (trial(5, 27),)})
    assert length_hint(alone, then).startswith(
        "The window length is the ladder's (5 receivers), the clearest images of the lengths "
        "tried: kept"
    )


def test_the_lengths_tried_are_said_for_the_agent_to_choose() -> None:
    def trial(length: int, passed: int, wavelengths: tuple[float, float] | None) -> LengthTrial:
        return LengthTrial(
            length=length,
            xmids=(1.0, 2.0, 3.0),
            verdicts=("pass",) * passed + ("retry",) * (3 - passed),
            passed=passed,
            metres=(length - 1) * 0.25,
            windows=97 - length,
            wavelengths_m=wavelengths,
        )

    choice = LengthChoice(
        length=16,
        trials=(trial(5, 0, None), trial(16, 3, (5.0, 22.0)), trial(24, 3, (5.0, 26.0))),
        notes=(),
        receivers=96,
        spacing_m=0.25,
        longest=48,
    )

    assert describe_lengths(choice) == (
        "line: 96 receivers 0.25 m apart (23.75 m); windows of up to 48 receivers",
        "5 receivers (1.00 m): 0/3 images read clean, 92 windows on the line",
        "16 receivers (3.75 m): 3/3 images read clean, wavelengths 5.0-22.0 m (models down to about 11.0 m), 81 windows "
        "on the line (proposed)",
        "24 receivers (5.75 m): 3/3 images read clean, wavelengths 5.0-26.0 m (models down to about 13.0 m), 73 windows "
        "on the line",
    )


def test_the_ladder_keeps_the_most_passing_and_keeps_what_is_given(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    passes = {5: 1, 7: 1, 9: 3, 11: 3, 16: 3, 24: 2}

    def tried(*args: Any) -> LengthTrial:  # noqa: ANN401
        length = cast(int, args[6])
        passed = passes[length]
        verdicts = ("clean",) * passed + ("unclean",) * (3 - passed)
        return LengthTrial(
            length=length, xmids=(1.0, 2.0, 3.0), verdicts=verdicts, passed=passed,
            readings=_readings(passed),
        )  # fmt: skip

    monkeypatch.setattr(coherence, "_try_length", tried)
    line = cast(
        Profile, SimpleNamespace(receivers=[SimpleNamespace(x=0.25 * k) for k in range(96)])
    )

    def choose(lengths: tuple[int, ...], first: int | None = None) -> LengthChoice:
        judge = TrialJudge(
            CoherenceRules(lengths=lengths, trials=3), CurveThresholds(), PickingParameters()
        )
        return choose_length(line, make_preset("active", None), (), tmp_path, judge, 1, first)

    # The one read clean at the most positions, every length tried; as consistent, the shortest
    # on a tie.
    assert [trial.length for trial in choose((5, 7, 24)).trials] == [5, 7, 24]
    assert choose((5, 7, 24)).length == 24
    assert choose((5, 7)).length == 5
    assert choose((5, 7, 9, 11, 16, 24)).length == 9
    assert [trial.length for trial in choose((5, 7, 9, 11, 24)).trials] == [5, 7, 9, 11, 24]
    # A length given is kept, alone, whatever it gives.
    assert [trial.length for trial in choose((5, 7, 9), first=7).trials] == [7]
    assert choose((5, 7, 9), first=7).length == 7


def test_a_passive_ladder_slices_each_length_as_asked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sliced: dict[int, object] = {}

    def tried(*args: Any) -> LengthTrial:  # noqa: ANN401
        length = cast(int, args[6])
        sliced[length] = args[8]
        return LengthTrial(length=length, xmids=(1.0,), verdicts=("retry",), passed=0)

    monkeypatch.setattr(coherence, "_try_length", tried)
    line = cast(
        Profile, SimpleNamespace(receivers=[SimpleNamespace(x=0.25 * k) for k in range(96)])
    )
    judge = TrialJudge(
        CoherenceRules(lengths=(5, 9), trials=1), CurveThresholds(), PickingParameters()
    )

    choose_length(
        line, make_preset("passive", None), (), tmp_path, judge, 1, None, None,
        lambda length: {"slicing": {"segment_duration": length / 10}},
    )  # fmt: skip

    # Each length its own segments, as the window asks.
    assert sliced == {
        5: {"slicing": {"segment_duration": 0.5}},
        9: {"slicing": {"segment_duration": 0.9}},
    }


def test_a_line_tries_the_lengths_up_to_half_its_receivers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 16 receivers: the ladder's lengths up to 8, both passing, no curves to compare: the
    # shorter kept. 8 receivers, too short for any: the shortest that fits it.
    tried: list[int] = []

    def attempt(*args: Any) -> LengthTrial:  # noqa: ANN401
        length = cast(int, args[6])
        tried.append(length)
        return LengthTrial(length=length, xmids=(1.0,), verdicts=("pass",), passed=1)

    monkeypatch.setattr(coherence, "_try_length", attempt)
    judge = TrialJudge(
        CoherenceRules(lengths=(5, 7, 9), trials=1), CurveThresholds(), PickingParameters()
    )

    def chosen(receivers: int) -> tuple[list[int], int, int]:
        tried.clear()
        line = cast(
            Profile,
            SimpleNamespace(receivers=[SimpleNamespace(x=1.0 * k) for k in range(receivers)]),
        )
        choice = choose_length(line, make_preset("active", None), (), tmp_path, judge, 1)
        return list(tried), choice.length, choice.longest

    assert chosen(16) == ([5, 7], 5, 7)
    assert chosen(8) == ([5], 5, 5)


@pytest.mark.slow
def test_a_passive_line_keeps_the_segments_its_length_was_tried_with(
    demo_input_dir: Path, tmp_path: Path
) -> None:
    # One rung, 24 receivers 1.5 m apart (34.5 m): ten crossings at 80 m/s make 4.31 s segments.
    config = QCConfig(coherence=CoherenceRules(lengths=(24,), trials=3))
    settings = Settings(input_dir=demo_input_dir, output_dir=tmp_path / "outputs", workers=2)
    with pytest.MonkeyPatch.context() as patch:
        patch.chdir(tmp_path)
        report = process_line("passive_test_profile", {"masw": {"step": 24}}, settings, config)

    run_folder = find_run(report.run_id, settings)
    sliced = stage_kwargs(load_manifest(report.run_id, settings).preset, "slicing")
    assert (sliced["segment_duration"], sliced["segment_step"]) == (4.31, 4.31)
    line = latest(read_attempts(run_folder), "line", "phase_shift")
    assert line is not None
    assert line.parameters["slicing"] == {"segment_duration": 4.31, "segment_step": 4.31}
    assert (
        "slicing segment_duration 4.31 s: the segments the window length was chosen with, 10 "
        "crossings of the window by the slowest wave (80 m/s)"
    ) in line.notes
    # No segments trial: the length's own segments are the line's.
    assert not (run_folder / SEGMENTS_FILE).exists()

"""A line's run end to end, in the original workflow's order: its records judged by G1, one window
length for the whole line from trial windows, the mute trial, the images judged by G2, the line
loop, each window picked once by the tracker and judged by G3, the curves by G4; in a run folder
PAC's pages open, the workflow's choices and the gates' verdicts in workflow.json; the settings
the user gave kept for the whole line."""

import math
import shutil
import threading
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

import pytest
from obspy import read
from sigpipe.algorithms.dispersion.sections import pseudo_section
from sigpipe.algorithms.inversion.dispersion.seismic.free_layers import resolve_free_layers
from sigpipe.applications.line.folder import (
    ERROR_LOG_FILE,
    IMAGE_FILE,
    being_computed,
    window_folders,
    xmid_of,
)
from sigpipe.applications.line.inversion import RESULT_FILE, load_result
from sigpipe.applications.line.manifest import RecordOutcome, RunManifest, WindowOutcome
from sigpipe.applications.line.picking import PseudoSections, load_curves
from sigpipe.applications.line.processing import LineProcessing, ProcessingMode
from sigpipe.applications.line.products import load_product
from sigpipe.applications.line.runner import RunFailed, process_windows
from sigpipe.io.profile_folder import read_profile
from sigpipe.objects.acquisition.profile import Profile
from sigpipe.objects.acquisition.window import Exclusions, Window
from sigpipe.objects.inversion.inversion import FreeLayers
from sigpipe.pipelines.steps.dispersion import DispersionPhaseShift
from sigpipe.pipelines.steps.files import Save
from sigpipe.pipelines.steps.records import Mute, Shift, SliceSegments
from sigpipe.running.tasks import Stopped
from stored_lines import short_line
from workflow_lines import RECEIVER_COUNT, SHORT_SAMPLING, WORKERS, Lines

from paco.presets import preset
from paco.workflow import run as running
from paco.workflow.gates import LINE, GateResult
from paco.workflow.inversion import PRIOR
from paco.workflow.muting import MUTE_TRIALS_FOLDER
from paco.workflow.record import TRIALS_FOLDER, TriedLength, read_workflow_record
from paco.workflow.run import run_line
from paco.workflow.settings import applied
from paco.workflow.trials import ladder

# The choices of a window inverted: its bounds from its curve and its sampling.
INVERSION_SETTINGS = (
    "prior.min_shear_velocity_m_per_s",
    "prior.max_shear_velocity_m_per_s",
    "prior.min_depth_m",
    "prior.max_depth_m",
    "sampling.iteration_count",
)
# A run test of another setting gives the window length too: the ladder tries it alone.
GIVEN_LENGTH = {"windowing.receiver_count": "9"}


def resolved_prior(window: Path, prior: FreeLayers = PRIOR) -> FreeLayers:
    """`prior` (the workflow's, or the user's) with each bound it leaves out found from the
    window's mode 0 (sigpipe's resolve_free_layers)."""
    (curve,) = (one for one in load_curves(window) if one.mode == 0)
    return resolve_free_layers(prior, curve.frequencies_hz, curve.velocities_m_per_s)


def _runs_folder(tmp_path: Path) -> Path:
    """Where the line's runs are made in `tmp_path`: a processing folder's, the profile's."""
    return tmp_path / "processing" / "line"


def _manifest(folder: Path) -> RunManifest:
    return RunManifest.model_validate_json((folder / "run.json").read_text(encoding="utf-8"))


def _records_with(processing: LineProcessing, *steps: Shift | Mute) -> LineProcessing:
    """`processing` with the user's `steps` in its records' steps, as PAC's pages add them: a Shift
    first, a Mute before their first Save."""
    records = processing.records.steps
    at = next(index for index, step in enumerate(records) if isinstance(step, Save))
    shifts = tuple(step for step in steps if isinstance(step, Shift))
    mutes = tuple(step for step in steps if isinstance(step, Mute))
    return processing.replace(
        records=processing.records.replace(steps=(*shifts, *records[:at], *mutes, *records[at:]))
    )


def _given_length(processing: LineProcessing) -> LineProcessing:
    """`processing` with GIVEN_LENGTH's window length."""
    (count,) = GIVEN_LENGTH.values()
    return applied(processing, {"windowing.receiver_count": int(count)})


def _gates(judged: Mapping[str, tuple[GateResult, ...]], unit: str) -> dict[str, GateResult]:
    """The gates' results on `unit`, by gate."""
    return {result.gate: result for result in judged.get(unit, ())}


def _share(tried: TriedLength) -> float:
    """The share of a length's trial windows G3 passed."""
    return sum(tried.passed) / len(tried.passed)


def test_a_line_runs_end_to_end_to_mode_0(lines: Lines, tmp_path: Path) -> None:
    runs_folder = _runs_folder(tmp_path)
    run = run_line(
        preset(ProcessingMode.ACTIVE),
        read_profile(lines["active"][2]),
        lines["active"][2],
        runs_folder,
        workers=WORKERS,
        invert=False,
    )
    folder = runs_folder / run.run_id
    assert read_workflow_record(folder) == run and run.given == {}
    manifest = _manifest(folder)
    assert manifest.ended == "completed"
    choices = {choice.setting: choice for choice in run.line}
    # One length for the whole line: every length of the ladder tried on trial windows spread
    # along it, the one whose trial windows G3 passes in the largest share kept, as it says.
    chosen = choices["windowing.receiver_count"]
    assert manifest.processing.windowing.receiver_count == int(chosen.value)
    tried = run.tried_lengths
    assert [one.window_receiver_count for one in tried] == list(ladder(RECEIVER_COUNT))
    for one in tried:
        assert len(one.windows) == len(one.passed) > 0
        trial = folder / TRIALS_FOLDER / f"{one.window_receiver_count}"
        assert all((trial / window / IMAGE_FILE).exists() for window in one.windows)
    (kept,) = (one for one in tried if one.window_receiver_count == int(chosen.value))
    assert _share(kept) == max(_share(one) for one in tried)
    assert chosen.why.startswith("for the whole line, the most trial windows G3 passed")
    # The mute trial at that length, each candidate in its folder; the one kept, the line's.
    mute = choices["Mute"]
    assert mute.why.startswith("the mute trial (the gathers' surface waves")
    trials = folder / TRIALS_FOLDER / MUTE_TRIALS_FOLDER
    assert sorted(path.name for path in trials.iterdir()) == [
        "cone",
        "none",
        "standard",
        "tight",
        "wider",
    ]
    assert (manifest.processing.records.first(Mute) is None) == (mute.value == "none")
    # Every record and window on the line's settings, none its own.
    assert manifest.processing.record_steps == {} and manifest.processing.window_steps == {}
    # G1 on every record and on the line's receivers; G2 on every image, G3 on its one pick,
    # whose curve is saved unless G3 rejects it, and G4 on the curves saved; their measures in
    # sigpipe's reports, not the record.
    assert all(list(_gates(run.judged, record.name)) == ["G1"] for record in manifest.records)
    imaged = [window for window in manifest.windows if window.status == "succeeded"]
    assert imaged
    for window in imaged:
        gates = _gates(run.judged, window.folder)
        has_mode_0 = any(curve.mode == 0 for curve in load_curves(folder / window.folder))
        assert "G2" in gates and has_mode_0 == ("G3" in gates and gates["G3"].verdict != "reject")
        assert ("G4" in gates) == has_mode_0
    assert list(_gates(run.judged, LINE)) == ["G1", "G4"]
    assert all(not result.measures for results in run.judged.values() for result in results)
    # The line loop's changes tried, each kept one among the line's choices.
    for change in run.line_trials:
        assert change.why and (not change.kept or set(change.settings) <= set(choices))
    # The line saved as the run left it: mode 0's pseudo-section over the windows' picks; nothing
    # inverted.
    units = window_folders(folder)
    mode_0 = [
        next((one for one in load_curves(folder / unit) if one.mode == 0), None) for unit in units
    ]
    sections = load_product(folder, PseudoSections)
    assert sections is not None and sum(one is not None for one in mode_0) >= 2
    expected = pseudo_section([xmid_of(unit) for unit in units], mode_0)
    assert sections.sections["rayleigh_0"].model_dump_json() == expected.model_dump_json()
    assert not any((folder / unit / RESULT_FILE).exists() for unit in units)
    failed = {window.folder for window in manifest.windows if window.status == "failed"}
    assert {failure.where for failure in run.failures} == failed


def test_a_runs_manifest_grows_as_its_windows_finish_ended_none_until_it_ends(
    lines: Lines, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runs_folder = _runs_folder(tmp_path)
    seen: list[tuple[RunManifest, bool]] = []  # its manifest as read, whether being computed

    def read_in(run_folder: Path) -> None:
        seen.append((_manifest(run_folder), being_computed(run_folder)))

    def read_as_they_finish(
        processing: LineProcessing,
        profile: Profile,
        windows: list[Window],
        records: tuple[RecordOutcome, ...],
        run_folder: Path,
        workers: int,
        *,
        on_window_finished: Callable[[WindowOutcome], None] | None = None,
        exclusions: Exclusions | None = None,
        stop: threading.Event | None = None,
        **_: object,  # its progress, run_line's to tell
    ) -> tuple[WindowOutcome, ...]:
        # The line's windows, its manifest read as they start, then as each finishes (the next
        # one running).
        return process_windows(
            processing,
            profile,
            windows,
            records,
            run_folder,
            workers,
            on_progress=lambda _done, _total: read_in(run_folder),
            on_window_finished=on_window_finished,
            exclusions=exclusions,
            stop=stop,
        )

    picking = running.pick_line

    def read_as_picked(
        run_folder: Path,
        outcomes: Sequence[WindowOutcome],
        images: Mapping[str, GateResult],
        workers: int,
        *,
        passive: bool,
        stop: threading.Event | None = None,
    ) -> dict[str, tuple[GateResult, ...]]:
        read_in(run_folder)  # its windows done, its picks and line not yet
        return picking(run_folder, outcomes, images, workers, passive=passive, stop=stop)

    monkeypatch.setattr(running, "process_windows", read_as_they_finish)
    monkeypatch.setattr(running, "pick_line", read_as_picked)
    run = run_line(
        _given_length(preset(ProcessingMode.ACTIVE)),
        read_profile(lines["active"][2]),
        lines["active"][2],
        runs_folder,
        workers=WORKERS,
        given=GIVEN_LENGTH,
        invert=False,
    )
    manifest = _manifest(runs_folder / run.run_id)
    window_count = len(manifest.windows)
    counts = [len(one.windows) for one, _ in seen]
    assert counts[: window_count + 1] == list(range(window_count + 1))
    assert counts[-1] == window_count
    names = [record.name for record in manifest.records]
    assert all([record.name for record in one.records] == names for one, _ in seen)
    assert all(one.ended is None and one.finished_at is None and computed for one, computed in seen)
    assert manifest.ended == "completed" and manifest.finished_at is not None


def test_a_failing_record_is_recorded_and_left_out(lines: Lines, tmp_path: Path) -> None:
    profile_folder = tmp_path / "records" / "line"
    shutil.copytree(lines["active"][2], profile_folder)
    runs_folder = _runs_folder(tmp_path)
    path = profile_folder / "3.mseed"
    stream = read(path)
    stream[5].data = stream[5].data[:10]  # one trace cut short: the record is not read whole
    stream.write(path, format="MSEED")
    run = run_line(
        _given_length(preset(ProcessingMode.ACTIVE)),
        read_profile(profile_folder),
        profile_folder,
        runs_folder,
        workers=2,
        given=GIVEN_LENGTH,
        invert=False,
    )
    (failure,) = [failure for failure in run.failures if failure.where == "3.mseed"]
    assert failure.error.startswith("ValueError")
    manifest = _manifest(runs_folder / run.run_id)
    assert "3.mseed" in manifest.exclusions.records and "3.mseed" not in run.judged
    assert any(window.status == "succeeded" for window in manifest.windows)


def test_a_run_failing_after_its_first_window_keeps_it_and_says_it_failed(
    lines: Lines, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runs_folder = _runs_folder(tmp_path)
    computed: list[bool] = []

    def first_then_fail(
        processing: LineProcessing,
        profile: Profile,
        windows: list[Window],
        records: tuple[RecordOutcome, ...],
        run_folder: Path,
        workers: int,
        *,
        on_window_finished: Callable[[WindowOutcome], None] | None = None,
        exclusions: Exclusions | None = None,
        stop: threading.Event | None = None,
        **_: object,  # its progress, run_line's to tell
    ) -> tuple[WindowOutcome, ...]:
        # The line's windows' loop failing itself once its first window finished, as sigpipe's
        # says.
        computed.append(being_computed(run_folder))
        kept = process_windows(
            processing,
            profile,
            windows[:1],
            records,
            run_folder,
            workers,
            on_window_finished=on_window_finished,
            exclusions=exclusions,
            stop=stop,
        )
        raise RunFailed(RuntimeError("the loop broke"), kept)

    monkeypatch.setattr(running, "process_windows", first_then_fail)
    with pytest.raises(RuntimeError, match="the loop broke"):
        run_line(
            _given_length(preset(ProcessingMode.ACTIVE)),
            read_profile(lines["active"][2]),
            lines["active"][2],
            runs_folder,
            workers=WORKERS,
            given=GIVEN_LENGTH,
        )
    (folder,) = runs_folder.iterdir()
    manifest = _manifest(folder)
    assert (manifest.ended, manifest.error) == ("failed", "RuntimeError: the loop broke")
    (window,) = manifest.windows
    assert window.status == "succeeded" and (folder / window.folder / IMAGE_FILE).exists()
    assert "the loop broke" in (folder / ERROR_LOG_FILE).read_text(encoding="utf-8")
    # Being computed (its lock held: read-only to PAC's pages) while it ran, no longer once failed.
    assert computed == [True] and not being_computed(folder)


def test_a_run_stopped_after_its_windows_keeps_them_and_says_so(
    lines: Lines, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runs_folder = _runs_folder(tmp_path)
    stages: list[str] = []

    def stopped(*_: object, **__: object) -> None:
        raise Stopped()

    monkeypatch.setattr(running, "pick_line", stopped)
    given = {**GIVEN_LENGTH, "prior.max_depth_m": "30"}
    with pytest.raises(Stopped) as raised:
        run_line(
            _given_length(preset(ProcessingMode.ACTIVE)),
            read_profile(lines["active"][2]),
            lines["active"][2],
            runs_folder,
            workers=WORKERS,
            given=given,
            prior=FreeLayers(max_depth_m=30.0),
            on_progress=stages.append,
        )
    (folder,) = runs_folder.iterdir()
    manifest = _manifest(folder)
    assert manifest.ended == "stopped" and manifest.error is None
    assert isinstance(raised.value.kept, RunManifest) and raised.value.kept.run_id == folder.name
    assert any(window.status == "succeeded" for window in manifest.windows)
    # Its record says the settings given, written as it started; no choice: it did not end.
    record = read_workflow_record(folder)
    assert record is not None and record.given == given
    assert (record.line, record.tried_lengths, record.judged) == ((), (), {})
    # Each stage told as it started, a stage's units as each finished, up to its stop.
    told = list(dict.fromkeys(stage.partition(":")[0] for stage in stages))
    assert told[:3] == ["preprocessing the records", "trying window lengths", "trying mutes"]
    assert "making the dispersion images" in told
    assert told[-1] == "auto-picking mode 0 on every window"


def test_a_run_stopped_before_its_windows_leaves_nothing(
    lines: Lines, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Stopped in its trials, as sigpipe's runner stops (a trial window finished, not the run's):
    # no window of the run succeeded, nothing to keep.
    runs_folder = _runs_folder(tmp_path)

    def stopped(*_: object, **__: object) -> None:
        raise Stopped((WindowOutcome(xmid_m=4.0, folder="xmid_4.00", status="succeeded"),))

    monkeypatch.setattr(running, "choose_length", stopped)
    with pytest.raises(Stopped):
        run_line(
            preset(ProcessingMode.ACTIVE),
            read_profile(lines["active"][2]),
            lines["active"][2],
            runs_folder,
            workers=WORKERS,
        )
    assert list(runs_folder.iterdir()) == []


@pytest.mark.parametrize("which", ["record", "window"])
def test_a_processing_giving_a_record_or_a_window_its_own_steps_is_refused(
    which: str, lines: Lines, tmp_path: Path
) -> None:
    # The line's settings are every record's and every window's, whatever the user gave.
    runs_folder = _runs_folder(tmp_path)
    processing = _records_with(preset(ProcessingMode.ACTIVE), Shift(trigger_time_s=0.002))
    own = (
        processing.replace(record_steps={"1.mseed": processing.records})
        if which == "record"
        else processing.replace(window_steps={"xmid_10.00": processing.windows})
    )
    with pytest.raises(ValueError, match=rf"Each {which}'s own steps \({which}_steps\)"):
        run_line(
            own,
            read_profile(lines["active"][2]),
            lines["active"][2],
            runs_folder,
            workers=WORKERS,
            given={"Shift.trigger_time_s": "0.002"},
        )
    assert not runs_folder.exists()


@pytest.mark.parametrize("step", [Shift(trigger_time_s=0.002), Mute(max_velocity_m_per_s=1_500.0)])
def test_a_records_trigger_or_mute_not_given_is_refused(
    step: Shift | Mute, lines: Lines, tmp_path: Path
) -> None:
    # In the records' steps, none of its settings given: the line's, the workflow's choice.
    runs_folder = _runs_folder(tmp_path)
    with pytest.raises(ValueError, match=r"The line's (trigger|mute) is the workflow's choice"):
        run_line(
            _records_with(preset(ProcessingMode.ACTIVE), step),
            read_profile(lines["active"][2]),
            lines["active"][2],
            runs_folder,
            workers=WORKERS,
        )
    assert not runs_folder.exists()


def test_a_line_shorter_than_the_shortest_length_is_run_whole(
    made_lines: dict[str, Path], tmp_path: Path
) -> None:
    profile_folder = tmp_path / "records" / "line"
    short_line(made_lines["active"], profile_folder, 4)
    runs_folder = _runs_folder(tmp_path)
    run = run_line(
        preset(ProcessingMode.ACTIVE),
        read_profile(profile_folder),
        profile_folder,
        runs_folder,
        workers=2,
        invert=False,
    )
    assert [one.window_receiver_count for one in run.tried_lengths] == [4]
    assert _manifest(runs_folder / run.run_id).processing.windowing.receiver_count == 4


def test_a_line_too_short_for_a_window_is_refused_before_its_run(
    made_lines: dict[str, Path], tmp_path: Path
) -> None:
    profile_folder = tmp_path / "records" / "line"
    short_line(made_lines["active"], profile_folder, 2)
    runs_folder = _runs_folder(tmp_path)
    with pytest.raises(ValueError, match="2 receivers"):
        run_line(
            preset(ProcessingMode.ACTIVE),
            read_profile(profile_folder),
            profile_folder,
            runs_folder,
            workers=2,
        )
    assert not runs_folder.exists()


def test_a_setting_the_workflow_chooses_changed_but_not_given_is_refused(
    lines: Lines, tmp_path: Path
) -> None:
    # Another setting given: the window length, changed, still the workflow's.
    runs_folder = _runs_folder(tmp_path)
    processing = preset(ProcessingMode.ACTIVE)
    longer = processing.replace(windowing=processing.windowing.replace(receiver_count=13))
    with pytest.raises(ValueError, match=r"windowing\.receiver_count is the workflow's choice"):
        run_line(
            longer,
            read_profile(lines["active"][2]),
            lines["active"][2],
            runs_folder,
            workers=WORKERS,
            given={"windowing.receiver_step": "1"},
        )
    assert not runs_folder.exists()


@pytest.mark.parametrize("given", [{}, {"DispersionPhaseShift.wave_type": "love"}])
def test_a_processing_imaging_other_waves_than_the_workflow_picks_is_refused(
    given: dict[str, str], lines: Lines, tmp_path: Path
) -> None:
    # Given or not: the workflow picks Rayleigh waves alone.
    runs_folder = _runs_folder(tmp_path)
    processing = applied(preset(ProcessingMode.ACTIVE), {"DispersionPhaseShift.wave_type": "love"})
    with pytest.raises(ValueError, match=r"rayleigh waves alone: DispersionPhaseShift\.wave_type"):
        run_line(
            processing,
            read_profile(lines["active"][2]),
            lines["active"][2],
            runs_folder,
            workers=WORKERS,
            given=given,
        )
    assert not runs_folder.exists()


def test_a_setting_the_workflow_chooses_given_as_the_presets_to_float_noise_is_left(
    test_records_dir: Path, tmp_path: Path
) -> None:
    # The passive preset's segments a float step longer, as another sum makes 1 s: the preset's,
    # not refused; the run stopped before it starts, so nothing runs.
    runs_folder = _runs_folder(tmp_path)
    processing = preset(ProcessingMode.PASSIVE)
    steps = tuple(
        step.replace(segment_duration_s=math.nextafter(step.segment_duration_s, math.inf))
        if isinstance(step, SliceSegments)
        else step
        for step in processing.windows.steps
    )
    stop = threading.Event()
    stop.set()
    with pytest.raises(Stopped):
        run_line(
            processing.replace(windows=processing.windows.replace(steps=steps)),
            read_profile(test_records_dir / "test_passive_profile"),
            test_records_dir / "test_passive_profile",
            runs_folder,
            workers=WORKERS,
            stop=stop,
        )
    assert not runs_folder.exists()


def test_the_settings_the_workflow_leaves_are_the_processings(lines: Lines, tmp_path: Path) -> None:
    runs_folder = _runs_folder(tmp_path)
    processing = _given_length(preset(ProcessingMode.ACTIVE))
    run = run_line(
        processing.replace(windowing=processing.windowing.replace(receiver_step=2)),
        read_profile(lines["active"][2]),
        lines["active"][2],
        runs_folder,
        workers=WORKERS,
        given=GIVEN_LENGTH,
        invert=False,
    )
    manifest = _manifest(runs_folder / run.run_id)
    assert manifest.processing.windowing.receiver_step == 2
    window_receiver_count = manifest.processing.windowing.receiver_count
    assert manifest.position_count == len(range(0, RECEIVER_COUNT - window_receiver_count + 1, 2))


def test_a_given_window_length_is_the_only_one_tried(lines: Lines, tmp_path: Path) -> None:
    # 13 receivers, the user's, kept with its trial windows' result.
    runs_folder = _runs_folder(tmp_path)
    given = {"windowing.receiver_count": "13"}
    run = run_line(
        applied(preset(ProcessingMode.ACTIVE), {"windowing.receiver_count": 13}),
        read_profile(lines["active"][2]),
        lines["active"][2],
        runs_folder,
        workers=WORKERS,
        given=given,
        invert=False,
    )
    folder = runs_folder / run.run_id
    assert run.given == given and read_workflow_record(folder) == run
    assert _manifest(folder).processing.windowing.receiver_count == 13
    lengths = {path.name for path in (folder / TRIALS_FOLDER).iterdir()} - {MUTE_TRIALS_FOLDER}
    assert lengths == {"13"}
    assert "windowing.receiver_count" not in [choice.setting for choice in run.line]
    # The user's, the only one recorded.
    assert [one.window_receiver_count for one in run.tried_lengths] == [13]


def test_a_given_band_end_is_the_lines(lines: Lines, tmp_path: Path) -> None:
    # The user's 4 Hz for the whole line, never moved.
    runs_folder = _runs_folder(tmp_path)
    processing = applied(
        _given_length(preset(ProcessingMode.ACTIVE)),
        {"DispersionPhaseShift.min_frequency_hz": 4.0},
    )
    run = run_line(
        processing,
        read_profile(lines["active"][2]),
        lines["active"][2],
        runs_folder,
        workers=WORKERS,
        given={**GIVEN_LENGTH, "DispersionPhaseShift.min_frequency_hz": "4"},
        invert=False,
    )
    imaging = _manifest(runs_folder / run.run_id).processing.windows.first(DispersionPhaseShift)
    assert imaging is not None and imaging.min_frequency_hz == pytest.approx(4.0)
    assert "DispersionPhaseShift.min_frequency_hz" not in [choice.setting for choice in run.line]


def test_a_given_trigger_is_the_lines_its_mute_tried(lines: Lines, tmp_path: Path) -> None:
    # The user's 2 ms for every record; the mute trial run with it.
    runs_folder = _runs_folder(tmp_path)
    trigger = Shift(trigger_time_s=0.002)
    run = run_line(
        _records_with(_given_length(preset(ProcessingMode.ACTIVE)), trigger),
        read_profile(lines["active"][2]),
        lines["active"][2],
        runs_folder,
        workers=WORKERS,
        given={**GIVEN_LENGTH, "Shift.trigger_time_s": "0.002"},
        invert=False,
    )
    folder = runs_folder / run.run_id
    records = _manifest(folder).processing.records
    assert [step for step in records.steps if isinstance(step, Shift)] == [trigger]
    settings = [choice.setting for choice in run.line]
    assert "Shift.trigger_time_s" not in settings and "Mute" in settings
    assert (folder / TRIALS_FOLDER / MUTE_TRIALS_FOLDER).is_dir()


def test_a_given_mute_is_the_lines_no_mute_tried(lines: Lines, tmp_path: Path) -> None:
    runs_folder = _runs_folder(tmp_path)
    muting = Mute(max_velocity_m_per_s=1_500.0)
    processing = _records_with(_given_length(preset(ProcessingMode.ACTIVE)), muting)
    run = run_line(
        processing,
        read_profile(lines["active"][2]),
        lines["active"][2],
        runs_folder,
        workers=WORKERS,
        given={**GIVEN_LENGTH, "Mute.max_velocity_m_per_s": "1500"},
        invert=False,
    )
    folder = runs_folder / run.run_id
    manifest = _manifest(folder)
    records = manifest.processing.records
    assert [step for step in records.steps if isinstance(step, Mute)] == [muting]
    assert manifest.processing.record_steps == {}
    assert not (folder / TRIALS_FOLDER / MUTE_TRIALS_FOLDER).exists()
    assert not {"Mute", "Shift.trigger_time_s"} & {choice.setting for choice in run.line}


def test_given_shot_distances_are_the_lines(
    lines: Lines, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Shots 4.5 to 40.5 m from each window's middle, the user's: not the line's reach (stood in
    # for: 30 m).
    runs_folder = _runs_folder(tmp_path)

    def reaching(*_: object) -> float:
        return 30.0

    monkeypatch.setattr(running, "measured_reach_m", reaching)
    processing = _given_length(preset(ProcessingMode.ACTIVE))
    run = run_line(
        processing.replace(
            windowing=processing.windowing.replace(min_distance_m=4.5, max_distance_m=40.5)
        ),
        read_profile(lines["active"][2]),
        lines["active"][2],
        runs_folder,
        workers=WORKERS,
        given={
            **GIVEN_LENGTH,
            "windowing.min_distance_m": "4.5",
            "windowing.max_distance_m": "40.5",
        },
        invert=False,
    )
    windowing = _manifest(runs_folder / run.run_id).processing.windowing
    assert (windowing.min_distance_m, windowing.max_distance_m) == pytest.approx((4.5, 40.5))
    assert "windowing.max_distance_m" not in [choice.setting for choice in run.line]


def test_the_lines_reach_is_its_farthest_shot(
    lines: Lines, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runs_folder = _runs_folder(tmp_path)

    def reaching(*_: object) -> float:
        return 30.0

    monkeypatch.setattr(running, "measured_reach_m", reaching)
    run = run_line(
        _given_length(preset(ProcessingMode.ACTIVE)),
        read_profile(lines["active"][2]),
        lines["active"][2],
        runs_folder,
        workers=WORKERS,
        given=GIVEN_LENGTH,
        invert=False,
    )
    windowing = _manifest(runs_folder / run.run_id).processing.windowing
    assert windowing.max_distance_m == pytest.approx(30.0)
    (far,) = (choice for choice in run.line if choice.setting == "windowing.max_distance_m")
    assert far.value == "30" and "median SNR falls under" in far.why


def test_a_given_inversion_depth_and_iterations_are_every_windows(
    lines: Lines, tmp_path: Path
) -> None:
    # The deepest interface at 12 m, the user's, in place of each window's longest wavelength over
    # 2; the chains' iterations theirs too: none inverted again, though short chains never
    # converge.
    runs_folder = _runs_folder(tmp_path)
    prior = PRIOR.replace(max_depth_m=12.0)
    given = {
        **GIVEN_LENGTH,
        "prior.max_depth_m": "12",
        "sampling.iteration_count": f"{SHORT_SAMPLING.iteration_count}",
    }
    run = run_line(
        _given_length(preset(ProcessingMode.ACTIVE)),
        read_profile(lines["active"][2]),
        lines["active"][2],
        runs_folder,
        workers=WORKERS,
        given=given,
        prior=prior,
        sampling=SHORT_SAMPLING,
    )
    folder = runs_folder / run.run_id
    inverted = [unit for unit in window_folders(folder) if (folder / unit / RESULT_FILE).exists()]
    assert inverted
    for unit in inverted:
        result = load_result(folder / unit)
        assert result is not None and result.sampling == SHORT_SAMPLING
        assert result.prior == resolved_prior(folder / unit, prior)
        assert isinstance(result.prior, FreeLayers)
        assert result.prior.max_depth_m == pytest.approx(12.0)
        settings = [choice.setting for choice in run.windows[unit]]
        assert [setting for setting in settings if setting in INVERSION_SETTINGS] == [
            "prior.min_shear_velocity_m_per_s",
            "prior.max_shear_velocity_m_per_s",
            "prior.min_depth_m",
        ]
    # Every window with a curve G4 did not reject inverted, none other.
    for unit in window_folders(folder):
        gates = _gates(run.judged, unit)
        assert (unit in inverted) == ("G4" in gates and gates["G4"].verdict != "reject")


def test_a_run_tells_its_id_once_its_manifest_is_written_before_its_work(
    lines: Lines, tmp_path: Path
) -> None:
    # Stopped as it is told: none of its work done, nothing kept.
    runs_folder = _runs_folder(tmp_path)
    stop = threading.Event()
    told: list[RunManifest] = []

    def started(run_id: str) -> None:
        folder = runs_folder / run_id
        assert being_computed(folder)
        told.append(_manifest(folder))
        stop.set()

    with pytest.raises(Stopped):
        run_line(
            preset(ProcessingMode.ACTIVE),
            read_profile(lines["active"][2]),
            lines["active"][2],
            runs_folder,
            workers=WORKERS,
            stop=stop,
            on_started=started,
        )
    (manifest,) = told
    assert (manifest.records, manifest.windows, manifest.ended) == ((), (), None)
    assert list(runs_folder.iterdir()) == []

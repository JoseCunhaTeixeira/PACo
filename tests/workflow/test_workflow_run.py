"""A line's run end to end: its records, its length, each window's shot range, the images and
each window's mode 0, in a run folder PAC's pages open, the workflow's choices in workflow.json;
the settings the user gave kept at every shot and window."""

import math
import shutil
import threading
from collections.abc import Callable, Sequence
from pathlib import Path

import pytest
from obspy import read
from sigpipe.algorithms.dispersion.sections import pseudo_section
from sigpipe.algorithms.inversion.dispersion.seismic.free_layers import resolve_free_layers
from sigpipe.applications.line.folder import (
    ERROR_LOG_FILE,
    IMAGE_FILE,
    RECORDS_FOLDER,
    STREAM_FILE,
    UNMUTED_FILE,
    WINDOW_FILE,
    being_computed,
    held_windows,
    record_folder,
    window_folder,
    window_folders,
    xmid_of,
)
from sigpipe.applications.line.inversion import RESULT_FILE, InversionSection, load_result
from sigpipe.applications.line.manifest import RecordOutcome, RunManifest, WindowOutcome
from sigpipe.applications.line.picking import PseudoSections, load_curves
from sigpipe.applications.line.processing import LineProcessing, ProcessingMode
from sigpipe.applications.line.products import load_product
from sigpipe.applications.line.runner import RunFailed, process_windows
from sigpipe.io.profile_folder import read_profile
from sigpipe.objects.acquisition.profile import Profile
from sigpipe.objects.acquisition.window import Exclusions, Window
from sigpipe.objects.inversion.inversion import FreeLayers
from sigpipe.objects.measures.report import SignalReport, report_path
from sigpipe.objects.records.selection import Selection
from sigpipe.pipelines.steps.dispersion import DispersionPhaseShift
from sigpipe.pipelines.steps.files import Save
from sigpipe.pipelines.steps.records import Mute, SelectionFK, Shift, SliceSegments
from sigpipe.running.tasks import Stopped
from stored_lines import short_line
from workflow_lines import RECEIVER_COUNT, SHORT_SAMPLING, WORKERS, Lines

from paco.presets import preset
from paco.workflow import run as running
from paco.workflow.bands import window_band
from paco.workflow.inversion import PRIOR, RETRY_FACTOR
from paco.workflow.picking import pick_mode_0
from paco.workflow.record import TRIALS_FOLDER, Choice, read_workflow_record
from paco.workflow.run import own_steps, run_line
from paco.workflow.shots import SHOTS_FOLDER
from paco.workflow.windows import WINDOW_RECEIVER_COUNTS, ladder, with_step

# The choices of a window inverted: its bounds from its curve and its sampling.
INVERSION_SETTINGS = (
    "prior.min_shear_velocity_m_per_s",
    "prior.max_shear_velocity_m_per_s",
    "prior.min_depth_m",
    "prior.max_depth_m",
    "sampling.iteration_count",
)


# A run test needing a few windows alone: a window every this many receivers (4 or 5 a length on
# the stored line), its images made in a fraction of the time.
FEW_WINDOWS_STEP = 4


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


def _few_windows(processing: LineProcessing) -> LineProcessing:
    """`processing` with a window every FEW_WINDOWS_STEP receivers."""
    return processing.replace(
        windowing=processing.windowing.replace(receiver_step=FEW_WINDOWS_STEP)
    )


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


def _imaging(processing: LineProcessing) -> DispersionPhaseShift:
    imaging = processing.windows.first(DispersionPhaseShift)
    assert imaging is not None
    return imaging


def test_a_line_runs_end_to_end(lines: Lines, tmp_path: Path) -> None:
    runs_folder = _runs_folder(tmp_path)
    run = run_line(
        preset(ProcessingMode.ACTIVE),
        read_profile(lines["active"][2]),
        lines["active"][2],
        runs_folder,
        workers=WORKERS,
    )
    folder = runs_folder / run.run_id
    assert read_workflow_record(folder) == run and run.given == {}
    manifest = _manifest(folder)
    chosen = next(choice for choice in run.line if choice.setting == "windowing.receiver_count")
    assert manifest.processing.windowing.receiver_count == int(chosen.value)
    # Every length of the ladder tried, shortest first, each compared at the longest's windows'
    # xmids, its windows there in its trial; the length kept the one clean at the most, as it says.
    tried = run.tried_lengths
    assert [one.window_receiver_count for one in tried] == list(
        ladder(WINDOW_RECEIVER_COUNTS, RECEIVER_COUNT)
    )
    longest = tried[-1]
    assert list(longest.windows) == held_windows(
        folder / TRIALS_FOLDER / f"{longest.window_receiver_count}"
    )
    for one in tried:
        assert len(one.windows) == len(one.clean) == len(longest.windows)
        trial = folder / TRIALS_FOLDER / f"{one.window_receiver_count}"
        assert all((trial / window / IMAGE_FILE).exists() for window in one.windows)
    (kept,) = (one for one in tried if one.window_receiver_count == int(chosen.value))
    assert sum(kept.clean) == max(sum(one.clean) for one in tried)
    assert chosen.why.startswith(
        f"clean at {sum(kept.clean)} of {len(kept.clean)} windows compared, the most"
    )
    # The line's grid, its top as chosen.
    grid = next(
        choice
        for choice in run.line
        if choice.setting == "DispersionPhaseShift.max_velocity_m_per_s"
    )
    line_imaging = manifest.processing.windows.first(DispersionPhaseShift)
    assert line_imaging is not None
    assert line_imaging.max_velocity_m_per_s == pytest.approx(float(grid.value))
    assert all((folder / record.folder).is_dir() for record in manifest.records)
    # Each shot its own trigger and mute, with their reasons; its scratch pass gone.
    record_steps = manifest.processing.record_steps
    assert set(record_steps) == set(run.records) == {record.name for record in manifest.records}
    for name, steps in record_steps.items():
        assert isinstance(steps.steps[0], Shift) and steps.steps[0].trigger_time_s is not None
        assert run.records[name][0].setting == "Shift.trigger_time_s"
        mute = steps.first(Mute)
        settings = {choice.setting for choice in run.records[name]}
        assert (mute is None) == ("Mute" in settings)
        assert (
            mute is None or (record_folder(folder / RECORDS_FOLDER, name) / UNMUTED_FILE).exists()
        )
    assert not (folder / SHOTS_FOLDER).exists()
    imaged = [window for window in manifest.windows if window.status == "succeeded"]
    assert imaged and all((folder / window.folder / IMAGE_FILE).exists() for window in imaged)
    assert any(load_curves(folder / window.folder) for window in imaged)
    assert set(run.windows) == {window.folder for window in manifest.windows}
    inverted = []
    for window in manifest.windows:
        settings = [choice.setting for choice in run.windows[window.folder]]
        has_mode_0 = any(curve.mode == 0 for curve in load_curves(folder / window.folder))
        # A window holding mode 0 inverted, its bounds and its sampling said.
        assert settings == [
            "windowing.min_distance_m",
            "windowing.max_distance_m",
            "DispersionPhaseShift.min_frequency_hz",
            "DispersionPhaseShift.max_frequency_hz",
            "rayleigh_0",
            *(INVERSION_SETTINGS if has_mode_0 else ()),
        ]
        assert (folder / window.folder / RESULT_FILE).exists() == has_mode_0
        if has_mode_0:
            inverted.append(window.folder)
            result = load_result(folder / window.folder)
            assert result is not None and result.prior == resolved_prior(folder / window.folder)
            # The short chains never converge: inverted again with twice their iterations.
            assert result.sampling == SHORT_SAMPLING.replace(
                iteration_count=RETRY_FACTOR * SHORT_SAMPLING.iteration_count
            )
        # Imaged over the band most of the records it stacks keep usable.
        imaging = manifest.processing.steps_of_window(window.folder).first(DispersionPhaseShift)
        stacked = Window.load(folder / window.folder / WINDOW_FILE)
        band_hz = window_band(stacked, ProcessingMode.ACTIVE, folder, folder)
        assert imaging is not None and band_hz is not None
        assert (imaging.min_frequency_hz, imaging.max_frequency_hz) == pytest.approx(band_hz)
    failed = {window.folder for window in manifest.windows if window.status == "failed"}
    assert {failure.where for failure in run.failures} == failed
    # The line saved as the run left it: mode 0's pseudo-section over the windows' picks.
    units = window_folders(folder)
    mode_0 = [
        next((one for one in load_curves(folder / unit) if one.mode == 0), None) for unit in units
    ]
    sections = load_product(folder, PseudoSections)
    assert sections is not None and sum(one is not None for one in mode_0) >= 2
    expected = pseudo_section([xmid_of(unit) for unit in units], mode_0)
    assert sections.sections["rayleigh_0"].model_dump_json() == expected.model_dump_json()
    # ...and the inversions' section, over the windows inverted.
    assert len(inverted) >= 2 and load_product(folder, InversionSection) is not None


def test_a_runs_manifest_grows_as_its_windows_finish_ended_none_until_it_ends(
    lines: Lines, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runs_folder = _runs_folder(tmp_path)
    read: list[tuple[RunManifest, bool]] = []  # its manifest as read, whether it was being computed

    def read_in(run_folder: Path) -> None:
        read.append((_manifest(run_folder), being_computed(run_folder)))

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
        # The run's windows, its manifest read as they start, then as each finishes (the next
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

    def read_as_picked(
        run_folder: Path, windows: Sequence[Window]
    ) -> dict[str, tuple[Choice, ...]]:
        read_in(run_folder)  # its windows done, its picks and line not yet
        return pick_mode_0(run_folder, windows)

    monkeypatch.setattr(running, "process_windows", read_as_they_finish)
    monkeypatch.setattr(running, "pick_mode_0", read_as_picked)
    run = run_line(
        preset(ProcessingMode.ACTIVE),
        read_profile(lines["active"][2]),
        lines["active"][2],
        runs_folder,
        workers=WORKERS,
        invert=False,
    )
    manifest = _manifest(runs_folder / run.run_id)
    window_count = len(manifest.windows)
    assert [len(one.windows) for one, _ in read] == [*range(window_count + 1), window_count]
    (first,) = read[1][0].windows  # read as the first finished, the next computing
    assert first.status == "succeeded" and first.folder in run.windows
    names = [record.name for record in manifest.records]
    assert all([record.name for record in one.records] == names for one, _ in read)
    assert all(one.ended is None and one.finished_at is None and computed for one, computed in read)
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
        preset(ProcessingMode.ACTIVE),
        read_profile(profile_folder),
        profile_folder,
        runs_folder,
        workers=2,
        invert=False,
    )
    (failure,) = [failure for failure in run.failures if failure.where == "3.mseed"]
    assert failure.error.startswith("ValueError")
    manifest = _manifest(runs_folder / run.run_id)
    assert manifest.exclusions.records == ("3.mseed",)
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
        # The run's windows' loop failing itself once its first window finished, as sigpipe's says.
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
            preset(ProcessingMode.ACTIVE),
            read_profile(lines["active"][2]),
            lines["active"][2],
            runs_folder,
            workers=WORKERS,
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

    def stopped(*_: object) -> None:
        raise Stopped()

    monkeypatch.setattr(running, "pick_mode_0", stopped)
    with pytest.raises(Stopped) as raised:
        run_line(
            preset(ProcessingMode.ACTIVE),
            read_profile(lines["active"][2]),
            lines["active"][2],
            runs_folder,
            workers=WORKERS,
            given={"prior.max_depth_m": "30"},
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
    assert record is not None and record.given == {"prior.max_depth_m": "30"}
    assert (record.line, record.windows, record.records) == ((), {}, {})
    # Each stage told as it started, a stage's units as each finished, up to its stop.
    assert list(dict.fromkeys(stage.partition(":")[0] for stage in stages)) == [
        "choosing each shot's trigger and mute",
        "preprocessing the records",
        "trying window lengths",
        "making the dispersion images",
        "auto-picking mode 0 on every window",
    ]
    count = len(manifest.windows)
    assert stages[-2] == f"making the dispersion images: {count} of {count}"


def test_a_run_stopped_before_its_windows_leaves_nothing(
    lines: Lines, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Stopped in its trials, as sigpipe's runner stops (a trial window finished, not the run's):
    # no window of the run succeeded, nothing to keep.
    runs_folder = _runs_folder(tmp_path)

    def stopped(*_: object, **__: object) -> None:
        raise Stopped((WindowOutcome(xmid_m=4.0, folder="xmid_4.00", status="succeeded"),))

    monkeypatch.setattr(running, "line_grid", stopped)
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
    # Each shot's and each window's own steps are the workflow's, whatever the user gave.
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
    # In the records' steps, none of its settings given: each shot's, the workflow's choice.
    runs_folder = _runs_folder(tmp_path)
    with pytest.raises(ValueError, match=r"Each shot's (trigger|mute) is the workflow's choice"):
        run_line(
            _records_with(preset(ProcessingMode.ACTIVE), step),
            read_profile(lines["active"][2]),
            lines["active"][2],
            runs_folder,
            workers=WORKERS,
        )
    assert not runs_folder.exists()


def test_a_line_too_short_for_a_window_is_refused_before_its_run(
    made_lines: dict[str, Path], tmp_path: Path
) -> None:
    profile_folder = tmp_path / "records" / "line"
    short_line(made_lines["active"], profile_folder, 4)
    runs_folder = _runs_folder(tmp_path)
    with pytest.raises(ValueError, match="4 receivers"):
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
    processing = preset(ProcessingMode.ACTIVE)
    love = _imaging(processing).replace(wave_type="love")
    with pytest.raises(ValueError, match=r"rayleigh waves alone: DispersionPhaseShift\.wave_type"):
        run_line(
            processing.replace(windows=with_step(processing.windows, love)),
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
    processing = preset(ProcessingMode.ACTIVE)
    run = run_line(
        processing.replace(windowing=processing.windowing.replace(receiver_step=2)),
        read_profile(lines["active"][2]),
        lines["active"][2],
        runs_folder,
        workers=WORKERS,
        invert=False,
    )
    manifest = _manifest(runs_folder / run.run_id)
    assert manifest.processing.windowing.receiver_step == 2
    window_receiver_count = manifest.processing.windowing.receiver_count
    assert manifest.position_count == len(range(0, RECEIVER_COUNT - window_receiver_count + 1, 2))


def test_a_given_window_length_is_the_only_one_tried(lines: Lines, tmp_path: Path) -> None:
    # 13 receivers, past the half of the line's 24 the workflow tries: the user's, kept.
    runs_folder = _runs_folder(tmp_path)
    processing = _few_windows(preset(ProcessingMode.ACTIVE))
    given = {"windowing.receiver_count": "13"}
    run = run_line(
        processing.replace(windowing=processing.windowing.replace(receiver_count=13)),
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
    assert [length.name for length in (folder / TRIALS_FOLDER).iterdir()] == ["13"]
    assert "windowing.receiver_count" not in [choice.setting for choice in run.line]
    # The user's, the only one recorded.
    assert [one.window_receiver_count for one in run.tried_lengths] == [13]


def test_a_given_band_end_is_every_windows_the_other_its_own(lines: Lines, tmp_path: Path) -> None:
    # Each window's records keep 2.7 Hz up: the user's 4 Hz in its place, its top its own.
    runs_folder = _runs_folder(tmp_path)
    processing = _few_windows(preset(ProcessingMode.ACTIVE))
    from_4_hz = with_step(processing.windows, _imaging(processing).replace(min_frequency_hz=4.0))
    run = run_line(
        processing.replace(windows=from_4_hz),
        read_profile(lines["active"][2]),
        lines["active"][2],
        runs_folder,
        workers=WORKERS,
        given={"DispersionPhaseShift.min_frequency_hz": "4"},
        invert=False,
    )
    folder = runs_folder / run.run_id
    manifest = _manifest(folder)
    assert manifest.windows
    for window in manifest.windows:
        imaging = manifest.processing.steps_of_window(window.folder).first(DispersionPhaseShift)
        stacked = Window.load(folder / window.folder / WINDOW_FILE)
        band_hz = window_band(stacked, ProcessingMode.ACTIVE, folder, folder)
        assert imaging is not None and band_hz is not None and band_hz[0] < 4.0
        assert (imaging.min_frequency_hz, imaging.max_frequency_hz) == pytest.approx(
            (4.0, band_hz[1])
        )
        settings = [choice.setting for choice in run.windows[window.folder]]
        assert (
            "DispersionPhaseShift.max_frequency_hz" in settings
            and "DispersionPhaseShift.min_frequency_hz" not in settings
        )


def test_a_given_trigger_is_every_records_each_muted_on_its_own(
    lines: Lines, tmp_path: Path
) -> None:
    # The user's 2 ms in place of each shot's own (0 to 2.2 ms where its first breaks put it);
    # each shot's mute still its own, on its record moved by the user's trigger.
    runs_folder = _runs_folder(tmp_path)
    trigger = Shift(trigger_time_s=0.002)
    run = run_line(
        _records_with(_few_windows(preset(ProcessingMode.ACTIVE)), trigger),
        read_profile(lines["active"][2]),
        lines["active"][2],
        runs_folder,
        workers=WORKERS,
        given={"Shift.trigger_time_s": "0.002"},
        invert=False,
    )
    manifest = _manifest(runs_folder / run.run_id)
    assert manifest.processing.record_steps  # their own mutes
    for record in manifest.records:
        steps = manifest.processing.steps_of(record.name)
        settings = [choice.setting for choice in run.records[record.name]]
        assert [step for step in steps.steps if isinstance(step, Shift)] == [trigger]
        assert "Shift.trigger_time_s" not in settings
        assert (steps.first(Mute) is None) == ("Mute" in settings)


def test_a_given_mute_is_every_records_each_on_its_own_trigger(
    lines: Lines, tmp_path: Path
) -> None:
    runs_folder = _runs_folder(tmp_path)
    muting = Mute(max_velocity_m_per_s=1_500.0)
    run = run_line(
        _records_with(_few_windows(preset(ProcessingMode.ACTIVE)), muting),
        read_profile(lines["active"][2]),
        lines["active"][2],
        runs_folder,
        workers=WORKERS,
        given={"Mute.max_velocity_m_per_s": "1500"},
        invert=False,
    )
    manifest = _manifest(runs_folder / run.run_id)
    for record in manifest.records:
        steps = manifest.processing.steps_of(record.name)
        assert isinstance(steps.steps[0], Shift)
        assert [step for step in steps.steps if isinstance(step, Mute)] == [muting]
        assert [choice.setting for choice in run.records[record.name]] == ["Shift.trigger_time_s"]


def test_a_given_trigger_and_mute_leave_no_record_its_own_steps(
    lines: Lines, tmp_path: Path
) -> None:
    runs_folder = _runs_folder(tmp_path)
    processing = _records_with(
        _few_windows(preset(ProcessingMode.ACTIVE)),
        Shift(trigger_time_s=0.002),
        Mute(max_velocity_m_per_s=1_500.0),
    )
    run = run_line(
        processing,
        read_profile(lines["active"][2]),
        lines["active"][2],
        runs_folder,
        workers=WORKERS,
        given={"Shift.trigger_time_s": "0.002", "Mute.max_velocity_m_per_s": "1500"},
        invert=False,
    )
    folder = runs_folder / run.run_id
    manifest = _manifest(folder)
    assert manifest.processing.records == processing.records
    assert manifest.processing.record_steps == {} and run.records == {}
    assert not (folder / SHOTS_FOLDER).exists()


def test_given_shot_distances_are_every_windows(
    lines: Lines, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Shots 4.5 to 40.5 m from each window's middle, the user's: no window its own range (the
    # workflow's nearest 7.6 to 9.8 m away), nor the line's reach (stood in for: 30 m).
    runs_folder = _runs_folder(tmp_path)
    reach_m = 30.0

    def reaching(*_: object) -> float:
        return reach_m

    monkeypatch.setattr(running, "measured_reach_m", reaching)
    processing = _few_windows(preset(ProcessingMode.ACTIVE))
    run = run_line(
        processing.replace(
            windowing=processing.windowing.replace(min_distance_m=4.5, max_distance_m=40.5)
        ),
        read_profile(lines["active"][2]),
        lines["active"][2],
        runs_folder,
        workers=WORKERS,
        given={"windowing.min_distance_m": "4.5", "windowing.max_distance_m": "40.5"},
        invert=False,
    )
    folder = runs_folder / run.run_id
    windowing = _manifest(folder).processing.windowing
    assert (windowing.min_distance_m, windowing.max_distance_m) == pytest.approx((4.5, 40.5))
    _, profile, _ = lines["active"]
    shots_m = {
        record.name: record.source.x_m for record in profile.records if record.source is not None
    }
    distances_m = []
    for window in _manifest(folder).windows:
        stacked = Window.load(folder / window.folder / WINDOW_FILE)
        distances_m += [abs(shots_m[name] - stacked.xmid_m) for name in stacked.records]
        settings = {choice.setting for choice in run.windows[window.folder]}
        assert not settings & {"windowing.min_distance_m", "windowing.max_distance_m"}
    assert distances_m and all(4.5 < distance_m < 40.5 for distance_m in distances_m)
    assert any(distance_m > reach_m for distance_m in distances_m)
    assert "windowing.max_distance_m" not in [choice.setting for choice in run.line]


def test_a_given_inversion_depth_and_iterations_are_every_windows(
    lines: Lines, tmp_path: Path
) -> None:
    # The deepest interface at 12 m, the user's, in place of each window's longest wavelength over
    # 2; the chains' iterations theirs too: none inverted again, though short chains never
    # converge.
    runs_folder = _runs_folder(tmp_path)
    prior = PRIOR.replace(max_depth_m=12.0)
    given = {
        "prior.max_depth_m": "12",
        "sampling.iteration_count": f"{SHORT_SAMPLING.iteration_count}",
    }
    run = run_line(
        _few_windows(preset(ProcessingMode.ACTIVE)),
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


def test_a_run_without_its_inversion_ends_after_its_picks(lines: Lines, tmp_path: Path) -> None:
    runs_folder = _runs_folder(tmp_path)
    run = run_line(
        _few_windows(preset(ProcessingMode.ACTIVE)),
        read_profile(lines["active"][2]),
        lines["active"][2],
        runs_folder,
        workers=WORKERS,
        invert=False,
    )
    folder = runs_folder / run.run_id
    assert _manifest(folder).ended == "completed" and read_workflow_record(folder) == run
    units = window_folders(folder)
    assert any(curve.mode == 0 for unit in units for curve in load_curves(folder / unit))
    assert not any((folder / unit / RESULT_FILE).exists() for unit in units)
    assert all(
        choice.setting not in INVERSION_SETTINGS
        for choices in run.windows.values()
        for choice in choices
    )
    sections = load_product(folder, PseudoSections)
    assert sections is not None and "rayleigh_0" in sections.sections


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


def _passive_trial(tmp_path: Path) -> tuple[list[Window], Path]:
    """Two windows of a passive line's trial at its length, in <tmp_path>/trial: the first's
    segments (their f-k ratios: 25 of 65 over 0.35) and its stack (its usable band, 6 to 30 Hz)
    saved there; the second's nothing."""
    measured, unmeasured = (
        Window(xmid_m=xmid_m, receiver_indices=(0, 1, 2), records=(), acquisitions=())
        for xmid_m in (2.5, 5.5)
    )
    trial = tmp_path / "trial"
    folder = trial / window_folder(measured.xmid_m)
    folder.mkdir(parents=True)
    ratios = (0.4,) * 25 + (0.1,) * 40
    kept = tuple(ratio > 0.2 for ratio in ratios)
    Save().run([Selection(threshold=0.2, flip_negatives=True, ratios=ratios, kept=kept)], folder)
    (folder / STREAM_FILE).write_bytes(b"")
    SignalReport(measures=(), usable_band_hz=(6.0, 30.0)).save(report_path(folder / STREAM_FILE))
    return [measured, unmeasured], trial


def test_a_passive_window_takes_its_own_selection_and_band_from_its_trial(tmp_path: Path) -> None:
    # The second window measured nothing: the preset's, no own steps.
    processing = preset(ProcessingMode.PASSIVE)
    windows, trial = _passive_trial(tmp_path)
    measured, unmeasured = windows

    steps, choices = own_steps(processing, windows, tmp_path, trial)

    own = steps[window_folder(measured.xmid_m)]
    assert set(steps) == {window_folder(measured.xmid_m)}
    selection, imaging = own.first(SelectionFK), own.first(DispersionPhaseShift)
    assert selection is not None and imaging is not None
    assert selection.threshold == pytest.approx(0.35)
    assert (imaging.min_frequency_hz, imaging.max_frequency_hz) == pytest.approx((6.0, 30.0))
    settings = [choice.setting for choice in choices[window_folder(measured.xmid_m)]]
    assert settings == [
        "SelectionFK.threshold",
        "DispersionPhaseShift.min_frequency_hz",
        "DispersionPhaseShift.max_frequency_hz",
    ]
    left = choices[window_folder(unmeasured.xmid_m)]
    assert left[0].why == "the preset's, as its segments' f-k ratios are not known"


def test_a_given_threshold_is_every_passive_windows(tmp_path: Path) -> None:
    # The user's 0.25, though the first window's segments would take 0.35: its band its own.
    processing = preset(ProcessingMode.PASSIVE)
    selection = processing.windows.first(SelectionFK)
    assert selection is not None
    windows = with_step(processing.windows, selection.replace(threshold=0.25))
    measured, trial = _passive_trial(tmp_path)

    steps, choices = own_steps(
        processing.replace(windows=windows),
        measured,
        tmp_path,
        trial,
        given={"SelectionFK.threshold": "0.25"},
    )

    own = steps[window_folder(measured[0].xmid_m)]
    assert own.first(SelectionFK) == selection.replace(threshold=0.25)
    assert [choice.setting for choice in choices[window_folder(measured[0].xmid_m)]] == [
        "DispersionPhaseShift.min_frequency_hz",
        "DispersionPhaseShift.max_frequency_hz",
    ]

"""A line's run end to end: its records, its length, each window's shot range, the images and
each window's mode 0, in a run folder PAC's pages open, the workflow's choices in workflow.json."""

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
    record_folder,
    window_folder,
    window_folders,
    xmid_of,
)
from sigpipe.applications.line.inversion import RESULT_FILE, InversionSection, load_result
from sigpipe.applications.line.manifest import RecordOutcome, RunManifest, WindowOutcome
from sigpipe.applications.line.measuring import records_band
from sigpipe.applications.line.picking import PseudoSections, load_curves
from sigpipe.applications.line.processing import LineProcessing, ProcessingMode
from sigpipe.applications.line.products import load_product
from sigpipe.applications.line.runner import RunFailed, process_windows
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
from paco.workflow.inversion import PRIOR, RETRY_FACTOR
from paco.workflow.picking import pick_mode_0
from paco.workflow.record import Choice, read_workflow_record
from paco.workflow.run import own_steps, run_line
from paco.workflow.shots import SHOTS_FOLDER

# The choices of a window inverted: its bounds from its curve and its sampling.
INVERSION_SETTINGS = (
    "prior.min_shear_velocity_m_per_s",
    "prior.max_shear_velocity_m_per_s",
    "prior.min_depth_m",
    "prior.max_depth_m",
    "sampling.iteration_count",
)


def resolved_prior(window: Path) -> FreeLayers:
    """The workflow's prior with the bounds the window's mode 0 gives (sigpipe's
    resolve_free_layers)."""
    (curve,) = (one for one in load_curves(window) if one.mode == 0)
    return resolve_free_layers(PRIOR, curve.frequencies_hz, curve.velocities_m_per_s)


def _runs_folder(tmp_path: Path) -> Path:
    """Where the line's runs are made in `tmp_path`: a processing folder's, the profile's."""
    return tmp_path / "processing" / "line"


def _manifest(folder: Path) -> RunManifest:
    return RunManifest.model_validate_json((folder / "run.json").read_text(encoding="utf-8"))


def test_a_line_runs_end_to_end(lines: Lines, tmp_path: Path) -> None:
    runs_folder = _runs_folder(tmp_path)
    run = run_line(preset(ProcessingMode.ACTIVE), lines["active"][2], runs_folder, workers=WORKERS)
    folder = runs_folder / run.run_id
    assert read_workflow_record(folder) == run
    manifest = _manifest(folder)
    chosen = next(choice for choice in run.line if choice.setting == "windowing.receiver_count")
    assert manifest.processing.windowing.receiver_count == int(chosen.value)
    # The line's grid, its top as chosen.
    grid = next(choice for choice in run.line if choice.setting == "band.max_velocity_m_per_s")
    line_imaging = manifest.processing.windows.first(DispersionPhaseShift)
    assert line_imaging is not None
    assert line_imaging.max_velocity_m_per_s == pytest.approx(float(grid.value))
    assert all((folder / record.folder).is_dir() for record in manifest.records)
    # Each shot its own trigger and mute, with their reasons; its scratch pass gone.
    record_steps = manifest.processing.record_steps
    assert set(record_steps) == set(run.records) == {record.name for record in manifest.records}
    for name, steps in record_steps.items():
        assert isinstance(steps.steps[0], Shift) and steps.steps[0].trigger_time_s is not None
        assert run.records[name][0].setting == "shift.trigger_time_s"
        mute = steps.first(Mute)
        settings = {choice.setting for choice in run.records[name]}
        assert (mute is None) == ("muting" in settings)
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
            "band.min_frequency_hz",
            "band.max_frequency_hz",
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
        # Imaged over the band every record it stacks keeps usable.
        imaging = manifest.processing.steps_of_window(window.folder).first(DispersionPhaseShift)
        stacked = Window.load(folder / window.folder / WINDOW_FILE)
        band_hz = records_band(stacked, folder / RECORDS_FOLDER)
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


@pytest.mark.usefixtures("uninverted")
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
    run = run_line(preset(ProcessingMode.ACTIVE), lines["active"][2], runs_folder, workers=WORKERS)
    manifest = _manifest(runs_folder / run.run_id)
    window_count = len(manifest.windows)
    assert [len(one.windows) for one, _ in read] == [*range(window_count + 1), window_count]
    (first,) = read[1][0].windows  # read as the first finished, the next computing
    assert first.status == "succeeded" and first.folder in run.windows
    names = [record.name for record in manifest.records]
    assert all([record.name for record in one.records] == names for one, _ in read)
    assert all(one.ended is None and one.finished_at is None and computed for one, computed in read)
    assert manifest.ended == "completed" and manifest.finished_at is not None


@pytest.mark.usefixtures("uninverted")
def test_a_failing_record_is_recorded_and_left_out(lines: Lines, tmp_path: Path) -> None:
    profile_folder = tmp_path / "records" / "line"
    shutil.copytree(lines["active"][2], profile_folder)
    runs_folder = _runs_folder(tmp_path)
    path = profile_folder / "3.mseed"
    stream = read(path)
    stream[5].data = stream[5].data[:10]  # one trace cut short: the record is not read whole
    stream.write(path, format="MSEED")
    run = run_line(preset(ProcessingMode.ACTIVE), profile_folder, runs_folder, workers=2)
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
        run_line(preset(ProcessingMode.ACTIVE), lines["active"][2], runs_folder, workers=WORKERS)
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

    def stopped(*_: object) -> None:
        raise Stopped()

    monkeypatch.setattr(running, "pick_mode_0", stopped)
    with pytest.raises(Stopped) as raised:
        run_line(preset(ProcessingMode.ACTIVE), lines["active"][2], runs_folder, workers=WORKERS)
    (folder,) = runs_folder.iterdir()
    manifest = _manifest(folder)
    assert manifest.ended == "stopped" and manifest.error is None
    assert isinstance(raised.value.kept, RunManifest) and raised.value.kept.run_id == folder.name
    assert any(window.status == "succeeded" for window in manifest.windows)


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
        run_line(preset(ProcessingMode.ACTIVE), lines["active"][2], runs_folder, workers=WORKERS)
    assert list(runs_folder.iterdir()) == []


def test_a_processing_giving_a_window_its_own_steps_is_refused(
    lines: Lines, tmp_path: Path
) -> None:
    runs_folder = _runs_folder(tmp_path)
    processing = preset(ProcessingMode.ACTIVE)
    own = processing.replace(window_steps={"xmid_10.00": processing.windows})
    with pytest.raises(ValueError, match=r"Each window's own steps \(window_steps\)"):
        run_line(own, lines["active"][2], runs_folder, workers=WORKERS)
    assert not runs_folder.exists()


@pytest.mark.parametrize("own", ["shift", "record_steps"])
def test_a_processing_shifting_or_muting_a_record_is_refused(
    own: str, lines: Lines, tmp_path: Path
) -> None:
    runs_folder = _runs_folder(tmp_path)
    processing = preset(ProcessingMode.ACTIVE)
    shifted = processing.records.replace(steps=(Shift(), *processing.records.steps))
    given = (
        processing.replace(records=shifted)
        if own == "shift"
        else processing.replace(record_steps={"1.mseed": shifted})
    )
    with pytest.raises(ValueError, match=r"trigger and mute \(shift, muting\) are the workflow's"):
        run_line(given, lines["active"][2], runs_folder, workers=WORKERS)
    assert not runs_folder.exists()


def test_a_line_too_short_for_a_window_is_refused_before_its_run(
    made_lines: dict[str, Path], tmp_path: Path
) -> None:
    profile_folder = tmp_path / "records" / "line"
    short_line(made_lines["active"], profile_folder, 4)
    runs_folder = _runs_folder(tmp_path)
    with pytest.raises(ValueError, match="4 receivers"):
        run_line(preset(ProcessingMode.ACTIVE), profile_folder, runs_folder, workers=2)
    assert not runs_folder.exists()


def test_the_settings_the_workflow_chooses_are_refused_in_the_processing(
    lines: Lines, tmp_path: Path
) -> None:
    runs_folder = _runs_folder(tmp_path)
    processing = preset(ProcessingMode.ACTIVE)
    longer = processing.replace(windowing=processing.windowing.replace(receiver_count=13))
    with pytest.raises(ValueError, match=r"windowing\.receiver_count"):
        run_line(longer, lines["active"][2], runs_folder, workers=WORKERS)
    assert not runs_folder.exists()


def test_a_processing_imaging_other_waves_than_the_workflow_picks_is_refused(
    lines: Lines, tmp_path: Path
) -> None:
    runs_folder = _runs_folder(tmp_path)
    processing = preset(ProcessingMode.ACTIVE)
    steps = tuple(
        step.replace(wave_type="love") if isinstance(step, DispersionPhaseShift) else step
        for step in processing.windows.steps
    )
    with pytest.raises(ValueError, match=r"DispersionPhaseShift\.wave_type .*\(rayleigh\)"):
        run_line(
            processing.replace(windows=processing.windows.replace(steps=steps)),
            lines["active"][2],
            runs_folder,
            workers=WORKERS,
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
            test_records_dir / "test_passive_profile",
            runs_folder,
            workers=WORKERS,
            stop=stop,
        )
    assert not runs_folder.exists()


@pytest.mark.usefixtures("uninverted")
def test_the_settings_the_workflow_leaves_are_the_processings(lines: Lines, tmp_path: Path) -> None:
    runs_folder = _runs_folder(tmp_path)
    processing = preset(ProcessingMode.ACTIVE)
    run = run_line(
        processing.replace(windowing=processing.windowing.replace(receiver_step=2)),
        lines["active"][2],
        runs_folder,
        workers=WORKERS,
    )
    manifest = _manifest(runs_folder / run.run_id)
    assert manifest.processing.windowing.receiver_step == 2
    window_receiver_count = manifest.processing.windowing.receiver_count
    assert manifest.position_count == len(range(0, RECEIVER_COUNT - window_receiver_count + 1, 2))


def test_a_passive_window_takes_its_own_selection_and_band_from_its_trial(tmp_path: Path) -> None:
    # Two windows of the trial at the line's length: the first's segments (their f-k ratios) and
    # its stack (its usable band) saved there; the second's nothing: the preset's, no own steps.
    processing = preset(ProcessingMode.PASSIVE)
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

    steps, choices = own_steps(processing, [measured, unmeasured], tmp_path, trial)

    own = steps[window_folder(measured.xmid_m)]
    assert set(steps) == {window_folder(measured.xmid_m)}
    selection, imaging = own.first(SelectionFK), own.first(DispersionPhaseShift)
    assert selection is not None and imaging is not None
    assert selection.threshold == pytest.approx(0.35)
    assert (imaging.min_frequency_hz, imaging.max_frequency_hz) == pytest.approx((6.0, 30.0))
    settings = [choice.setting for choice in choices[window_folder(measured.xmid_m)]]
    assert settings == ["selection.threshold", "band.min_frequency_hz", "band.max_frequency_hz"]
    left = choices[window_folder(unmeasured.xmid_m)]
    assert left[0].why == "its segments' f-k ratios are not known: the preset's"

"""A line's run end to end: its records, its length, each window's shot range, the images and
each window's mode 0, in a run folder PAC's pages open, the workflow's choices in workflow.json."""

import shutil
from pathlib import Path

import pytest
from obspy import read
from sigpipe.algorithms.dispersion.sections import pseudo_section
from sigpipe.applications.line.folder import IMAGE_FILE, window_folders, xmid_of
from sigpipe.applications.line.manifest import RunManifest
from sigpipe.applications.line.picking import PseudoSections, load_curves
from sigpipe.applications.line.processing import LineError
from sigpipe.applications.line.products import load_product
from sigpipe.objects.acquisition.profile import ProcessingMode, Profile
from sigpipe.pipelines.steps.dispersion import DispersionPhaseShift
from sigpipe.pipelines.steps.records import SliceSegments
from sigpipe.running.tasks import Stopped
from synthlines.config import Receivers
from synthlines.dataio.run import write_run
from synthlines.lines import Line, make_line
from workflow_lines import FILES, RECEIVER_COUNT, WORKERS

from paco.presets import preset
from paco.workflow import run as running
from paco.workflow.record import read_record
from paco.workflow.run import run_line

Lines = dict[str, tuple[Line, Profile, Path]]


def _runs_folder(tmp_path: Path) -> Path:
    """Where the line's runs are made in `tmp_path`: an output folder's, the profile's."""
    return tmp_path / "output" / "line"


def _manifest(folder: Path) -> RunManifest:
    return RunManifest.model_validate_json((folder / "run.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("mode", ["active", "passive-active", "passive"])
def test_a_line_runs_end_to_end(lines: Lines, mode: str, tmp_path: Path) -> None:
    runs_folder = _runs_folder(tmp_path)
    run = run_line(preset(ProcessingMode(mode)), lines[mode][2], runs_folder, workers=WORKERS)
    folder = runs_folder / run.run_id
    assert read_record(folder) == run
    manifest = _manifest(folder)
    chosen = next(choice for choice in run.line if choice.setting == "windowing.receiver_count")
    assert manifest.processing.windowing.receiver_count == int(chosen.value)
    assert all((folder / record.folder).is_dir() for record in manifest.records)
    imaged = [window for window in manifest.windows if window.status == "succeeded"]
    assert imaged and all((folder / window.folder / IMAGE_FILE).exists() for window in imaged)
    assert any(load_curves(folder / window.folder) for window in imaged)
    assert set(run.windows) == {window.folder for window in manifest.windows}
    for window in manifest.windows:
        settings = [choice.setting for choice in run.windows[window.folder]]
        assert settings == (
            ["rayleigh_0"]
            if mode == "passive"
            else ["windowing.min_distance_m", "windowing.max_distance_m", "rayleigh_0"]
        )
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


def test_a_failing_record_is_recorded_and_left_out(lines: Lines, tmp_path: Path) -> None:
    profile_folder = tmp_path / "input" / "line"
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


def test_a_stopped_run_leaves_nothing(
    lines: Lines, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runs_folder = _runs_folder(tmp_path)

    def stopped(*_: object) -> None:
        raise Stopped()

    monkeypatch.setattr(running, "pick_mode_0", stopped)
    with pytest.raises(Stopped):
        run_line(preset(ProcessingMode.ACTIVE), lines["active"][2], runs_folder, workers=WORKERS)
    assert list(runs_folder.iterdir()) == []


def test_a_line_too_short_for_a_window_is_refused_before_its_run(tmp_path: Path) -> None:
    profile_folder = tmp_path / "input" / "line"
    write_run(
        make_line(FILES["active"].replace(receivers=Receivers(count=4, spacing=4.0))),
        profile_folder,
    )
    runs_folder = _runs_folder(tmp_path)
    with pytest.raises(LineError, match="4 receivers"):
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


def test_a_passive_lines_segments_are_the_workflows_choice_too(
    lines: Lines, tmp_path: Path
) -> None:
    runs_folder = _runs_folder(tmp_path)
    processing = preset(ProcessingMode.PASSIVE)
    steps = tuple(
        step.replace(segment_duration_s=2.0) if isinstance(step, SliceSegments) else step
        for step in processing.windows.steps
    )
    with pytest.raises(ValueError, match=r"SliceSegments\.segment_duration_s"):
        run_line(
            processing.replace(windows=processing.windows.replace(steps=steps)),
            lines["passive"][2],
            runs_folder,
            workers=WORKERS,
        )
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

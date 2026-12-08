"""A line's run end to end: its records, its length, each window's shot range, the images and
each window's mode 0, in a run folder PAC's pages open, the workflow's choices in workflow.json."""

import shutil
from pathlib import Path

import pytest
from obspy import read
from sigpipe.algorithms.tasks import Stopped
from sigpipe.base.workspace import Folders
from sigpipe.dataio.dispersion.picks import PseudoSections, load_curves
from sigpipe.dataio.run.products import load_product
from sigpipe.objects.dispersion import pseudo_section
from sigpipe.objects.profile import ProcessingMode, Profile
from sigpipe.pipelines.line.folder import IMAGE_FILE, window_folders, xmid_of
from sigpipe.pipelines.line.manifest import RunManifest
from sigpipe.pipelines.line.processing import LineError, preset
from sigpipe.pipelines.steps.imaging import DispersionPhaseShift
from sigpipe.pipelines.steps.processing import SliceSegments
from synthlines.config import Receivers
from synthlines.dataio.run import write_run
from synthlines.lines import Line, make_line
from workflow_lines import FILES, RECEIVERS, WORKERS

from paco.workflow import run as running
from paco.workflow.record import read_record
from paco.workflow.run import run_line

Lines = dict[str, tuple[Line, Profile, Folders]]


def _output(folders: Folders, tmp_path: Path) -> Folders:
    """The line's input, its runs written in `tmp_path`."""
    return Folders(input_dir=folders.input_dir, output_dir=tmp_path / "output", workers=WORKERS)


def _manifest(folder: Path) -> RunManifest:
    return RunManifest.model_validate_json((folder / "run.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("mode", ["active", "passive-active", "passive"])
def test_a_line_runs_end_to_end(lines: Lines, mode: str, tmp_path: Path) -> None:
    workspace = _output(lines[mode][2], tmp_path)
    run = run_line("line", preset(ProcessingMode(mode)), workspace)
    folder = workspace.output_dir / "line" / run.run_id
    assert read_record(folder) == run
    manifest = _manifest(folder)
    length = next(choice for choice in run.line if choice.setting == "windowing.length")
    assert manifest.processing.windowing.length == int(length.value)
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
            else ["windowing.min_distance", "windowing.max_distance", "rayleigh_0"]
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
    folders = lines["active"][2]
    shutil.copytree(folders.input_dir, tmp_path / "input")
    workspace = Folders(input_dir=tmp_path / "input", output_dir=tmp_path / "output", workers=2)
    path = workspace.input_dir / "line" / "3.mseed"
    stream = read(path)
    stream[5].data = stream[5].data[:10]  # one trace cut short: the record is not read whole
    stream.write(path, format="MSEED")
    run = run_line("line", preset(ProcessingMode.ACTIVE), workspace)
    (failure,) = [failure for failure in run.failures if failure.where == "3.mseed"]
    assert failure.error.startswith("ValueError")
    manifest = _manifest(workspace.output_dir / "line" / run.run_id)
    assert manifest.exclusions.records == ("3.mseed",)
    assert any(window.status == "succeeded" for window in manifest.windows)


def test_a_stopped_run_leaves_nothing(
    lines: Lines, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    workspace = _output(lines["active"][2], tmp_path)

    def stopped(*_: object) -> None:
        raise Stopped()

    monkeypatch.setattr(running, "pick_mode_0", stopped)
    with pytest.raises(Stopped):
        run_line("line", preset(ProcessingMode.ACTIVE), workspace)
    assert list((workspace.output_dir / "line").iterdir()) == []


def test_a_line_too_short_for_a_window_is_refused_before_its_run(tmp_path: Path) -> None:
    write_run(
        make_line(FILES["active"].replace(receivers=Receivers(count=4, spacing=4.0))),
        tmp_path / "input" / "line",
    )
    workspace = Folders(input_dir=tmp_path / "input", output_dir=tmp_path / "output", workers=2)
    with pytest.raises(LineError, match="4 receivers"):
        run_line("line", preset(ProcessingMode.ACTIVE), workspace)
    assert not (workspace.output_dir / "line").exists()


def test_the_settings_the_workflow_chooses_are_refused_in_the_processing(
    lines: Lines, tmp_path: Path
) -> None:
    workspace = _output(lines["active"][2], tmp_path)
    processing = preset(ProcessingMode.ACTIVE)
    longer = processing.replace(windowing=processing.windowing.replace(length=13))
    with pytest.raises(ValueError, match=r"windowing\.length"):
        run_line("line", longer, workspace)
    assert not (workspace.output_dir / "line").exists()


def test_a_passive_lines_segments_are_the_workflows_choice_too(
    lines: Lines, tmp_path: Path
) -> None:
    workspace = _output(lines["passive"][2], tmp_path)
    processing = preset(ProcessingMode.PASSIVE)
    steps = tuple(
        step.replace(segment_duration=2.0) if isinstance(step, SliceSegments) else step
        for step in processing.windows.steps
    )
    with pytest.raises(ValueError, match=r"SliceSegments\.segment_duration"):
        run_line(
            "line", processing.replace(windows=processing.windows.replace(steps=steps)), workspace
        )
    assert not (workspace.output_dir / "line").exists()


def test_a_processing_imaging_other_waves_than_the_workflow_picks_is_refused(
    lines: Lines, tmp_path: Path
) -> None:
    workspace = _output(lines["active"][2], tmp_path)
    processing = preset(ProcessingMode.ACTIVE)
    steps = tuple(
        step.replace(wave_type="love") if isinstance(step, DispersionPhaseShift) else step
        for step in processing.windows.steps
    )
    with pytest.raises(ValueError, match=r"DispersionPhaseShift\.wave_type .*\(rayleigh\)"):
        run_line(
            "line", processing.replace(windows=processing.windows.replace(steps=steps)), workspace
        )
    assert not (workspace.output_dir / "line").exists()


def test_the_settings_the_workflow_leaves_are_the_processings(lines: Lines, tmp_path: Path) -> None:
    workspace = _output(lines["active"][2], tmp_path)
    processing = preset(ProcessingMode.ACTIVE)
    run = run_line(
        "line", processing.replace(windowing=processing.windowing.replace(step=2)), workspace
    )
    manifest = _manifest(workspace.output_dir / "line" / run.run_id)
    assert manifest.processing.windowing.step == 2
    length = manifest.processing.windowing.length
    assert manifest.position_count == len(range(0, RECEIVERS - length + 1, 2))

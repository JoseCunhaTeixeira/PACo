"""PACo's presets: the processing its workflow starts a line from in each mode; a window's stacks,
one a geometry, imaged into one image."""

from pathlib import Path

import numpy as np
import pytest
from sigpipe.algorithms.acquisition.windowing import build_windows
from sigpipe.applications.line.folder import IMAGE_FILE, load_image
from sigpipe.applications.line.manifest import WindowOutcome
from sigpipe.applications.line.processing import LineProcessing
from sigpipe.applications.line.runner import preprocess_records, process_windows
from sigpipe.io.profile_folder import read_profile
from sigpipe.objects.acquisition.profile import ProcessingMode
from sigpipe.objects.acquisition.window import Exclusions
from sigpipe.pipelines.steps.dispersion import StackImagesLinear
from stored_lines import ACTIVE

from paco.presets import preset

# The cores a window run takes.
WORKERS = 2


@pytest.mark.parametrize("mode", list(ProcessingMode))
def test_each_preset_reads_as_its_mode(mode: ProcessingMode) -> None:
    processing = preset(mode)

    assert processing.mode == mode and processing.windows.steps
    # Each record as recorded, detrended, saved for its windows and drawn: neither muted nor
    # filtered until a line asks.
    steps = [step.step for step in processing.records.steps]
    assert steps == ["DetrendConstant", "DetrendLinear", "Save", "Plot"]


def _window_outcome(
    processing: LineProcessing,
    profile_folder: Path,
    run_folder: Path,
    window_index: int,
    exclusions: Exclusions | None = None,
) -> WindowOutcome:
    """The outcome of the line's window `window_index` (as `processing` builds them) run by
    `processing` into `run_folder`, its records preprocessed there, `exclusions` left out."""
    run_folder.mkdir(exist_ok=True)
    profile = read_profile(profile_folder)
    records = preprocess_records(processing, profile, profile_folder, run_folder, WORKERS)
    window = build_windows(profile, processing.windowing)[window_index]
    (outcome,) = process_windows(
        processing, profile, [window], records, run_folder, WORKERS, exclusions=exclusions
    )
    return outcome


def _windows_run(
    processing: LineProcessing,
    profile_folder: Path,
    run_folder: Path,
    window_index: int,
    exclusions: Exclusions | None = None,
) -> Path:
    """The folder of the line's window `window_index` run as _window_outcome runs it, which
    succeeded."""
    outcome = _window_outcome(processing, profile_folder, run_folder, window_index, exclusions)
    assert outcome.status == "succeeded", outcome.error
    return run_folder / outcome.folder


def _images(folder: Path) -> list[str]:
    return sorted(path.name for path in folder.glob("DispersionImage_*.hdf5"))


def test_an_uneven_passive_active_window_saves_one_image(tmp_path: Path) -> None:
    # The stored line (24 receivers 2 m apart, shots at -20, 12, 24, 36 and 56 m), its receiver at
    # 2 m left out of every shot: the first window's receivers stand at 0, 4, 6 and 8 m, so 0, 4, 6
    # and 8 m from its first receiver, where the shot before it is correlated, and 0, 2, 4 and 8 m
    # from its last, where the shots past it are.
    processing = preset(ProcessingMode.PASSIVE_ACTIVE)
    names = [record.name for record in read_profile(ACTIVE).records]
    excluded = Exclusions(traces=dict.fromkeys(names, (1,)))

    folder = _windows_run(processing, ACTIVE, tmp_path, 0, excluded)

    # A stack a geometry, the two stacks' images stacked into one.
    stacks = sorted(path.name for path in folder.glob("Stream_*.hdf5"))
    assert stacks == ["Stream_0000.hdf5", "Stream_0001.hdf5"]
    assert _images(folder) == [IMAGE_FILE]


def test_an_uneven_passive_window_is_refused_by_the_fk_selection_saying_what_to_do(
    test_records_dir: Path, tmp_path: Path
) -> None:
    # The passive test profile, its second receiver left out of every record: the first window's
    # receivers unevenly spaced, where the f-k selection needs them even. Its window fails, the
    # error saying what to do.
    profile_folder = test_records_dir / "test_passive_profile"
    names = [record.name for record in read_profile(profile_folder).records]
    excluded = Exclusions(traces=dict.fromkeys(names, (1,)))

    outcome = _window_outcome(preset(ProcessingMode.PASSIVE), profile_folder, tmp_path, 0, excluded)

    assert outcome.status == "failed" and outcome.error is not None
    assert "the f-k selection needs evenly spaced receivers" in outcome.error
    assert "include the trace again, or select the segments otherwise" in outcome.error


@pytest.mark.parametrize("mode", [ProcessingMode.PASSIVE_ACTIVE, ProcessingMode.PASSIVE])
def test_an_even_windows_image_is_its_one_stacks_as_it_was(
    mode: ProcessingMode, request: pytest.FixtureRequest, tmp_path: Path
) -> None:
    # A window of one geometry (the sixth: no receiver left out): its one stack's image, as the
    # presets made it before they stacked a window's images.
    profile_folder = (
        ACTIVE
        if mode == ProcessingMode.PASSIVE_ACTIVE
        else request.getfixturevalue("test_records_dir") / "test_passive_profile"
    )
    processing = preset(mode)
    steps = processing.windows.steps
    before = processing.replace(
        windows=processing.windows.replace(
            steps=tuple(step for step in steps if not isinstance(step, StackImagesLinear))
        )
    )

    now = _windows_run(processing, profile_folder, tmp_path / "now", 5)
    was = _windows_run(before, profile_folder, tmp_path / "was", 5)

    assert _images(now) == _images(was) == [IMAGE_FILE]
    # Exact by construction: one image stacked is that image.
    np.testing.assert_array_equal(load_image(now).energies, load_image(was).energies)

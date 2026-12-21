"""Windows imaged into a folder of their own (image_windows), as the assistant's sets image them:
the folder made afresh, every window imaged on its own steps, its grid raised only where its
ridge asks it."""

from pathlib import Path

import pytest
from assistant_profiles import WORKERS, Profiles
from sigpipe.algorithms.acquisition.windowing import build_windows
from sigpipe.applications.profile.folder import IMAGE_FILE, RECORDS_FOLDER, load_image
from sigpipe.applications.profile.processing import ProcessingMode
from sigpipe.applications.profile.runner import preprocess_records
from sigpipe.objects.measures.report import ImageReport, report_path
from sigpipe.pipelines.steps.dispersion import DispersionPhaseShift

from paco.assistant.imaging import image_windows
from paco.assistant.profile import grid_asked
from paco.assistant.settings import applied
from paco.presets import preset


def test_windows_are_imaged_afresh_into_their_folder(profiles: Profiles, tmp_path: Path) -> None:
    _, profile, profile_folder = profiles["active"]
    processing = applied(preset(ProcessingMode.ACTIVE), {"windowing.receiver_count": 9})
    run_folder = tmp_path / "run"
    records = preprocess_records(processing, profile, profile_folder, run_folder, WORKERS)
    windows = build_windows(profile, processing.windowing)[:3]
    folder = tmp_path / "images"
    (folder / "stale").mkdir(parents=True)

    imaged, outcomes = image_windows(
        processing, profile, windows, records, run_folder / RECORDS_FOLDER, folder, WORKERS
    )

    assert not (folder / "stale").exists()
    assert [outcome.status for outcome in outcomes] == ["succeeded"] * len(windows)
    for outcome in outcomes:
        image = load_image(folder / outcome.folder)
        own = imaged.steps_of_window(outcome.folder).first(DispersionPhaseShift)
        assert own is not None
        assert image.velocities_m_per_s.max() == pytest.approx(own.max_velocity_m_per_s)
        if outcome.folder not in imaged.window_steps:
            report = ImageReport.load(report_path(folder / outcome.folder / IMAGE_FILE))
            assert grid_asked(image, report) == {}

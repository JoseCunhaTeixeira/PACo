"""A profile's run with a given processing (run_chosen), as the assistant computes the profile once
the user chose its settings: its records preprocessed and cleaned by G1's rule, the usual rules
applied (the windows' farthest shot at the profile's reach, the images' band within the records'
usable band, the profile's trigger with a mute), every window imaged, its velocity grid raised where
its ridge peaks on the grid's edge, every window picked; in a run folder PAC's pages open, no
inversion and no workflow.json."""

import shutil
import threading
from collections.abc import Callable
from pathlib import Path

import pytest
from assistant_profiles import WORKERS, Profiles
from obspy import read
from sigpipe.applications.profile.folder import (
    ERROR_LOG_FILE,
    IMAGE_FILE,
    being_computed,
    load_image,
)
from sigpipe.applications.profile.inversion import RESULT_FILE
from sigpipe.applications.profile.manifest import RecordOutcome, RunManifest, WindowOutcome
from sigpipe.applications.profile.measuring import measured_reach_m, record_reports
from sigpipe.applications.profile.picking import CURVES_FILE
from sigpipe.applications.profile.processing import ProcessingMode, ProfileProcessing
from sigpipe.applications.profile.runner import RunFailed, process_windows
from sigpipe.io.profile_folder import read_profile
from sigpipe.objects.acquisition.profile import Profile
from sigpipe.objects.acquisition.window import Exclusions, Window
from sigpipe.objects.measures.report import ImageReport, report_path
from sigpipe.pipelines.steps.dispersion import DispersionPhaseShift
from sigpipe.pipelines.steps.records import Mute, Shift
from sigpipe.running.tasks import Stopped
from stored_profiles import short_profile

from paco.assistant import cleaning, profile_run
from paco.assistant.profile import cap_band, grid_asked
from paco.assistant.profile_run import PACKAGES, run_chosen
from paco.assistant.settings import applied
from paco.presets import preset

# A run test of another setting gives the window length too.
LENGTH = {"windowing.receiver_count": 9}


def _runs_folder(tmp_path: Path) -> Path:
    """Where the profile's runs are made in `tmp_path`: a processing folder's, the profile's."""
    return tmp_path / "processing" / "profile"


def _manifest(folder: Path) -> RunManifest:
    return RunManifest.load(folder / "run.json")


def _active(settings: dict[str, object] | None = None) -> ProfileProcessing:
    """The active preset at LENGTH's window length, with `settings`."""
    return applied(preset(ProcessingMode.ACTIVE), {**LENGTH, **(settings or {})})


def test_the_profile_run_keeps_the_usual_rules(profiles: Profiles, tmp_path: Path) -> None:
    profile_folder = profiles["active"][2]
    run_folder = run_chosen(
        preset(ProcessingMode.ACTIVE),
        read_profile(profile_folder),
        profile_folder,
        _runs_folder(tmp_path),
        workers=WORKERS,
    )
    manifest = _manifest(run_folder)
    assert manifest.ended == "completed" and not being_computed(run_folder)
    assert set(PACKAGES) <= manifest.versions.keys()
    processing = manifest.processing
    # The windows' farthest shot the preset's: the profile's records hold their SNR at every
    # receiver, so it has no reach (test_the_profile_s_reach_is_its_farthest_shot).
    reports = record_reports(run_folder, manifest.records)
    assert measured_reach_m(reports) is None
    assert processing.windowing == preset(ProcessingMode.ACTIVE).windowing
    # The images' band within the records' median usable band, never widened.
    imaging = processing.windows.first(DispersionPhaseShift)
    ours = preset(ProcessingMode.ACTIVE).windows.first(DispersionPhaseShift)
    assert imaging is not None and ours is not None
    kept = [
        report.usable_band_hz
        for name, report in reports.items()
        if name not in manifest.exclusions.records
    ]
    settings, _ = cap_band(ours, kept, read_profile(profile_folder).nyquist_frequency_hz)
    assert imaging.min_frequency_hz == pytest.approx(
        settings.get("DispersionPhaseShift.min_frequency_hz", ours.min_frequency_hz)
    )
    assert imaging.max_frequency_hz == pytest.approx(
        settings.get("DispersionPhaseShift.max_frequency_hz", ours.max_frequency_hz)
    )
    # Every window imaged on its own steps: those whose ridge peaked on the grid's edge imaged
    # again with the grid they asked, the others asking none.
    windows = [window for window in manifest.windows if window.status == "succeeded"]
    assert windows
    for window in windows:
        folder = run_folder / window.folder
        image = load_image(folder)
        own = processing.steps_of_window(window.folder).first(DispersionPhaseShift)
        assert own is not None
        assert image.velocities_m_per_s.max() == pytest.approx(own.max_velocity_m_per_s)
        if window.folder not in processing.window_steps:
            report = ImageReport.load(report_path(folder / IMAGE_FILE))
            assert grid_asked(image, report) == {}
        # Every window picked, nothing inverted.
        assert (folder / CURVES_FILE).exists() and not (folder / RESULT_FILE).exists()
    assert not (run_folder / "workflow.json").exists()


def test_the_profile_s_reach_is_its_farthest_shot(
    profiles: Profiles, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def reaching(*_: object) -> float:
        return 30.0

    monkeypatch.setattr(cleaning, "measured_reach_m", reaching)  # stood in for: 30 m
    profile_folder = profiles["active"][2]
    run_folder = run_chosen(
        _active(),
        read_profile(profile_folder),
        profile_folder,
        _runs_folder(tmp_path),
        workers=WORKERS,
        given=LENGTH,
    )

    assert _manifest(run_folder).processing.windowing.max_distance_m == pytest.approx(30.0)


def test_given_settings_are_left_to_the_user(
    profiles: Profiles, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The user's 4 Hz and their farthest shot, never moved by the usual rules: not to the profile's
    # reach (stood in for: 30 m).
    def reaching(*_: object) -> float:
        return 30.0

    monkeypatch.setattr(cleaning, "measured_reach_m", reaching)
    profile_folder = profiles["active"][2]
    run_folder = run_chosen(
        _active({"DispersionPhaseShift.min_frequency_hz": 4.0, "windowing.max_distance_m": 40.5}),
        read_profile(profile_folder),
        profile_folder,
        _runs_folder(tmp_path),
        workers=WORKERS,
        given=("DispersionPhaseShift.min_frequency_hz", "windowing.max_distance_m"),
    )
    processing = _manifest(run_folder).processing
    imaging = processing.windows.first(DispersionPhaseShift)
    assert imaging is not None and imaging.min_frequency_hz == pytest.approx(4.0)
    assert processing.windowing.max_distance_m == pytest.approx(40.5)


def test_a_mute_runs_with_the_profile_s_trigger(profiles: Profiles, tmp_path: Path) -> None:
    # The trigger is the muting's: a Shift goes with a mute (the profile's trigger, or each record's
    # own where its first breaks are on time); a user's Shift stays as given.
    profile_folder = profiles["active"][2]
    muted = _active({"Mute.max_velocity_m_per_s": 1_500.0})
    run_folder = run_chosen(
        muted, read_profile(profile_folder), profile_folder, _runs_folder(tmp_path),
        workers=WORKERS,
    )  # fmt: skip
    records = _manifest(run_folder).processing.records
    assert records.first(Mute) is not None and records.first(Shift) is not None
    given = run_chosen(
        applied(muted, {"Shift.trigger_time_s": 0.002}),
        read_profile(profile_folder),
        profile_folder,
        _runs_folder(tmp_path),
        workers=WORKERS,
    )
    shifts = [step for step in _manifest(given).processing.records.steps if isinstance(step, Shift)]
    assert shifts == [Shift(trigger_time_s=0.002)]


def test_a_runs_manifest_grows_as_its_windows_finish_ended_none_until_it_ends(
    profiles: Profiles, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[tuple[RunManifest, bool]] = []  # its manifest as read, whether being computed

    def read_in(run_folder: Path) -> None:
        seen.append((_manifest(run_folder), being_computed(run_folder)))

    def read_as_they_finish(
        processing: ProfileProcessing,
        profile: Profile,
        windows: list[Window],
        records: tuple[RecordOutcome, ...],
        run_folder: Path,
        workers: int,
        *,
        on_window_finished: Callable[[WindowOutcome], None] | None = None,
        exclusions: Exclusions | None = None,
        stop: threading.Event | None = None,
        **_: object,
    ) -> tuple[WindowOutcome, ...]:
        # The profile's windows, its manifest read as they start, then as each finishes.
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

    monkeypatch.setattr(profile_run, "process_windows", read_as_they_finish)
    profile_folder = profiles["active"][2]
    run_folder = run_chosen(
        _active(), read_profile(profile_folder), profile_folder, _runs_folder(tmp_path),
        workers=WORKERS,
    )  # fmt: skip
    manifest = _manifest(run_folder)
    window_count = len(manifest.windows)
    counts = [len(one.windows) for one, _ in seen]
    assert counts[: window_count + 1] == list(range(window_count + 1))
    names = [record.name for record in manifest.records]
    assert all([record.name for record in one.records] == names for one, _ in seen)
    assert all(one.ended is None and one.finished_at is None and computed for one, computed in seen)
    assert manifest.ended == "completed" and manifest.finished_at is not None


def test_a_failing_record_is_left_out(profiles: Profiles, tmp_path: Path) -> None:
    profile_folder = tmp_path / "records" / "profile"
    shutil.copytree(profiles["active"][2], profile_folder)
    path = profile_folder / "3.mseed"
    stream = read(path)
    stream[5].data = stream[5].data[:10]  # one trace cut short: the record is not read whole
    stream.write(path, format="MSEED")
    run_folder = run_chosen(
        _active(), read_profile(profile_folder), profile_folder, _runs_folder(tmp_path),
        workers=WORKERS,
    )  # fmt: skip
    manifest = _manifest(run_folder)
    (failed,) = [record for record in manifest.records if record.name == "3.mseed"]
    assert failed.status == "failed" and (failed.error or "").startswith("ValueError")
    assert "3.mseed" in manifest.exclusions.records
    assert any(window.status == "succeeded" for window in manifest.windows)


def test_a_run_failing_after_its_first_window_keeps_it_and_says_it_failed(
    profiles: Profiles, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    computed: list[bool] = []

    def first_then_fail(
        processing: ProfileProcessing,
        profile: Profile,
        windows: list[Window],
        records: tuple[RecordOutcome, ...],
        run_folder: Path,
        workers: int,
        *,
        on_window_finished: Callable[[WindowOutcome], None] | None = None,
        exclusions: Exclusions | None = None,
        stop: threading.Event | None = None,
        **_: object,
    ) -> tuple[WindowOutcome, ...]:
        # The profile's windows' loop failing itself once its first window finished.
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

    monkeypatch.setattr(profile_run, "process_windows", first_then_fail)
    runs_folder = _runs_folder(tmp_path)
    profile_folder = profiles["active"][2]
    with pytest.raises(RuntimeError, match="the loop broke"):
        run_chosen(
            _active(), read_profile(profile_folder), profile_folder, runs_folder,
            workers=WORKERS,
        )  # fmt: skip
    (folder,) = runs_folder.iterdir()
    manifest = _manifest(folder)
    assert (manifest.ended, manifest.error) == ("failed", "RuntimeError: the loop broke")
    (window,) = manifest.windows
    assert window.status == "succeeded" and (folder / window.folder / IMAGE_FILE).exists()
    assert "the loop broke" in (folder / ERROR_LOG_FILE).read_text(encoding="utf-8")
    assert computed == [True] and not being_computed(folder)


def test_a_run_stopped_after_its_windows_keeps_them_and_says_so(
    profiles: Profiles, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    stages: list[str] = []

    def stopped(*_: object, **__: object) -> None:
        raise Stopped()

    monkeypatch.setattr(profile_run, "each_window", stopped)
    runs_folder = _runs_folder(tmp_path)
    profile_folder = profiles["active"][2]
    with pytest.raises(Stopped) as raised:
        run_chosen(
            _active(), read_profile(profile_folder), profile_folder, runs_folder,
            workers=WORKERS, on_progress=stages.append,
        )  # fmt: skip
    (folder,) = runs_folder.iterdir()
    manifest = _manifest(folder)
    assert manifest.ended == "stopped" and manifest.error is None
    assert isinstance(raised.value.kept, RunManifest) and raised.value.kept.run_id == folder.name
    assert any(window.status == "succeeded" for window in manifest.windows)
    told = list(dict.fromkeys(stage.partition(":")[0] for stage in stages))
    assert told == [
        "preprocessing the records",
        "making the dispersion images",
        "auto-picking mode 0 on every window",
    ]


def test_a_run_stopped_before_its_windows_leaves_nothing(
    profiles: Profiles, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runs_folder = _runs_folder(tmp_path)

    def stopped(*_: object, **__: object) -> None:
        raise Stopped()

    monkeypatch.setattr(profile_run, "process_windows", stopped)
    profile_folder = profiles["active"][2]
    with pytest.raises(Stopped):
        run_chosen(
            _active(), read_profile(profile_folder), profile_folder, runs_folder,
            workers=WORKERS,
        )  # fmt: skip
    assert list(runs_folder.iterdir()) == []


@pytest.mark.parametrize("stage", ["prepare_records", "process_windows"])
def test_a_run_failing_before_its_windows_leaves_nothing(
    profiles: Profiles, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stage: str
) -> None:
    # As sigpipe's profile runner: failed in the records' stage, or as its windows' loop starts.
    runs_folder = _runs_folder(tmp_path)

    def failing(*_: object, **__: object) -> None:
        raise OSError("No space left on device")

    monkeypatch.setattr(profile_run, stage, failing)
    profile_folder = profiles["active"][2]
    with pytest.raises(OSError, match="No space left on device"):
        run_chosen(
            _active(), read_profile(profile_folder), profile_folder, runs_folder,
            workers=WORKERS,
        )  # fmt: skip
    assert list(runs_folder.iterdir()) == []


def test_a_profile_too_short_for_a_window_is_refused_before_its_run(
    modeled_profiles: dict[str, Path], tmp_path: Path
) -> None:
    profile_folder = tmp_path / "records" / "profile"
    short_profile(modeled_profiles["active"], profile_folder, 2)
    runs_folder = _runs_folder(tmp_path)
    with pytest.raises(ValueError, match="2 receivers"):
        run_chosen(
            _active(), read_profile(profile_folder), profile_folder, runs_folder,
            workers=WORKERS,
        )  # fmt: skip
    assert not runs_folder.exists()


def test_records_kept_though_left_out_are_in_the_run_s_windows(
    profiles: Profiles, tmp_path: Path
) -> None:
    profile_folder = profiles["active"][2]
    profile = read_profile(profile_folder)
    cleaned = _manifest(
        run_chosen(_active(), profile, profile_folder, _runs_folder(tmp_path), workers=WORKERS)
    )
    # The stored profile's cleaning leaves out some of its shots.
    kept = cleaned.exclusions.records[:1]
    assert kept

    run_folder = run_chosen(
        _active(), profile, profile_folder, _runs_folder(tmp_path), workers=WORKERS,
        kept_records=kept,
    )  # fmt: skip

    excluded = _manifest(run_folder).exclusions.records
    assert excluded == tuple(name for name in cleaned.exclusions.records if name not in kept)

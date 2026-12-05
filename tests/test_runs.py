import re
import secrets
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta, tzinfo
from pathlib import Path
from typing import Any

import pytest
from sigpipe.algorithms.presets import PresetError, make_preset, resolve_preset
from sigpipe.algorithms.windowing import build_windows
from sigpipe.base.profile import Profile
from sigpipe.base.window import MASWWindow
from sigpipe.dataio.profile import ProfileError, summarize
from sigpipe.dataio.run import RunError, RunManifest, WindowOutcome, find_run, load_manifest
from sigpipe.runs import processing, run_processing
from sigpipe.runs.caching import Cache

from paco.runs import PACKAGES, RunSummary, clear_image_cache, summarize_run
from paco.settings import Settings

# Four 24-receiver windows along the 96-receiver test lines.
SMALL_WINDOWS = {"masw": {"length": 24, "step": 24}}
# A dispersion band too narrow to hold a frequency step: PACo leaves that rule to sigpipe, whose
# phase shift fails in every window.
FAILING = {**SMALL_WINDOWS, "dispersion": {"fmin": 10.1, "fmax": 10.2}}

# Each final step's figure beside its data: the image's; a passive window's stacked
# correlations' and their spectra's.
WINDOW_FILES = {
    "active": {"window.json", "DispersionImage_0000.png", "DispersionImage_0000.hdf5"},
    "passive": {
        "window.json",
        "Stream_0000.hdf5",
        "Stream_0000.png",
        "Spectrum_0000.png",
        "Spectrum_0000.npz",
        # The fk selection, always on: each segment's score, drawn and saved.
        "Selection_0000.png",
        "Selection_0000.json",
        "DispersionImage_0000.png",
        "DispersionImage_0000.hdf5",
    },
}


@dataclass(frozen=True)
class Run:
    summary: RunSummary
    manifest: RunManifest
    folder: Path
    working_dir: Path  # where run_processing was called from
    progress: list[tuple[int, int]]


def _run(
    demo_input_dir: Path, root: Path, profile: str, preset: str, overrides: dict[str, Any]
) -> Run:
    settings = Settings(input_dir=demo_input_dir, output_dir=root / "outputs", workers=2)
    working_dir = root / "working_dir"
    working_dir.mkdir()
    progress: list[tuple[int, int]] = []

    with pytest.MonkeyPatch.context() as patch:
        patch.chdir(working_dir)
        summary = summarize_run(
            run_processing(
                profile,
                preset,
                overrides,
                settings,
                on_progress=lambda done, total: progress.append((done, total)),
                packages=PACKAGES,
            )
        )

    folder = settings.output_dir / summary.path
    manifest = RunManifest.model_validate_json((folder / "run.json").read_text(encoding="utf-8"))
    return Run(summary, manifest, folder, working_dir, progress)


# Real runs are the slow part: each one runs once and is shared by the tests below.


@pytest.fixture(scope="module")
def active_run(demo_input_dir: Path, tmp_path_factory: pytest.TempPathFactory) -> Run:
    root = tmp_path_factory.mktemp("active")
    return _run(demo_input_dir, root, "active_test_profile", "active", SMALL_WINDOWS)


@pytest.fixture(scope="module")
def passive_run(demo_input_dir: Path, tmp_path_factory: pytest.TempPathFactory) -> Run:
    root = tmp_path_factory.mktemp("passive")
    return _run(demo_input_dir, root, "passive_test_profile", "passive", SMALL_WINDOWS)


@pytest.fixture(scope="module")
def failing_run(demo_input_dir: Path, tmp_path_factory: pytest.TempPathFactory) -> Run:
    root = tmp_path_factory.mktemp("failing")
    return _run(demo_input_dir, root, "active_test_profile", "active", FAILING)


# ---------------------------------------------------------------- successful runs


@pytest.mark.slow
def test_summary_counts_the_windows(active_run: Run) -> None:
    summary = active_run.summary

    assert re.fullmatch(r"\d{8}-\d{6}-[0-9a-f]{4}", summary.run_id)
    assert summary.model_dump(exclude={"run_id", "duration_s"}) == {
        "profile": "active_test_profile",
        "preset": "active",
        "path": f"active_test_profile/{summary.run_id}",
        "n_windows": 4,
        "n_processed": 4,
        "n_failed": 0,
        "n_skipped": 0,
        "errors": (),
    }


@pytest.mark.slow
@pytest.mark.parametrize("kind", ["active", "passive"])
def test_run_folder_has_pacs_layout(request: pytest.FixtureRequest, kind: str) -> None:
    run: Run = request.getfixturevalue(f"{kind}_run")
    window_folders = {window.folder for window in run.manifest.windows}

    assert {path.name for path in run.folder.iterdir()} == {
        "run.json",
        "logs",
        "records",
        *window_folders,
    }
    for window in run.manifest.windows:
        assert window.folder == f"xmid_{window.xmid:.2f}"
        files = {path.name for path in (run.folder / window.folder).iterdir()}
        assert files == WINDOW_FILES[kind]


@pytest.mark.slow
def test_sigpipe_logs_stay_inside_the_run(active_run: Run) -> None:
    assert (active_run.folder / "logs").is_dir()
    assert list(active_run.working_dir.iterdir()) == []


@pytest.mark.slow
def test_manifest_records_what_the_run_used(active_run: Run, profiles: dict[str, Profile]) -> None:
    manifest = active_run.manifest
    profile = profiles["active_test_profile"]

    assert manifest.run_id == active_run.summary.run_id
    assert manifest.profile == summarize(profile)
    assert manifest.preset == resolve_preset(make_preset("active", SMALL_WINDOWS), profile)
    assert set(manifest.versions) == {"paco", "sigpipe"}
    assert manifest.started_at <= manifest.finished_at
    assert manifest.n_positions == 4

    xmids = [window.xmid for window in manifest.windows]
    assert xmids == sorted(xmids)
    for window in manifest.windows:
        assert window.status == "succeeded"
        assert window.error is None
        assert window.duration_s is not None and window.duration_s > 0


@pytest.mark.slow
def test_window_json_is_the_window_processed(active_run: Run, profiles: dict[str, Profile]) -> None:
    expected = build_windows(profiles["active_test_profile"], active_run.manifest.preset.masw)
    saved = [
        MASWWindow.model_validate_json(
            (active_run.folder / window.folder / "window.json").read_text(encoding="utf-8")
        )
        for window in active_run.manifest.windows
    ]

    assert saved == expected


@pytest.mark.slow
def test_progress_goes_from_zero_to_every_window(active_run: Run) -> None:
    assert active_run.progress == [(done, 4) for done in range(5)]


@pytest.mark.slow
@pytest.mark.parametrize("kind", ["active", "passive", "failing"])
def test_summary_stays_short(request: pytest.FixtureRequest, kind: str) -> None:
    # The summary is what the agent reads: it must stay far below the tool-output budget.
    run: Run = request.getfixturevalue(f"{kind}_run")

    assert len(run.summary.model_dump_json()) < 1_000


# ---------------------------------------------------------------- failing windows


@pytest.mark.slow
def test_failing_windows_do_not_stop_the_run(failing_run: Run) -> None:
    summary = failing_run.summary
    first_xmid = failing_run.manifest.windows[0].xmid

    assert (summary.n_windows, summary.n_processed, summary.n_failed) == (4, 0, 4)
    # Every window fails for the same reason, which is reported once.
    (error,) = summary.errors
    assert error.startswith(
        f"xmid {first_xmid:.2f}: ValueError: no frequencies found in the requested band"
    )


@pytest.mark.slow
def test_failed_windows_keep_their_traceback(failing_run: Run) -> None:
    for window in failing_run.manifest.windows:
        assert window.status == "failed"
        assert window.duration_s is None
        assert window.error is not None
        assert window.error.startswith("ValueError: no frequencies found")

        log = (failing_run.folder / window.folder / "error.log").read_text(encoding="utf-8")
        # The worker's own traceback, down to the sigpipe step that failed.
        assert "_RemoteTraceback" in log
        assert "phase_shift.py" in log


# ---------------------------------------------------------------- requests refused before any work


def test_no_valid_shot_is_refused_before_writing(demo_settings: Settings) -> None:
    overrides = {"masw": {"distance_min": 300, "distance_max": 360}}

    # 92 positions of 5 receivers along the 96.
    with pytest.raises(RunError, match=r"all 92 positions were skipped\. Widen masw\.distance_min"):
        run_processing("active_test_profile", "active", overrides, demo_settings)
    assert not demo_settings.output_dir.exists()


@pytest.mark.parametrize(
    ("profile", "preset", "overrides", "error", "message"),
    [
        ("nope", "active", {}, ProfileError, "Unknown profile 'nope'"),
        ("active_test_profile", "activ", {}, PresetError, "Unknown preset 'activ'"),
        ("passive_test_profile", "active", {}, PresetError, "does not fit passive profile"),
        (
            "active_test_profile",
            "active",
            {"masw": {"lenght": 24}},
            PresetError,
            r"masw\.lenght: unknown",
        ),
        (
            "active_test_profile",
            "active",
            {"masw": {"length": 97}},
            PresetError,
            r"masw\.length \(97 receivers\) must not exceed the 96 receivers",
        ),
    ],
)
def test_invalid_requests_are_refused_before_writing(
    demo_settings: Settings,
    profile: str,
    preset: str,
    overrides: dict[str, Any],
    error: type[Exception],
    message: str,
) -> None:
    with pytest.raises(error, match=message):
        run_processing(profile, preset, overrides, demo_settings)
    assert not demo_settings.output_dir.exists()


# ---------------------------------------------------------------- run IDs


class _FrozenClock:
    """Stands in for datetime in sigpipe.runs.processing: every call is the same second."""

    @staticmethod
    def now(tz: tzinfo | None = None) -> datetime:
        return datetime(2026, 9, 23, 10, 0, 0, tzinfo=tz)


@pytest.mark.slow
def test_run_ids_stay_unique_within_one_second(
    demo_settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The second run draws the first run's suffix again, then a new one.
    suffixes = iter(["abcd", "abcd", "ef01"])

    def token_hex(_nbytes: int) -> str:
        return next(suffixes)

    monkeypatch.setattr(processing, "datetime", _FrozenClock)
    monkeypatch.setattr(secrets, "token_hex", token_hex)
    # A single 3-receiver window, with a dispersion band that makes it fail: cheap to run.
    overrides = {"masw": {"length": 3, "step": 94}, "dispersion": {"fmin": 10.1, "fmax": 10.2}}

    first = run_processing("active_test_profile", "active", overrides, demo_settings)
    second = run_processing("active_test_profile", "active", overrides, demo_settings)

    assert (first.run_id, second.run_id) == ("20260923-100000-abcd", "20260923-100000-ef01")


# ---------------------------------------------------------------- the summary on its own


def test_summary_reports_a_few_distinct_errors(profiles: dict[str, Profile]) -> None:
    def failed(xmid: float, error: str) -> WindowOutcome:
        return WindowOutcome(xmid=xmid, folder=f"xmid_{xmid:.2f}", status="failed", error=error)

    long_error = "ValueError: " + "x" * 300
    started_at = datetime(2026, 9, 23, 10, 0, 0, tzinfo=UTC)
    manifest = RunManifest(
        run_id="20260923-100000-abcd",
        profile=summarize(profiles["active_test_profile"]),
        preset=make_preset("active"),
        versions={"paco": "1.0.0", "sigpipe": "1.0.0"},
        started_at=started_at,
        finished_at=started_at + timedelta(seconds=12.34),
        n_positions=10,
        windows=(
            WindowOutcome(xmid=0.5, folder="xmid_0.50", status="succeeded", duration_s=1.0),
            failed(1.0, "ValueError: a"),
            failed(2.0, "ValueError: a"),
            failed(3.0, "ValueError: b"),
            failed(4.0, long_error),
            failed(5.0, "TypeError: c"),
        ),
    )

    summary = summarize_run(manifest)

    assert (summary.n_windows, summary.n_processed, summary.n_failed) == (6, 1, 5)
    assert summary.n_skipped == 4
    assert summary.duration_s == 12.3
    # Distinct messages only, at most three, each cut to 200 characters.
    assert summary.errors == (
        "xmid 1.00: ValueError: a",
        "xmid 3.00: ValueError: b",
        f"xmid 4.00: {long_error[:200]}",
    )


# ---------------------------------------------------------------- finding runs


def _fake_run(settings: Settings, profile: str, run_id: str) -> Path:
    """A run folder with a run.json: all find_run looks for."""
    folder = settings.output_dir / profile / run_id
    folder.mkdir(parents=True)
    (folder / "run.json").write_text("{}", encoding="utf-8")
    return folder


def test_find_run_returns_the_run_folder(settings: Settings) -> None:
    folder = _fake_run(settings, "passive_test_profile", "20260923-100000-abcd")

    assert find_run("20260923-100000-abcd", settings) == folder


def test_an_unknown_run_lists_the_five_latest(settings: Settings) -> None:
    for second in range(7):
        profile = ("active_test_profile", "passive_test_profile")[second % 2]
        _fake_run(settings, profile, f"20260923-10000{second}-abcd")
    # An interrupted run: its folder has no run.json.
    (settings.output_dir / "active_test_profile" / "20260923-100009-abcd").mkdir()

    with pytest.raises(RunError) as error:
        find_run("20260923-100009-abcd", settings)

    assert str(error.value) == (
        "Unknown run '20260923-100009-abcd'. Latest runs: 20260923-100006-abcd (active_test_profile), "
        "20260923-100005-abcd (passive_test_profile), 20260923-100004-abcd (active_test_profile), "
        "20260923-100003-abcd (passive_test_profile), 20260923-100002-abcd (active_test_profile)."
    )


def test_an_unknown_run_without_any_run(settings: Settings) -> None:
    with pytest.raises(
        RunError, match=r"^Unknown run '20260923-100000-abcd'\. Latest runs: none\.$"
    ):
        find_run("20260923-100000-abcd", settings)


@pytest.mark.parametrize(
    "run_id",
    ["*", "2026*", "../passive_test_profile/20260923-100000-abcd", "20260923-100000-abcd/.."],
)
def test_only_run_ids_are_looked_up(settings: Settings, run_id: str) -> None:
    # A run exists, but a pattern or a path must not reach it, nor anything outside the outputs.
    _fake_run(settings, "passive_test_profile", "20260923-100000-abcd")

    with pytest.raises(RunError, match=r"^Unknown run"):
        find_run(run_id, settings)


@pytest.mark.slow
def test_load_manifest_reads_run_json(active_run: Run, demo_input_dir: Path) -> None:
    settings = Settings(input_dir=demo_input_dir, output_dir=active_run.folder.parents[1])

    assert load_manifest(active_run.summary.run_id, settings) == active_run.manifest


# ---------------------------------------------------------------- preprocessed records


@pytest.mark.slow
@pytest.mark.parametrize("kind", ["active", "passive"])
def test_every_record_is_preprocessed_once(
    request: pytest.FixtureRequest, profiles: dict[str, Profile], kind: str
) -> None:
    run: Run = request.getfixturevalue(f"{kind}_run")
    profile = profiles[f"{kind}_test_profile"]

    assert [record.name for record in run.manifest.records] == [
        record.path.name for record in profile.records
    ]
    for record in run.manifest.records:
        assert record.status == "succeeded"
        assert record.duration_s is not None
        assert record.folder == f"records/{Path(record.name).stem}"
        files = {path.name for path in (run.folder / record.folder).iterdir()}
        assert files == {"Stream_0000.hdf5", "Stream_0000.png"}


def test_a_record_that_fails_preprocessing_fails_its_windows(
    profiles: dict[str, Profile], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    profile = profiles["active_test_profile"]
    # load_profile reads every record, so a broken file never reaches a run: a record that
    # disappears between the two does. The shots off the line's two ends: every window stacks both.
    missing = profile.records[-1].model_copy(update={"path": profile.folder / "missing.dat"})
    broken = profile.model_copy(update={"records": (profile.records[0], missing)})
    preset = resolve_preset(make_preset("active", SMALL_WINDOWS), broken)
    windows = build_windows(broken, preset.masw)
    run_folder = tmp_path / "run"
    run_folder.mkdir()

    records = processing.preprocess_records(preset, broken, run_folder, workers=2)
    outcomes = processing.process_windows(preset, windows, records, run_folder, workers=2)

    assert [(record.name, record.status) for record in records] == [
        ("101.dat", "succeeded"),
        ("missing.dat", "failed"),
    ]
    assert records[1].error is not None
    assert (run_folder / "records" / "missing" / "error.log").exists()
    # Every window uses both records: none can run.
    assert len(outcomes) == 4
    for outcome in outcomes:
        assert outcome.status == "failed"
        assert outcome.error == f"record missing.dat failed preprocessing: {records[1].error}"
        assert not (run_folder / outcome.folder / "DispersionImage_0000.hdf5").exists()


def test_the_images_cache_is_emptied_but_a_copy_in_progress_left(tmp_path: Path) -> None:
    settings = Settings(input_dir=tmp_path, output_dir=tmp_path / "output")
    made = tmp_path / "made"
    made.mkdir()
    (made / "image.h5").write_bytes(b"x" * 1_000)
    cache = Cache(folder=settings.cache_folder, max_bytes=10**9)
    cache.keep("ab12", made, ["image.h5"])
    cache.keep("cd34", made, ["image.h5"])
    copying = settings.cache_folder / "ab" / ".ab56.0f0f"  # another process's copy, unfinished
    copying.mkdir()
    (copying / "image.h5").write_bytes(b"x" * 10)

    freed = clear_image_cache(settings)

    assert freed == 2_000
    assert not cache.take("ab12", tmp_path) and not cache.take("cd34", tmp_path)
    assert (copying / "image.h5").exists()
    assert clear_image_cache(Settings(input_dir=tmp_path, output_dir=tmp_path / "none")) == 0

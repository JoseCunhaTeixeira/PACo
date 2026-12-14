"""Each window's band: the band the data it images keep usable, as sigpipe measured them (a
passive or passive-active window's from its stacked correlations, an active one's from the records
it stacks), and the image's band set to it."""

from pathlib import Path

import pytest
from sigpipe.applications.line.folder import STREAM_FILE, window_folder
from sigpipe.applications.line.processing import LineProcessing, ProcessingMode
from sigpipe.applications.line.runner import preprocess_records
from sigpipe.objects.acquisition.profile import Profile
from sigpipe.objects.acquisition.window import Window
from sigpipe.objects.measures.report import SignalReport, report_path
from sigpipe.pipelines.steps.dispersion import DispersionPhaseShift
from workflow_lines import RECEIVER_COUNT, WORKERS, Lines, run_folder

from paco.presets import preset
from paco.workflow import bands
from paco.workflow.bands import MAX_TOP_M_PER_S, banded, line_grid, window_band
from paco.workflow.windows import WINDOW_RECEIVER_COUNTS, LineLength, ladder, with_step


def _stacked(folder: Path, name: str, band_hz: tuple[float, float] | None) -> None:
    """A stack of correlations `name` in window folder `folder`, measured with `band_hz` usable."""
    folder.mkdir(parents=True, exist_ok=True)
    stack = folder / name
    stack.write_bytes(b"")
    SignalReport(measures=(), usable_band_hz=band_hz).save(report_path(stack))


@pytest.mark.parametrize("mode", [ProcessingMode.PASSIVE, ProcessingMode.PASSIVE_ACTIVE])
def test_a_correlated_windows_band_is_the_one_its_stacks_keep(
    mode: ProcessingMode, tmp_path: Path
) -> None:
    # Two stacks, a geometry each: the band both keep; a stack measured with none is left out.
    window = Window(xmid_m=12.5, receiver_indices=(0, 1, 2), records=(), acquisitions=())
    folder = tmp_path / "imaged" / window_folder(window.xmid_m)
    _stacked(folder, STREAM_FILE, (4.0, 38.0))
    _stacked(folder, STREAM_FILE.replace("0000", "0001"), (6.5, 41.0))
    _stacked(folder, STREAM_FILE.replace("0000", "0002"), None)

    band_hz = window_band(window, mode, tmp_path, tmp_path / "imaged")

    assert band_hz == pytest.approx((6.5, 38.0))
    unimaged = window.replace(xmid_m=20.0)
    assert window_band(unimaged, mode, tmp_path, tmp_path / "imaged") is None


def test_an_image_takes_the_band_its_window_keeps_else_the_presets() -> None:
    imaging = preset(ProcessingMode.ACTIVE).windows.first(DispersionPhaseShift)
    assert imaging is not None

    own, choices = banded(imaging, (5.25, 41.5), ProcessingMode.ACTIVE)
    kept, unknown = banded(imaging, None, ProcessingMode.PASSIVE_ACTIVE)

    assert own == imaging.replace(min_frequency_hz=5.25, max_frequency_hz=41.5)
    assert [(choice.setting, choice.value) for choice in choices] == [
        ("DispersionPhaseShift.min_frequency_hz", "5.25"),
        ("DispersionPhaseShift.max_frequency_hz", "41.5"),
    ]
    assert choices[0].why == "the usable band common to its shots, within the preset's"
    assert kept == imaging
    assert [choice.value for choice in unknown] == [
        f"{imaging.min_frequency_hz:.3g}",
        f"{imaging.max_frequency_hz:.3g}",
    ]
    assert unknown[0].why == "the preset's, as no usable band is known for its stacked correlations"


def test_a_given_band_end_is_the_images_the_other_its_windows() -> None:
    # The user's top, 30 Hz: kept over the window's 41.5 Hz, its bottom its own.
    imaging = preset(ProcessingMode.ACTIVE).windows.first(DispersionPhaseShift)
    assert imaging is not None
    to_30_hz = imaging.replace(max_frequency_hz=30.0)

    own, choices = banded(
        to_30_hz,
        (5.25, 41.5),
        ProcessingMode.ACTIVE,
        given={"DispersionPhaseShift.max_frequency_hz": "30"},
    )

    assert (own.min_frequency_hz, own.max_frequency_hz) == pytest.approx((5.25, 30.0))
    assert [(choice.setting, choice.value) for choice in choices] == [
        ("DispersionPhaseShift.min_frequency_hz", "5.25")
    ]


def test_a_band_wider_than_the_presets_is_held_to_it() -> None:
    # Sampled at 500 Hz, a window's stacks usable to 250 Hz: the preset's 100 Hz top kept; a band
    # the preset's does not hold at all leaves it as it is.
    imaging = preset(ProcessingMode.PASSIVE).windows.first(DispersionPhaseShift)
    assert imaging is not None

    wide, _ = banded(imaging, (6.0, 250.0), ProcessingMode.PASSIVE)
    above, choices = banded(imaging, (120.0, 250.0), ProcessingMode.PASSIVE)

    assert (wide.min_frequency_hz, wide.max_frequency_hz) == pytest.approx(
        (6.0, imaging.max_frequency_hz)
    )
    assert above == imaging
    assert choices[0].why == (
        "the preset's, as the usable band of its stacked correlations lies outside it"
    )


def _imaging(processing: LineProcessing) -> DispersionPhaseShift:
    imaging = processing.windows.first(DispersionPhaseShift)
    assert imaging is not None
    return imaging


def test_a_line_whose_mode_0_stays_under_the_presets_top_keeps_its_grid(
    lines: Lines, tmp_path: Path
) -> None:
    # The stored line's ground under 1000 m/s: every length imaged once, its length chosen there.
    _, profile, profile_folder = lines["active"]
    folder = run_folder(tmp_path)
    processing = preset(ProcessingMode.ACTIVE)
    records = preprocess_records(processing, profile, profile_folder, folder, WORKERS)

    gridded, choice, chosen, readings = line_grid(processing, profile, records, folder, WORKERS)

    tried = ladder(WINDOW_RECEIVER_COUNTS, RECEIVER_COUNT)
    assert gridded == processing
    assert choice is not None
    assert (choice.setting, choice.value) == ("DispersionPhaseShift.max_velocity_m_per_s", "1000")
    assert choice.why == "the preset's, as mode 0 stays under 95% of it at every window tried"
    assert chosen.window_receiver_count in tried
    assert set(readings) == {window.xmid_m for window in chosen.windows}
    assert all((folder / "trials" / f"{count}").is_dir() for count in tried)


def test_a_given_grid_is_the_lines(
    lines: Lines, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The user's top, 1500 m/s: the lengths imaged at it alone, though mode 0 nears it, no choice
    # made.
    _, profile, _ = lines["active"]
    tried: list[float] = []
    length = LineLength(window_receiver_count=5, why="", windows=(), tried=())

    def chosen(_profile: Profile, processing: LineProcessing, *_: object, **__: object) -> object:
        tried.append(_imaging(processing).max_velocity_m_per_s)
        return length, {}

    def nearing(*_: object) -> dict[int, int]:
        return {13: 3}

    monkeypatch.setattr(bands, "line_length", chosen)
    monkeypatch.setattr(bands, "_near_top", nearing)
    processing = preset(ProcessingMode.ACTIVE)
    top = _imaging(processing).replace(max_velocity_m_per_s=1_500.0, velocity_count=1_500)
    theirs = processing.replace(windows=with_step(processing.windows, top))

    gridded, choice, kept, _ = line_grid(
        theirs,
        profile,
        (),
        tmp_path,
        WORKERS,
        given={"DispersionPhaseShift.max_velocity_m_per_s": "1500"},
    )

    assert tried == [1_500.0] and kept == length
    assert gridded == theirs and choice is None


@pytest.mark.parametrize(
    ("near", "tops_m_per_s"),
    [
        (({13: 3}, {}), (1_000.0, 2_000.0)),
        (({13: 5}, {13: 4}, {13: 2, 15: 1}, {}), (1_000.0, 2_000.0, 4_000.0)),
    ],
)
def test_the_grids_top_doubles_while_mode_0_nears_it_up_to_the_workflows_highest(
    lines: Lines,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    near: tuple[dict[int, int], ...],
    tops_m_per_s: tuple[float, ...],
) -> None:
    # Each pass's windows near the top stood in for, its lengths not imaged: every length tried
    # again at each top.
    _, profile, _ = lines["active"]
    passes = iter(near)
    tried: list[float] = []
    length = LineLength(window_receiver_count=5, why="", windows=(), tried=())

    def chosen(_profile: Profile, processing: LineProcessing, *_: object, **__: object) -> object:
        tried.append(_imaging(processing).max_velocity_m_per_s)
        return length, {}

    def nearing(*_: object) -> dict[int, int]:
        return next(passes)

    monkeypatch.setattr(bands, "line_length", chosen)
    monkeypatch.setattr(bands, "_near_top", nearing)
    processing = preset(ProcessingMode.ACTIVE)

    gridded, choice, kept, _ = line_grid(processing, profile, (), tmp_path, WORKERS)

    imaging, preset_imaging = _imaging(gridded), _imaging(processing)
    top_m_per_s = tops_m_per_s[-1]
    assert tuple(tried) == tops_m_per_s
    assert kept == length
    assert imaging.max_velocity_m_per_s == top_m_per_s <= MAX_TOP_M_PER_S
    # Its step kept: 1 m/s from the preset's bottom.
    step_m_per_s = (top_m_per_s - imaging.min_velocity_m_per_s) / (imaging.velocity_count - 1)
    assert step_m_per_s == pytest.approx(1.0)
    assert imaging.min_velocity_m_per_s == preset_imaging.min_velocity_m_per_s
    assert choice is not None and choice.value == f"{top_m_per_s:g}"
    if top_m_per_s < MAX_TOP_M_PER_S:
        assert choice.why == (
            "doubled from the preset's 1000 m/s until mode 0 stayed under 95% of it at every "
            "window tried"
        )
    else:
        assert choice.why == (
            "the highest allowed: mode 0 still reaches 95% of it at 3 windows (13, 15 receivers)"
        )

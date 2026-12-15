"""Each window's band: the band the data it images keep usable, as sigpipe measured them (a
passive or passive-active window's from its stacked correlations, an active one's from the records
it stacks), and the image's band set to it."""

from collections.abc import Iterable
from pathlib import Path

import numpy as np
import pytest
from sigpipe.applications.line.folder import (
    IMAGE_FILE,
    RECORDS_FOLDER,
    STREAM_FILE,
    record_folder,
    window_folder,
)
from sigpipe.applications.line.processing import LineProcessing, ProcessingMode
from sigpipe.applications.line.runner import preprocess_records
from sigpipe.objects.acquisition.acquisition import LinearAcquisition
from sigpipe.objects.acquisition.profile import Profile
from sigpipe.objects.acquisition.window import Window
from sigpipe.objects.coordinate import Coordinate
from sigpipe.objects.measures.report import SignalReport, report_path
from sigpipe.pipelines.steps.dispersion import DispersionPhaseShift
from workflow_lines import RECEIVER_COUNT, WORKERS, Lines, run_folder

from paco.presets import preset
from paco.workflow import bands
from paco.workflow.bands import MAX_TOP_M_PER_S, banded, line_grid, window_band
from paco.workflow.reading import RidgeReading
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


def test_an_active_windows_band_is_the_one_most_of_its_records_keep(tmp_path: Path) -> None:
    # Five records measured: one noisy under 16 Hz, one cut over 30 Hz; one measured with none
    # (left out). The band from the median of their low edges to the median of their high ones,
    # not the band all five keep (16 to 30 Hz).
    bands_hz = {
        "1": (0.0, 80.0),
        "2": (2.0, 75.0),
        "3": (16.0, 90.0),
        "4": (1.0, 30.0),
        "5": (0.5, 85.0),
        "6": None,
    }
    receivers = tuple(Coordinate(x_m=float(x), y_m=0.0, z_m=0.0) for x in (1.0, 2.0, 3.0))
    shot = LinearAcquisition(source=Coordinate(x_m=0.0, y_m=0.0, z_m=0.0), receivers=receivers)
    window = Window(
        xmid_m=2.0,
        receiver_indices=(0, 1, 2),
        records=tuple(f"{name}.mseed" for name in bands_hz),
        acquisitions=(shot,) * len(bands_hz),
    )
    for name, band_hz in bands_hz.items():
        _stacked(record_folder(tmp_path / RECORDS_FOLDER, f"{name}.mseed"), STREAM_FILE, band_hz)

    band_hz = window_band(window, ProcessingMode.ACTIVE, tmp_path, tmp_path / "imaged")

    assert band_hz == pytest.approx((1.0, 80.0))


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
    assert choices[0].why == "the usable band most of its shots keep, within the preset's"
    _, correlated = banded(imaging, (5.25, 41.5), ProcessingMode.PASSIVE)
    assert correlated[0].why == (
        "the usable band common to its stacked correlations, within the preset's"
    )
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
    assert choice.why == (
        "the preset's, as mode 0 stays under 95% of it at every window tried, at wavelengths under "
        "the window's length"
    )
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
        return length, {5: {}}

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


# A window of 13 receivers 1.5 m apart: an 18 m aperture.
_THIRTEEN = LinearAcquisition(
    source=Coordinate(x_m=-3.0, y_m=0.0, z_m=0.0),
    receivers=tuple(Coordinate(x_m=1.5 * k, y_m=0.0, z_m=0.0) for k in range(13)),
)


class _Curve:
    """A curve the automatic picks labelled mode 0 in a window of 13 receivers: its frequencies
    and velocities."""

    def __init__(self, frequencies_hz: list[float], velocities_m_per_s: list[float]) -> None:
        self.frequencies_hz = np.array(frequencies_hz)
        self.velocities_m_per_s = np.array(velocities_m_per_s)
        self.acquisition = _THIRTEEN


def _reaching(fastest_m_per_s: float) -> RidgeReading:
    """A window's reading whose slowest ridge reaches `fastest_m_per_s` at its lowest frequency."""
    return RidgeReading(
        frequencies_hz=np.array([8.0, 20.0, 40.0]),
        velocities_m_per_s=np.array([fastest_m_per_s, 300.0, 240.0]),
        covered=1.0,
        jumps=0,
        rises=True,
        clean=True,
    )


def _imaged(trials: Path, names: Iterable[str]) -> None:
    """Trial images of 13 receivers at the xmids `names` (their files empty)."""
    for name in names:
        (trials / "13" / name).mkdir(parents=True)
        (trials / "13" / name / IMAGE_FILE).write_bytes(b"")


def test_a_curve_on_a_fast_event_does_not_raise_the_grid(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Three windows of 13 receivers whose curve labelled mode 0 reaches 950 m/s at wavelengths
    # under their aperture: one on mode 0's lobe (its slowest ridge from 900 m/s at its lowest
    # frequency), one on a fast event (its slowest ridge from 400 m/s, the curve at 1,700 m/s and
    # over), one whose image reads no ridge (as labelled).
    trials = tmp_path / "trials"
    curves = {
        "xmid_10.00": ([60.0, 80.0], [960.0, 700.0]),
        "xmid_12.00": ([100.0, 110.0], [1_700.0, 1_900.0]),
        "xmid_14.00": ([60.0], [990.0]),
    }
    _imaged(trials, curves)

    def picked(folders: list[Path]) -> dict[str, tuple[None, list[_Curve]]]:
        return {folder.name: (None, [_Curve(*curves[folder.name])]) for folder in folders}

    monkeypatch.setattr(bands, "automatic_picks", picked)
    readings = {13: {10.0: _reaching(900.0), 12.0: _reaching(400.0)}}

    assert bands._near_top(trials, 950.0, readings) == {13: 2}  # pyright: ignore[reportPrivateUsage]


def test_mode_0_reaching_the_top_past_its_windows_aperture_does_not_raise_the_grid(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Two windows whose mode 0 reaches 950 m/s, one at 60 Hz (a 16 m wavelength, under the 18 m
    # aperture: told from an infinite velocity), the other at 8 Hz only (119 m: energy with no
    # moveout, which a higher top would not place).
    trials = tmp_path / "trials"
    curves = {
        "xmid_10.00": ([60.0, 80.0], [960.0, 700.0]),
        "xmid_12.00": ([8.0, 30.0], [950.0, 250.0]),
    }
    _imaged(trials, curves)

    def picked(folders: list[Path]) -> dict[str, tuple[None, list[_Curve]]]:
        return {folder.name: (None, [_Curve(*curves[folder.name])]) for folder in folders}

    monkeypatch.setattr(bands, "automatic_picks", picked)

    assert bands._near_top(trials, 950.0, {13: {}}) == {13: 1}  # pyright: ignore[reportPrivateUsage]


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
        return length, {5: {}}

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
            "window tried, at wavelengths under the window's length"
        )
    else:
        assert choice.why == (
            "the highest allowed: mode 0 still reaches 95% of it at 3 windows (13, 15 receivers)"
        )

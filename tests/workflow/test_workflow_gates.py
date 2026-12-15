"""The original workflow's gates on today's measures: each flag raised by a report or an image built
to raise it, and the action and verdict it gives."""

import math

import numpy as np
from sigpipe.algorithms.dispersion.resolution import plane_wave_columns
from sigpipe.algorithms.measures.line import Series
from sigpipe.objects.acquisition.acquisition import LinearAcquisition
from sigpipe.objects.coordinate import Coordinate
from sigpipe.objects.dispersion.dispersion import DispersionCurve, DispersionImage
from sigpipe.objects.measures.report import DirectWave, ImageReport, SignalReport
from sigpipe.objects.records.stream import Stream

from paco.workflow.g1_signal import SignalThresholds, judge_signal
from paco.workflow.g2_image import ImageThresholds, judge_image
from paco.workflow.g3_curve import CurveThresholds, judge_curve, unretried
from paco.workflow.g4_profile import ProfileThresholds, judge_profile
from paco.workflow.gates import (
    LINE,
    ExcludeRecord,
    ExcludeTraces,
    Flag,
    GateResult,
    Override,
    Reject,
)

RECEIVER_COUNT = 24
ACQUISITION = LinearAcquisition(
    source=Coordinate(x_m=0.0, y_m=0.0, z_m=0.0),
    receivers=tuple(Coordinate(x_m=2.0 + k, y_m=0.0, z_m=0.0) for k in range(RECEIVER_COUNT)),
)
FREQUENCIES_HZ = np.arange(5.0, 60.5, 0.5)
VELOCITIES_M_PER_S = np.arange(10.0, 1_001.0, 1.0)
MODE_0 = 150 + 250 * np.exp(-FREQUENCIES_HZ / 15)


def _stream(dead: tuple[int, ...] = ()) -> Stream:
    """A record of noise on ACQUISITION's receivers, the traces `dead` zero."""
    amplitudes = np.random.default_rng(0).standard_normal((RECEIVER_COUNT, 1_000))
    amplitudes[list(dead)] = 0.0
    return Stream(
        amplitudes=amplitudes.astype(np.float32),
        times_s=np.arange(1_000) / 1_000.0,
        sampling_frequency_hz=1_000.0,
        acquisition=ACQUISITION,
    )


def _signal(**fields: object) -> SignalReport:
    """A record's report, its measures passing unless `fields` say otherwise."""
    values: dict[str, object] = {
        "measures": (),
        "noise_window": "after the slowest arrival",
        "median_snr_db": 20.0,
        "usable_band_hz": (5.0, 60.0),
        "imaged_band_hz": (5.0, 60.0),
        "median_coherence": 0.9,
    }
    return SignalReport.model_validate(values | fields)


def _flags(result: GateResult) -> dict[str, Flag]:
    return {flag.name: flag for flag in result.flags}


def test_g1_leaves_out_a_record_whose_snr_is_low() -> None:
    result = judge_signal("1.dat", _stream(), _signal(median_snr_db=3.0), SignalThresholds())

    flag = _flags(result)["low_snr"]
    assert result.verdict == "reject"
    assert flag.action == ExcludeRecord(record="1.dat") and not flag.fixable


def test_g1_leaves_out_a_record_without_a_usable_band() -> None:
    result = judge_signal("1.dat", _stream(), _signal(imaged_band_hz=None), SignalThresholds())

    assert result.verdict == "reject"
    assert _flags(result)["no_usable_band"].action == ExcludeRecord(record="1.dat")


def test_g1_leaves_out_a_record_whose_neighbouring_traces_do_not_agree() -> None:
    result = judge_signal("1.dat", _stream(), _signal(median_coherence=0.2), SignalThresholds())

    assert result.verdict == "reject"
    assert _flags(result)["low_coherence"].action == ExcludeRecord(record="1.dat")


def test_g1_leaves_out_a_records_dead_traces_not_the_record() -> None:
    result = judge_signal("1.dat", _stream(dead=(3, 7)), _signal(), SignalThresholds())

    flag = _flags(result)["dead_traces"]
    assert flag.action == ExcludeTraces(record="1.dat", traces=(3, 7))
    assert result.verdict == "retry" and result.kept.trace_count == RECEIVER_COUNT - 2


def test_g1_leaves_out_a_record_whose_first_breaks_stray() -> None:
    result = judge_signal(
        "1.dat", _stream(), _signal(first_break_scatter_s=0.08), SignalThresholds()
    )

    assert result.verdict == "reject"
    assert _flags(result)["inconsistent_trigger"].action == ExcludeRecord(record="1.dat")


def test_g1_asks_a_muted_records_trigger_moved_where_its_first_breaks_put_the_shot() -> None:
    wave = DirectWave(trigger_error_s=0.02, velocity_m_per_s=300.0, scatter_s=0.001)
    report = _signal(direct_wave=wave, first_break_scatter_s=0.001)

    muted = judge_signal("1.dat", _stream(), report, SignalThresholds(), applied_shift_s=0.003)
    unmuted = judge_signal("1.dat", _stream(), report, SignalThresholds())

    action = _flags(muted)["shifted_trigger"].action
    assert action == Override(stage="preprocessing", settings={"Shift.trigger_time_s": 0.023})
    assert "shifted_trigger" not in _flags(unmuted)


def _image(minimum_m_per_s: float = 10.0) -> DispersionImage:
    """Mode 0 alone, MODE_0, as a perfect plane wave images through ACQUISITION, over the noise
    floor; on a grid from `minimum_m_per_s`."""
    velocities_m_per_s = VELOCITIES_M_PER_S[minimum_m_per_s <= VELOCITIES_M_PER_S]
    grid = DispersionImage(
        energies=np.zeros((FREQUENCIES_HZ.size, velocities_m_per_s.size)),
        frequencies_hz=FREQUENCIES_HZ,
        velocities_m_per_s=velocities_m_per_s,
        wave_type="rayleigh",
        velocity_type="phase",
        acquisition=ACQUISITION,
        position=ACQUISITION.mid_position_m,
    )
    plane_wave = plane_wave_columns(grid, FREQUENCIES_HZ, MODE_0)
    return grid.replace(energies=1 / math.sqrt(RECEIVER_COUNT) + plane_wave)


def _image_report(low: int = 0, high: int = 0) -> ImageReport:
    """An image's report, every column coherent, `low` and `high` of them peaking on the grid's
    lowest and highest velocities."""
    columns = FREQUENCIES_HZ.size
    return ImageReport(
        measures=(),
        coherent_columns=np.ones(columns, dtype=bool),
        coherent_band_hz=(5.0, 60.0),
        low_edge_column_count=low,
        high_edge_column_count=high,
        competing_columns=np.zeros(columns, dtype=bool),
        coherent_band_fraction=1.0,
        usable_band_hz=(5.0, 60.0),
    )


def test_g2_asks_a_grid_reaching_higher_for_a_ridge_on_its_top() -> None:
    result = judge_image(
        "xmid_10.00", _image(), _image_report(high=FREQUENCIES_HZ.size), ImageThresholds()
    )

    action = _flags(result)["ridge_at_vmax"].action
    assert action == Override(
        stage="phase_shift", settings={"DispersionPhaseShift.max_velocity_m_per_s": 1_500.0}
    )
    assert result.verdict == "retry"


def test_g2_asks_a_grid_reaching_lower_for_a_ridge_on_its_bottom() -> None:
    result = judge_image(
        "xmid_10.00", _image(60.0), _image_report(low=FREQUENCIES_HZ.size), ImageThresholds()
    )

    action = _flags(result)["ridge_at_vmin"].action
    assert action == Override(
        stage="phase_shift", settings={"DispersionPhaseShift.min_velocity_m_per_s": 40.0}
    )


def _curve(frequencies_hz: np.ndarray, velocities_m_per_s: np.ndarray) -> DispersionCurve:
    return DispersionCurve(
        frequencies_hz=frequencies_hz,
        velocities_m_per_s=velocities_m_per_s,
        wave_type="rayleigh",
        velocity_type="phase",
        mode=0,
        acquisition=ACQUISITION,
        position=ACQUISITION.mid_position_m,
    )


def test_g3_passes_mode_0_on_its_ridge() -> None:
    result = judge_curve("xmid_10.00", _image(), _curve(FREQUENCIES_HZ, MODE_0), CurveThresholds())

    assert result.verdict == "pass", [flag.name for flag in result.flags]


def test_g3_judges_the_pick_on_its_points_as_picked() -> None:
    # Mode 0's ridge silent from 15 to 45 Hz: the curve, interpolated across, lies on no peak
    # there; the tracker's points leave the gap out, and G3 judges the pick on them, as the
    # original did on its kept points.
    silent = (FREQUENCIES_HZ > 15) & (FREQUENCIES_HZ < 45)
    image = _image()
    image = image.replace(
        energies=np.where(silent[:, None], 1 / math.sqrt(RECEIVER_COUNT), image.energies)
    )
    curve = _curve(FREQUENCIES_HZ, MODE_0)
    points = _curve(FREQUENCIES_HZ[~silent], MODE_0[~silent])

    judged = judge_curve("xmid_10.00", image, curve, CurveThresholds(), picked=points)
    across = judge_curve("xmid_10.00", image, curve, CurveThresholds())

    assert judged.verdict == "pass", [flag.name for flag in judged.flags]
    assert across.verdict != "pass"


def test_g3_rejects_a_curve_too_short_to_invert_once_no_pick_is_tried_again() -> None:
    few = slice(40, 43)
    result = judge_curve(
        "xmid_10.00", _image(), _curve(FREQUENCIES_HZ[few], MODE_0[few]), CurveThresholds()
    )

    assert "too_few_points" in _flags(result) and result.verdict == "retry"
    rejected = unretried(result)
    assert rejected.verdict == "reject"
    assert isinstance(_flags(rejected)["too_few_points"].action, Reject)


def test_g3_rejects_no_ridge_once_no_pick_is_tried_again() -> None:
    result = unretried(judge_curve("xmid_10.00", _image(), None, CurveThresholds()))

    assert result.verdict == "reject" and "no_ridge" in _flags(result)


def test_g3_flags_a_jump_onto_another_mode() -> None:
    jumped = np.where(FREQUENCIES_HZ < 30, MODE_0, 1.6 * MODE_0)

    result = judge_curve("xmid_10.00", _image(), _curve(FREQUENCIES_HZ, jumped), CurveThresholds())

    assert "mode_jump" in _flags(result) and result.verdict != "pass"


def test_g3_cuts_the_band_where_a_pick_slides_onto_a_faster_mode() -> None:
    # From 20 Hz the pick climbs over 3 Hz onto a mode 60 % faster, under 10 % a point, and stays:
    # the band cut where the slide starts, the slower side below it kept.
    slid = MODE_0 * (1 + 0.6 * np.clip((FREQUENCIES_HZ - 20) / 3, 0, 1))

    result = judge_curve("xmid_10.00", _image(), _curve(FREQUENCIES_HZ, slid), CurveThresholds())

    action = _flags(result)["mode_jump"].action
    assert action == Override(stage="picking", settings={"Picking.max_frequency_hz": 20.0})


def test_g4_flags_an_outlier_among_neighbours_that_agree() -> None:
    wavelengths_m = np.linspace(1.0, 20.0, 20)
    curves = [
        Series(
            unit=f"xmid_{xmid_m:.2f}",
            xmid_m=xmid_m,
            coordinates=wavelengths_m,
            values=np.full(wavelengths_m.size, 300.0 if xmid_m == 3 else 200.0),
        )
        for xmid_m in (1.0, 2.0, 3.0, 4.0, 5.0)
    ]

    results = {result.unit: result for result in judge_profile(curves, ProfileThresholds())}

    assert results["xmid_3.00"].verdict == "retry"
    assert "outlier" in _flags(results["xmid_3.00"])
    assert results["xmid_1.00"].verdict == "pass"
    assert results[LINE].verdict == "pass"

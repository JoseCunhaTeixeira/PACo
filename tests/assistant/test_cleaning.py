"""The records' cleaning, G1's rule: each flag raised by a report built to raise it, the action and
verdict it gives; each record measured within the line's reach."""

from pathlib import Path

import numpy as np
from assistant_lines import WORKERS, Lines
from sigpipe.applications.line.measuring import measured_reach_m, record_reports
from sigpipe.applications.line.processing import ProcessingMode
from sigpipe.applications.line.runner import preprocess_records
from sigpipe.objects.acquisition.acquisition import LinearAcquisition
from sigpipe.objects.coordinate import Coordinate
from sigpipe.objects.measures.report import DirectWave, SignalReport, number_text
from sigpipe.objects.records.stream import Stream

from paco.assistant.cleaning import (
    ExcludeRecord,
    ExcludeTraces,
    Flag,
    GateResult,
    Override,
    SignalThresholds,
    judge_signal,
    settle_records,
)
from paco.presets import preset

RECEIVER_COUNT = 24
ACQUISITION = LinearAcquisition(
    source=Coordinate(x_m=0.0, y_m=0.0, z_m=0.0),
    receivers=tuple(Coordinate(x_m=2.0 + k, y_m=0.0, z_m=0.0) for k in range(RECEIVER_COUNT)),
)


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
    assert action == Override(settings={"Shift.trigger_time_s": 0.023})
    assert "shifted_trigger" not in _flags(unmuted)


def test_g1_measures_each_record_within_the_lines_reach(lines: Lines, tmp_path: Path) -> None:
    # Records processed again with a mute were measured within the reach of those processed with
    # them (here: none, every trace's SNR holding): G1 measures each again within the line's,
    # short of the first record's farthest receiver.
    _, profile, folder = lines["active"]
    processing = preset(ProcessingMode.ACTIVE)
    records = preprocess_records(processing, profile, folder, tmp_path, WORKERS)
    assert measured_reach_m(record_reports(tmp_path, records)) is None
    first = profile.records[0]
    assert first.source is not None
    offsets_m = sorted(abs(one.x_m - first.source.x_m) for one in profile.receivers)
    reach_m = round(offsets_m[len(offsets_m) // 2], 2)

    settled = settle_records(tmp_path, processing, profile, records, reach_m=reach_m)

    snr = next(one for one in settled.results[first.name].measures if one.name == "snr_db")
    assert snr.over is not None
    assert f"within {number_text(reach_m)} m of the source" in snr.over

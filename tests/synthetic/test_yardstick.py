"""The yardstick of step 1 (paco.synthetic.yardstick) on small lines: each length's error at
the xmids every length holds, the best single length, the best shot range and stacking at each
xmid, and code's choices scored against them."""

import dataclasses
from functools import cache
from pathlib import Path

import numpy as np

from paco.synthetic import scoring
from paco.synthetic.grounds import Family, Lateral
from paco.synthetic.lines import LineSpec, clean_twin
from paco.synthetic.passive import NoiseField
from paco.synthetic.shots import ShotContent, Wavelet
from paco.synthetic.yardstick import LineYardstick, code_score, yardstick

SHOTS = LineSpec(
    mode="active",
    family=Family.GRADIENT,
    lateral=Lateral.VARYING,
    water_table_m=None,
    receivers=24,
    spacing_m=2.0,
    sampling_hz=500.0,
    duration_s=1.0,
    shots_every=2,
    content=ShotContent(((0, 1.0, 1.0, 120.0),), 0.1, 0.0, 0.0, 0.0, 30.0),
    wavelet=Wavelet(5.0, 60.0),
    noise_snr_db=10.0,
    bursts=0,
    spikes=0,
    moving_source=0.0,
    bad_traces=(),
    trigger_error_s=(0.0, 0.0),
    field=None,
    seed=4,
)
SHORT = dataclasses.replace(SHOTS, receivers=16)
NOISY = dataclasses.replace(SHOTS, noise_snr_db=3.0)  # its wave fades within the line: a reach
PASSIVE = dataclasses.replace(
    SHOTS,
    mode="passive",
    shots_every=None,
    duration_s=40.0,
    field=NoiseField(
        sources=30, distance_m=(80.0, 150.0), azimuth_spread_deg=40.0, azimuth_deg=0.0,
        band=(5.0, 50.0),
    ),
)  # fmt: skip


@cache
def measured(spec: LineSpec, scratch: Path) -> LineYardstick:
    return yardstick(spec, scratch, sample=2)


def test_the_best_length_is_the_least_mean_error(tmp_path: Path) -> None:
    stick = measured(SHOTS, tmp_path)
    assert stick.lengths == (5, 7, 9, 11)  # up to half the line's 24 receivers
    means = {length: float(np.mean(errors)) for length, errors in stick.errors.items()}
    assert stick.best_length == min(means, key=lambda length: (means[length], length))
    assert all(len(errors) == len(stick.xmids) for errors in stick.errors.values())
    assert stick.sampled == 2
    assert scoring.length_ratio(means, stick.best_length) == 1.0
    # Each xmid's best range at the best length, with PAC's stacking and with the other one.
    for stacking in ("linear", "root"):
        assert len(stick.ranges[stacking]) == len(stick.xmids)
        assert all(0.0 <= choice.error <= 1.0 for choice in stick.ranges[stacking])


def test_a_short_line_takes_only_the_lengths_it_has(tmp_path: Path) -> None:
    assert measured(SHORT, tmp_path).lengths == (5, 7)


def test_a_passive_line_has_no_shot_range(tmp_path: Path) -> None:
    stick = measured(PASSIVE, tmp_path)
    assert stick.lengths == (5, 7, 9, 11) and stick.ranges == {}
    assert all(0.0 <= e <= 1.0 for errors in stick.errors.values() for e in errors)


def test_a_passive_active_line_is_scored_through_its_shots_correlations(tmp_path: Path) -> None:
    # Its shots processed as PAC processes them, their correlations: its ranges searched with
    # the correlations' stackings, PAC's phase-weighted first, and code's ranges scored.
    line = dataclasses.replace(SHOTS, mode="passive-active")
    stick = measured(line, tmp_path)
    assert set(stick.ranges) == {"phase_weighted", "linear"}
    assert all(len(choices) == len(stick.xmids) for choices in stick.ranges.values())
    score = code_score(line, stick, tmp_path)
    assert len(score.range_errors) == len(stick.xmids) == len(score.heldout_range_errors)


def test_code_s_range_takes_the_lines_reach_where_a_windows_traces_never_fade(
    tmp_path: Path,
) -> None:
    # Code's range as the workflow sets it (paco.qc.windows.window_range): never every shot of a
    # line whose wave fades within it, the line's reach where a window's own traces never fade.
    stick = measured(NOISY, tmp_path)
    score = code_score(NOISY, stick, tmp_path)
    fars = [far for _, far in score.ranges]
    assert stick.reach is not None and len(fars) == len(stick.xmids)
    assert None not in fars and stick.reach in fars


def test_code_s_range_on_a_passive_active_line_is_one_to_two_window_lengths_away(
    tmp_path: Path,
) -> None:
    # As the workflow sets it (paco.qc.windows.passive_active_range): each window's shots one to
    # two window lengths from its middle, a window with none there keeping its shots.
    line = dataclasses.replace(SHOTS, mode="passive-active")
    stick = measured(line, tmp_path)
    score = code_score(line, stick, tmp_path)
    span = (score.length - 1) * line.spacing_m
    assert (span, 2 * span) in score.ranges
    assert all(near in (span, None) for near, _ in score.ranges)


def test_code_is_scored_against_the_best(tmp_path: Path) -> None:
    stick = measured(SHOTS, tmp_path)
    score = code_score(SHOTS, stick, tmp_path)
    assert score.length in stick.lengths and score.length_ratio >= 1.0
    assert len(score.range_ratios) == len(stick.xmids)
    assert all(ratio >= 1.0 or np.isnan(ratio) for ratio in score.range_ratios)


def test_the_clean_twin_is_scored_too(tmp_path: Path) -> None:
    twin = measured(clean_twin(SHOTS), tmp_path)
    line = measured(SHOTS, tmp_path)
    assert twin.lengths == line.lengths and twin.xmids == line.xmids


def test_code_reads_images_as_the_workflow_makes_them(tmp_path: Path) -> None:
    # PAC's grid (the preset's band to the records' Nyquist, its velocities), not the harness's.
    stick = measured(SHOTS, tmp_path)
    assert set(stick.code_readings) == set(stick.lengths)
    for readings in stick.code_readings.values():
        assert len(readings) == len(stick.xmids)
        for reading in readings:
            assert reading.fs.min() == 0.0
            assert reading.fs.max() <= min(100.0, SHOTS.sampling_hz / 2)


def test_the_choices_are_scored_on_another_noise_draw(tmp_path: Path) -> None:
    stick = measured(SHOTS, tmp_path)
    score = code_score(SHOTS, stick, tmp_path)
    assert all(0.0 <= e <= 1.0 for e in score.heldout_length_errors)
    assert len(score.heldout_range_errors) == len(stick.xmids)
    assert all(0.0 <= e <= 1.0 for pair in score.heldout_range_errors for e in pair)
    # A clean twin draws nothing: its other draw is itself, scored alike.
    twin = clean_twin(SHOTS)
    twin_score = code_score(twin, measured(twin, tmp_path), tmp_path)
    assert twin_score.heldout_range_errors == twin_score.range_errors
    assert twin_score.heldout_length_errors == twin_score.length_errors

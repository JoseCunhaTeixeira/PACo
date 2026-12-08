"""The yardstick of step 1 (paco.synthetic.yardstick) on small lines: each length's error at
the xmids every length holds, the best single length, the best shot range and stacking at each
xmid, and code's choices scored against them."""

from pathlib import Path

import numpy as np
from sigpipe.algorithms.forward.families import Family
from sigpipe.objects.forward.modeling import ModeExcitation, PassiveField, ShotContent
from sigpipe.objects.forward.wavelet import BandWavelet
from sigpipe.objects.grounds.ground import LateralChange
from synthlines.config import (
    DrawnGround,
    LineFile,
    Noise,
    Receivers,
    Record,
    Shots,
    Source,
    clean_twin,
)

from paco.synthetic import scoring
from paco.synthetic.yardstick import LineYardstick, code_score, yardstick

SHOTS = LineFile(
    ground=DrawnGround(family=Family.GRADIENT, change=LateralChange.VARYING),
    receivers=Receivers(count=24, spacing=2.0),
    shots=Shots(every=2),
    record=Record(duration=1.0, sampling_frequency=500.0),
    source=Source(
        wavelet=BandWavelet(min_frequency_hz=5.0, max_frequency_hz=60.0),
        content=ShotContent(
            mode_excitations=(
                ModeExcitation(mode=0, strength=1.0, min_frequency_hz=1.0, max_frequency_hz=120.0),
            ),
            direct_p_wave=0.1,
        ),
    ),
    noise=Noise(snr_db=10.0),
    seed=4,
    mode="active",
)
SHORT = SHOTS.replace(receivers=Receivers(count=16, spacing=2.0))
# Its wave fades within the line: a reach; and on this draw (seed 11) three of the windows
# compared hold traces that carry the wave throughout.
# Noise 15 dB under the signal: the wave fades within some windows' own shots and not others'.
NOISY = SHOTS.replace(noise=Noise(snr_db=15.0), seed=11)
PASSIVE = SHOTS.replace(
    mode="passive",
    shots=Shots(),
    record=Record(duration=40.0, sampling_frequency=500.0),
    field=PassiveField(azimuth_spread_degrees=40.0),
)
PASSIVE_ACTIVE = SHOTS.replace(mode="passive-active")


def measured(file: LineFile, scratch: Path) -> LineYardstick:
    return yardstick(file, scratch, sample=2)


def test_the_best_length_is_the_least_mean_error(tmp_path: Path) -> None:
    stick = measured(SHOTS, tmp_path)
    assert stick.window_receiver_counts == (5, 7, 9, 11)  # up to half the line's 24 receivers
    means = {count: float(np.mean(errors)) for count, errors in stick.errors.items()}
    assert stick.best_window_receiver_count == min(means, key=lambda count: (means[count], count))
    assert all(len(errors) == len(stick.xmids_m) for errors in stick.errors.values())
    assert stick.sampled == 2
    assert scoring.length_ratio(means, stick.best_window_receiver_count) == 1.0
    # Each xmid's best range at the best length, with PAC's stacking and with the other one.
    for stacking in ("linear", "root"):
        assert len(stick.ranges[stacking]) == len(stick.xmids_m)
        assert all(0.0 <= choice.error <= 1.0 for choice in stick.ranges[stacking])


def test_a_short_line_takes_only_the_lengths_it_has(tmp_path: Path) -> None:
    assert measured(SHORT, tmp_path).window_receiver_counts == (5, 7)


def test_a_passive_line_has_no_shot_range(tmp_path: Path) -> None:
    stick = measured(PASSIVE, tmp_path)
    assert stick.window_receiver_counts == (5, 7, 9, 11) and stick.ranges == {}
    assert all(0.0 <= e <= 1.0 for errors in stick.errors.values() for e in errors)


def test_a_passive_active_line_is_scored_through_its_shots_correlations(tmp_path: Path) -> None:
    # Its shots processed as PAC processes them, their correlations: its ranges searched with
    # the correlations' stackings, PAC's phase-weighted first, and code's ranges scored.
    line = PASSIVE_ACTIVE
    stick = measured(line, tmp_path)
    assert set(stick.ranges) == {"phase_weighted", "linear"}
    assert all(len(choices) == len(stick.xmids_m) for choices in stick.ranges.values())
    score = code_score(line, stick, tmp_path)
    assert len(score.range_errors) == len(stick.xmids_m) == len(score.heldout_range_errors)


def test_code_s_range_takes_the_lines_reach_where_a_windows_traces_never_fade(
    tmp_path: Path,
) -> None:
    # Code's range as the workflow sets it (paco.workflow.windows.window_range): never every shot of a
    # line whose wave fades within it, the line's reach where a window's own traces never fade.
    stick = measured(NOISY, tmp_path)
    score = code_score(NOISY, stick, tmp_path)
    fars_m = [far_m for _, far_m in score.ranges_m]
    assert stick.reach_m is not None and len(fars_m) == len(stick.xmids_m)
    assert None not in fars_m and stick.reach_m in fars_m


def test_code_s_range_on_a_passive_active_line_is_one_to_two_window_lengths_away(
    tmp_path: Path,
) -> None:
    # As the workflow sets it (paco.workflow.windows.passive_active_range): each window's shots one to
    # two window lengths from its middle, a window with none there keeping its shots.
    line = PASSIVE_ACTIVE
    stick = measured(line, tmp_path)
    score = code_score(line, stick, tmp_path)
    span_m = (score.window_receiver_count - 1) * line.receivers.spacing
    assert (span_m, 2 * span_m) in score.ranges_m
    assert all(near_m in (span_m, None) for near_m, _ in score.ranges_m)


def test_code_is_scored_against_the_best(tmp_path: Path) -> None:
    stick = measured(SHOTS, tmp_path)
    score = code_score(SHOTS, stick, tmp_path)
    assert score.window_receiver_count in stick.window_receiver_counts
    assert score.length_ratio >= 1.0
    assert len(score.range_ratios) == len(stick.xmids_m)
    assert all(ratio >= 1.0 or np.isnan(ratio) for ratio in score.range_ratios)


def test_the_clean_twin_is_scored_too(tmp_path: Path) -> None:
    twin = measured(clean_twin(SHOTS), tmp_path)
    line = measured(SHOTS, tmp_path)
    assert twin.window_receiver_counts == line.window_receiver_counts
    assert twin.xmids_m == line.xmids_m


def test_code_reads_images_as_the_workflow_makes_them(tmp_path: Path) -> None:
    # PAC's grid (the preset's band to the records' Nyquist, its velocities), not the harness's.
    stick = measured(SHOTS, tmp_path)
    assert set(stick.code_readings) == set(stick.window_receiver_counts)
    for readings in stick.code_readings.values():
        assert len(readings) == len(stick.xmids_m)
        for reading in readings:
            assert reading.frequencies_hz.min() == 0.0
            assert reading.frequencies_hz.max() <= min(100.0, SHOTS.record.sampling_frequency / 2)


def test_the_choices_are_scored_on_another_noise_draw(tmp_path: Path) -> None:
    stick = measured(SHOTS, tmp_path)
    score = code_score(SHOTS, stick, tmp_path)
    assert all(0.0 <= e <= 1.0 for e in score.heldout_length_errors)
    assert len(score.heldout_range_errors) == len(stick.xmids_m)
    assert all(0.0 <= e <= 1.0 for pair in score.heldout_range_errors for e in pair)
    # A clean twin draws nothing: its other draw is itself, scored alike.
    twin = clean_twin(SHOTS)
    twin_score = code_score(twin, measured(twin, tmp_path), tmp_path)
    assert twin_score.heldout_range_errors == twin_score.range_errors
    assert twin_score.heldout_length_errors == twin_score.length_errors

"""The synthetic scores (paco.synthetic.scoring): the mute's shares, mode 0's error, the window
length's ratio, the band's and grid's shares and the inversion's Vs error, on arrays whose answers
are known and on a real shot of `make_line`."""

import math
from collections.abc import Callable
from functools import cache

import numpy as np
import pytest
from sigpipe.algorithms.forward.families import Family
from sigpipe.objects.coordinate import Coordinate
from sigpipe.objects.forward.modeling import ModeExcitation, ShotContent
from sigpipe.objects.forward.wavelet import BandWavelet
from sigpipe.objects.grounds.ground import LateralChange
from sigpipe.objects.grounds.velocity_model import VelocityModel
from synthlines.config import DrawnGround, LineFile, Noise, Receivers, Record, Source
from synthlines.lines import Line, make_line

from paco.synthetic.scoring import (
    Mode0Score,
    MuteScore,
    band_kept,
    grid_kept,
    length_ratio,
    mode_0_change,
    mode_0_score,
    mute_score,
    ridge_error,
    shear_velocity_score,
    windows_within_5,
)
from paco.workflow.images import WindowImage

NAN = math.nan

# --- the mute, on arrays

SAMPLING_HZ = 100.0
RECEIVERS, SAMPLES = 4, 100
RNG = np.random.default_rng(7)


def burst(first: int, last: int) -> np.ndarray:
    """Normal noise on every trace from sample `first` to `last`, exactly 0 elsewhere."""
    xt = np.zeros((RECEIVERS, SAMPLES))
    xt[:, first : last + 1] = RNG.normal(size=(RECEIVERS, last - first + 1))
    return xt


# On every trace: the surface waves in samples 40 to 59 (their window), a body wave among them
# (45 to 49), and body waves before them (10 to 19) and after them (80 to 89).
SURFACE = burst(40, 59)
INSIDE_BODY = burst(45, 49)
OUTSIDE_BODY = burst(10, 19) + burst(80, 89)
BODY = INSIDE_BODY + OUTSIDE_BODY
RAW = SURFACE + BODY
WINDOW = np.tile([40.0, 59.0], (RECEIVERS, 1)) / SAMPLING_HZ


def energy(x: np.ndarray) -> float:
    return float(np.sum(x**2))


def test_no_mute_keeps_everything_and_removes_nothing() -> None:
    s = mute_score(RAW, RAW, SURFACE, BODY, WINDOW, SAMPLING_HZ)
    assert s.surface_kept == pytest.approx(1.0) and s.other_removed == pytest.approx(0.0)


def test_a_perfect_mute_keeps_the_surface_waves_and_removes_the_rest() -> None:
    # The body waves within the cone (the window) stay: nothing tells them from the surface
    # waves they overlap.
    s = mute_score(RAW, SURFACE + INSIDE_BODY, SURFACE, BODY, WINDOW, SAMPLING_HZ)
    assert s.surface_kept == pytest.approx(1.0) and s.other_removed == pytest.approx(1.0)


def test_a_mute_that_removes_everything_keeps_no_surface_waves() -> None:
    s = mute_score(RAW, np.zeros_like(RAW), SURFACE, BODY, WINDOW, SAMPLING_HZ)
    assert s.surface_kept == pytest.approx(0.0) and s.other_removed == pytest.approx(1.0)


def test_the_shares_are_of_energy_not_of_amplitude() -> None:
    s = mute_score(RAW, 0.5 * RAW, SURFACE, BODY, WINDOW, SAMPLING_HZ)
    assert s.surface_kept == pytest.approx(0.25) and s.other_removed == pytest.approx(0.75)


def test_a_mute_that_removes_one_trace_loses_its_share_of_each_part() -> None:
    # The shares are of the true parts' energy, each part on its own, not of the record's.
    muted = RAW.copy()
    muted[0] = 0.0
    s = mute_score(RAW, muted, SURFACE, BODY, WINDOW, SAMPLING_HZ)
    assert s.surface_kept == pytest.approx(1 - energy(SURFACE[0]) / energy(SURFACE))
    assert s.other_removed == pytest.approx(energy(OUTSIDE_BODY[0]) / energy(OUTSIDE_BODY))


def test_removing_the_body_waves_within_the_window_earns_nothing() -> None:
    muted = RAW.copy()
    muted[:, 45:50] = 0.0  # the body wave inside the window, muted with what lies under it
    s = mute_score(RAW, muted, SURFACE, BODY, WINDOW, SAMPLING_HZ)
    assert s.other_removed == pytest.approx(0.0)  # all the ones outside it are kept
    assert s.surface_kept < 1.0


@pytest.mark.parametrize(("first", "last"), [(40, 59), (29, 58), (57, 90)])
def test_the_window_is_its_first_sample_to_its_last(first: int, last: int) -> None:
    # The window's times are samples over the rate, which floats do not always give back whole:
    # 29 / 100 * 100 is 28.999999999999996.
    window = np.tile([first, last], (RECEIVERS, 1)) / SAMPLING_HZ
    # One body wave, alone on a sample, and a mute that keeps everything: inside the window it is
    # not counted (no body wave outside: NaN), outside it is counted, and kept (0 removed).
    for sample, expected in ((first - 1, 0.0), (first, NAN), (last, NAN), (last + 1, 0.0)):
        body = np.zeros_like(BODY)
        body[:, sample] = 1.0
        raw = RAW + body
        s = mute_score(raw, raw, SURFACE, body, window, SAMPLING_HZ)
        assert s.other_removed == pytest.approx(expected, nan_ok=True), sample


def test_a_trace_without_a_window_has_all_its_body_waves_outside_it() -> None:
    window = WINDOW.copy()
    window[2] = NAN  # no surface waves on it
    surface = SURFACE.copy()
    surface[2] = 0.0
    raw = surface + BODY
    muted = raw.copy()
    muted[2] = 0.0  # the mute removes that trace only
    s = mute_score(raw, muted, surface, BODY, window, SAMPLING_HZ)
    others = [0, 1, 3]
    assert s.other_removed == pytest.approx(
        energy(BODY[2]) / (energy(OUTSIDE_BODY[others]) + energy(BODY[2]))
    )


def test_the_samples_where_the_record_is_zero_are_left_out() -> None:
    # A dead trace: its record is all zeros, so what the mute did to it is not known.
    raw = RAW.copy()
    raw[1] = 0.0
    muted = 0.5 * raw
    s = mute_score(raw, muted, SURFACE, BODY, WINDOW, SAMPLING_HZ)
    alive = [0, 2, 3]
    alone = mute_score(
        raw[alive], muted[alive], SURFACE[alive], BODY[alive], WINDOW[alive], SAMPLING_HZ
    )
    assert s.surface_kept == pytest.approx(0.25) == pytest.approx(alone.surface_kept)
    assert s.other_removed == pytest.approx(0.75) == pytest.approx(alone.other_removed)
    unmuted = mute_score(raw, raw, SURFACE, BODY, WINDOW, SAMPLING_HZ)
    assert unmuted.surface_kept == pytest.approx(1.0)  # not lost with the dead trace's waves


def test_a_share_of_nothing_is_nan() -> None:
    nothing = np.zeros_like(RAW)
    s = mute_score(RAW, RAW, nothing, nothing, WINDOW, SAMPLING_HZ)
    assert math.isnan(s.surface_kept) and math.isnan(s.other_removed)
    only_inside = mute_score(RAW, RAW, SURFACE, INSIDE_BODY, WINDOW, SAMPLING_HZ)
    assert only_inside.surface_kept == pytest.approx(1.0) and math.isnan(only_inside.other_removed)
    dead = mute_score(nothing, nothing, SURFACE, BODY, WINDOW, SAMPLING_HZ)
    assert math.isnan(dead.surface_kept) and math.isnan(dead.other_removed)


def test_a_mute_is_a_mask_from_0_to_1_and_anything_else_is_refused() -> None:
    # A muted record on another time axis (two samples late) or of another record is no mask of
    # this one: it would score plausibly, and wrongly.
    late = np.roll(RAW, 2, axis=1)
    for muted in (late, 2.0 * RAW, -RAW, RAW + 1e-3):
        with pytest.raises(ValueError, match="mask from 0 to 1"):
            mute_score(RAW, muted, SURFACE, BODY, WINDOW, SAMPLING_HZ)
    # The rounding of muted / raw is no reason to refuse a mute.
    rounded = RAW * (1 + 1e-12)
    assert mute_score(RAW, rounded, SURFACE, BODY, WINDOW, SAMPLING_HZ).surface_kept == (
        pytest.approx(1.0)
    )


def test_a_mask_on_the_float32_record_is_scored() -> None:
    # A record written as float32 and muted there, scored against the line's float64 record: the
    # float32's rounding is no reason to refuse the mute, nor to score it otherwise.
    taper = np.clip(np.linspace(-0.5, 1.5, SAMPLES), 0.0, 1.0)  # 0 to 1 along each trace
    muted = RAW.astype(np.float32) * taper.astype(np.float32)
    s = mute_score(RAW, muted, SURFACE, BODY, WINDOW, SAMPLING_HZ)
    exact = mute_score(RAW, RAW * taper, SURFACE, BODY, WINDOW, SAMPLING_HZ)
    assert s.surface_kept == pytest.approx(exact.surface_kept, rel=1e-6)
    assert s.other_removed == pytest.approx(exact.other_removed, rel=1e-6)


ONE_SHAPE = "must be arrays of one shape"
WINDOW_SHAPE = r"window must be of shape \(receivers, 2\)"
RATE = "sampling_hz must be finite and > 0"


@pytest.mark.parametrize(
    ("arrays", "sampling_hz", "said"),
    [
        ((RAW, RAW[:, :-1], SURFACE, BODY, WINDOW), SAMPLING_HZ, ONE_SHAPE),
        ((RAW, RAW, SURFACE[:-1], BODY, WINDOW), SAMPLING_HZ, ONE_SHAPE),
        ((RAW, RAW, SURFACE, BODY[:, :-1], WINDOW), SAMPLING_HZ, ONE_SHAPE),
        ((RAW[0], RAW[0], SURFACE[0], BODY[0], WINDOW[:1]), SAMPLING_HZ, ONE_SHAPE),  # one trace
        ((RAW, RAW, SURFACE, BODY, WINDOW[:-1]), SAMPLING_HZ, WINDOW_SHAPE),
        ((RAW, RAW, SURFACE, BODY, np.hstack([WINDOW, WINDOW[:, :1]])), SAMPLING_HZ, WINDOW_SHAPE),
        ((RAW, RAW, SURFACE, BODY, WINDOW), 0.0, RATE),
        ((RAW, RAW, SURFACE, BODY, WINDOW), NAN, RATE),
    ],
    ids=["muted", "surface", "body", "1D", "window rows", "window columns", "rate 0", "rate NaN"],
)
def test_a_mute_is_refused_arrays_that_do_not_fit_together(
    arrays: tuple[np.ndarray, ...], sampling_hz: float, said: str
) -> None:
    with pytest.raises(ValueError, match=said):
        mute_score(*arrays, sampling_hz)  # pyright: ignore[reportCallIssue]


# --- the mute, on a real shot

# A line small enough to be made in a blink: a shot whose body waves lie mostly (about 60 % of
# their energy) outside its surface waves' window, white noise 200 dB under the signal (so the
# record is its truth), and a dead trace.
CONTENT = ShotContent(
    mode_excitations=(
        ModeExcitation(mode=0, strength=1.0, min_frequency_hz=1.0, max_frequency_hz=120.0),
        ModeExcitation(mode=1, strength=0.6, min_frequency_hz=12.0, max_frequency_hz=80.0),
    ),
    direct_p_wave=0.4,
    head_waves=0.3,
    reflections=0.1,
    air_wave=0.2,
    quality_factor=30.0,
)
DEAD = 3
SPEC = LineFile(
    ground=DrawnGround(family=Family.GRADIENT),
    receivers=Receivers(count=12, spacing=2.0),
    record=Record(duration=1.0, sampling_frequency=500.0),
    source=Source(
        wavelet=BandWavelet(min_frequency_hz=4.0, max_frequency_hz=80.0), content=CONTENT
    ),
    noise=Noise(snr_db=200.0, bad_traces=(("dead", DEAD),)),
    seed=2,
    mode="active",
)
SAMPLING_FREQUENCY_OF_SPEC = SPEC.record.sampling_frequency


@cache
def built() -> Line:
    return make_line(SPEC)


def window_mute(raw: np.ndarray, window: np.ndarray, pad: int) -> np.ndarray:
    """`raw` from `pad` samples before each trace's window to `pad` after it (a negative `pad`
    narrows the window), 0 elsewhere."""
    first = np.rint(window[:, :1] * SAMPLING_FREQUENCY_OF_SPEC) - pad
    last = np.rint(window[:, 1:] * SAMPLING_FREQUENCY_OF_SPEC) + pad
    n = np.arange(raw.shape[1])[None, :]
    return np.where((n >= first) & (n <= last), raw, 0.0)


def scored(name: str, pad: int | None) -> MuteScore:
    """The scores of the mute of record `name` that keeps its true window widened by `pad` samples
    (None: no mute)."""
    truth = built().truth
    raw = built().records[name].amplitudes
    surface, body = truth.parts(name)
    window = truth.surface_window(name)
    muted = raw if pad is None else window_mute(raw, window, pad)
    return mute_score(raw, muted, surface, body, window, SAMPLING_FREQUENCY_OF_SPEC)


def test_parts_are_the_shot_s_surface_and_body_waves_whose_sum_is_the_clean_record() -> None:
    line = built()
    for name, stream in line.records.items():
        record = stream.amplitudes
        surface, body = line.truth.parts(name)
        shot = line.truth.shot(name)
        assert np.array_equal(surface, shot.surface) and np.array_equal(body, shot.body)
        assert surface.shape == body.shape == record.shape
        assert not surface.flags.writeable and not body.flags.writeable
        assert np.abs(surface).max() > 0 and np.abs(body).max() > 0
        alive = np.arange(len(record)) != DEAD
        peak = np.abs(record).max()
        # The record is float32: its truth within float32's rounding.
        np.testing.assert_allclose(record[alive], (surface + body)[alive], atol=1e-6 * peak)


def test_parts_refuse_a_passive_line_and_a_record_that_is_not_the_line_s() -> None:
    truth = built().truth
    with pytest.raises(ValueError, match=r"No record named '9.mseed'.*1.mseed"):
        truth.parts("9.mseed")
    passive = truth.replace(shots={}, shot_times={})
    with pytest.raises(ValueError, match="passive line has no shots"):
        passive.parts("1.mseed")


def test_the_true_window_is_a_perfect_mute_of_a_real_shot() -> None:
    for name in built().records:
        s = scored(name, 0)
        # The window holds 99 % of each trace's surface waves, and the mute removes every body
        # wave outside it.
        assert 0.99 <= s.surface_kept < 1.0
        assert s.other_removed == pytest.approx(1.0)


def test_no_mute_of_a_real_shot_keeps_everything_and_removes_nothing() -> None:
    for name in built().records:
        s = scored(name, None)
        assert s.surface_kept == pytest.approx(1.0) and s.other_removed == pytest.approx(0.0)


def test_a_narrower_mute_loses_surface_waves_and_a_wider_one_keeps_body_waves() -> None:
    for name in built().records:
        tight, true, wide = scored(name, -10), scored(name, 0), scored(name, 50)
        assert tight.surface_kept < true.surface_kept < wide.surface_kept <= 1.0
        # A narrower mute removes no less outside the window (what it also removes inside it is
        # not counted); a wider one keeps some of the body waves outside it.
        assert tight.other_removed == pytest.approx(1.0) == pytest.approx(true.other_removed)
        assert wide.other_removed < true.other_removed


def test_a_dead_trace_of_a_real_shot_is_left_out() -> None:
    line = built()
    alive = [i for i in range(SPEC.receivers.count) if i != DEAD]
    for name, stream in line.records.items():
        raw = stream.amplitudes
        assert not raw[DEAD].any()
        surface, body = line.truth.parts(name)
        window = line.truth.surface_window(name)
        muted = window_mute(raw, window, 5)
        s = mute_score(raw, muted, surface, body, window, SAMPLING_FREQUENCY_OF_SPEC)
        alone = mute_score(
            raw[alive],
            muted[alive],
            surface[alive],
            body[alive],
            window[alive],
            SAMPLING_FREQUENCY_OF_SPEC,
        )
        assert s.surface_kept < 1.0 and 0.0 < s.other_removed < 1.0  # neither perfect nor useless
        assert s.surface_kept == pytest.approx(alone.surface_kept, abs=1e-12)
        assert s.other_removed == pytest.approx(alone.other_removed, abs=1e-12)


# --- mode 0

FREQUENCIES_HZ = np.linspace(5, 50, 46)
TRUE_M_PER_S = 200 + 1_000 / FREQUENCIES_HZ


def test_mode_0_score_on_a_curve_5_percent_off() -> None:
    s = mode_0_score(FREQUENCIES_HZ, TRUE_M_PER_S * 1.05, TRUE_M_PER_S)
    # 1.05 * v / v - 1 is 0.05000000000000004 in floats: 5 % is within 5 %.
    assert s.median_error == pytest.approx(0.05) and s.within_5 == pytest.approx(1.0)


def test_mode_0_score_counts_far_off_points_in_the_share_but_not_the_median() -> None:
    off = np.full(FREQUENCIES_HZ.size, 1.01)
    off[:6] = 1.5  # 6 of 46 points far off
    s = mode_0_score(FREQUENCIES_HZ, TRUE_M_PER_S * off, TRUE_M_PER_S)
    assert s.median_error == pytest.approx(0.01)
    assert s.within_5 == pytest.approx(40 / 46)
    just_over = mode_0_score(FREQUENCIES_HZ, TRUE_M_PER_S * 1.0501, TRUE_M_PER_S)
    assert just_over.within_5 == 0.0  # just over is out


def test_mode_0_score_is_the_error_of_the_curve_over_the_truth_whichever_way_it_is_off() -> None:
    too_slow = mode_0_score(FREQUENCIES_HZ, TRUE_M_PER_S * 0.9, TRUE_M_PER_S)
    too_fast = mode_0_score(FREQUENCIES_HZ, TRUE_M_PER_S / 0.9, TRUE_M_PER_S)
    assert too_slow.median_error == pytest.approx(0.1)
    assert too_fast.median_error == pytest.approx(1 / 0.9 - 1)
    assert mode_0_score(FREQUENCIES_HZ, TRUE_M_PER_S, TRUE_M_PER_S) == Mode0Score(0.0, 1.0, 1.0)


def test_mode_0_score_leaves_out_the_points_where_either_curve_is_nan() -> None:
    velocities_m_per_s, true_m_per_s = TRUE_M_PER_S * 1.02, TRUE_M_PER_S.copy()
    velocities_m_per_s[:10] = NAN  # where nothing was picked
    true_m_per_s[40:] = NAN  # where the truth has no mode 0
    s = mode_0_score(FREQUENCIES_HZ, velocities_m_per_s, true_m_per_s)  # 30 points, all 2 % off
    assert s.median_error == pytest.approx(0.02) and s.within_5 == pytest.approx(1.0)
    wrong = velocities_m_per_s.copy()
    wrong[10:30] = TRUE_M_PER_S[10:30] * 2
    assert mode_0_score(FREQUENCIES_HZ, wrong, true_m_per_s).within_5 == pytest.approx(10 / 30)


def test_a_curve_picked_at_3_of_46_points_is_covered_at_3_of_46() -> None:
    # Right where it is picked, and picked almost nowhere: no error to show, so the error alone
    # would score it as a full curve. The share of the truth it covers does not.
    picked = [5, 20, 40]
    velocities_m_per_s = np.full(FREQUENCIES_HZ.size, NAN)
    velocities_m_per_s[picked] = TRUE_M_PER_S[picked]
    s = mode_0_score(FREQUENCIES_HZ, velocities_m_per_s, TRUE_M_PER_S)
    assert s.median_error == 0.0 and s.within_5 == 1.0
    assert s.covered == pytest.approx(3 / 46)


def test_a_full_curve_is_covered_at_1_whatever_its_error() -> None:
    assert mode_0_score(FREQUENCIES_HZ, TRUE_M_PER_S, TRUE_M_PER_S).covered == 1.0
    # Covering is not being right.
    assert mode_0_score(FREQUENCIES_HZ, TRUE_M_PER_S * 1.5, TRUE_M_PER_S).covered == 1.0


def test_an_infinite_pick_is_no_pick_neither_covered_nor_scored() -> None:
    # As a NaN: no velocity at that frequency. It is not counted as a point 100 % off.
    for no_pick in (math.inf, -math.inf, NAN):
        velocities_m_per_s = TRUE_M_PER_S * 1.02
        velocities_m_per_s[3] = no_pick
        s = mode_0_score(FREQUENCIES_HZ, velocities_m_per_s, TRUE_M_PER_S)
        assert s.covered == pytest.approx(45 / 46)
        assert s.within_5 == 1.0 and s.median_error == pytest.approx(0.02)


def test_a_nan_in_the_truth_is_not_counted_against_the_curve() -> None:
    true_m_per_s = TRUE_M_PER_S.copy()
    true_m_per_s[40:] = NAN  # no mode 0 on the last 6 of 46 points
    stopping = TRUE_M_PER_S.copy()
    stopping[40:] = NAN  # the curve stops where the truth does
    assert mode_0_score(FREQUENCIES_HZ, stopping, true_m_per_s).covered == 1.0
    # Picked where there is no truth: no more.
    assert mode_0_score(FREQUENCIES_HZ, TRUE_M_PER_S, true_m_per_s).covered == 1.0
    skipping = stopping.copy()
    skipping[:10] = NAN  # skips 10 of the 40 points the truth has
    assert mode_0_score(FREQUENCIES_HZ, skipping, true_m_per_s).covered == pytest.approx(30 / 40)


def test_mode_0_score_with_no_point_left_has_no_error() -> None:
    # A curve that picked nothing: no error to give, and none of the truth covered.
    picked_nothing = mode_0_score(FREQUENCIES_HZ, np.full(FREQUENCIES_HZ.size, NAN), TRUE_M_PER_S)
    assert math.isnan(picked_nothing.median_error) and math.isnan(picked_nothing.within_5)
    assert picked_nothing.covered == 0.0
    # No finite truth: nothing to score, and nothing to cover.
    for s in (
        mode_0_score(FREQUENCIES_HZ, TRUE_M_PER_S, np.full(FREQUENCIES_HZ.size, NAN)),
        mode_0_score(FREQUENCIES_HZ[:0], FREQUENCIES_HZ[:0], FREQUENCIES_HZ[:0]),
    ):
        assert math.isnan(s.median_error) and math.isnan(s.within_5) and math.isnan(s.covered)


def test_mode_0_score_is_refused_curves_that_are_not_at_the_same_frequencies() -> None:
    for frequencies_hz, velocities_m_per_s, true_m_per_s in (
        (FREQUENCIES_HZ, TRUE_M_PER_S[:-1], TRUE_M_PER_S),
        (FREQUENCIES_HZ, TRUE_M_PER_S, TRUE_M_PER_S[:-1]),
        (FREQUENCIES_HZ[:-1], TRUE_M_PER_S, TRUE_M_PER_S),
    ):
        with pytest.raises(ValueError, match="must be one shape"):
            mode_0_score(frequencies_hz, velocities_m_per_s, true_m_per_s)


def test_the_share_of_windows_within_5_percent_counts_their_median_errors() -> None:
    scores = [
        mode_0_score(FREQUENCIES_HZ, TRUE_M_PER_S * 1.01, TRUE_M_PER_S),
        # 5 % off, as the points are.
        mode_0_score(FREQUENCIES_HZ, TRUE_M_PER_S * 1.05, TRUE_M_PER_S),
        mode_0_score(FREQUENCIES_HZ, TRUE_M_PER_S * 1.2, TRUE_M_PER_S),
        mode_0_score(FREQUENCIES_HZ, TRUE_M_PER_S * 0.7, TRUE_M_PER_S),
    ]
    assert windows_within_5(scores) == pytest.approx(0.5)


def test_a_window_with_no_median_error_is_not_within_5_percent() -> None:
    # A window nothing was picked in is a miss, not a window left out.
    empty = mode_0_score(FREQUENCIES_HZ, np.full(FREQUENCIES_HZ.size, NAN), TRUE_M_PER_S)
    full = mode_0_score(FREQUENCIES_HZ, TRUE_M_PER_S, TRUE_M_PER_S)
    assert windows_within_5([full, empty]) == pytest.approx(0.5)
    assert windows_within_5([empty]) == 0.0


def test_a_window_is_within_5_percent_by_the_points_its_curve_holds_whatever_it_covers() -> None:
    # Within 5 % says nothing of the stretches skipped: a step that must not reward skipping
    # reads each window's `covered` beside the share.
    picked = [5, 20, 40]
    velocities_m_per_s = np.full(FREQUENCIES_HZ.size, NAN)
    velocities_m_per_s[picked] = TRUE_M_PER_S[picked]
    sparse = mode_0_score(FREQUENCIES_HZ, velocities_m_per_s, TRUE_M_PER_S)
    assert windows_within_5([sparse]) == 1.0
    assert sparse.covered == pytest.approx(3 / 46)


def test_the_share_of_no_windows_is_nan() -> None:
    assert math.isnan(windows_within_5([]))


# --- the window length


def test_length_ratio_is_1_for_the_best_length() -> None:
    assert length_ratio({9: 0.04, 13: 0.02, 17: 0.03}, chosen=13) == pytest.approx(1.0)
    assert length_ratio({9: 0.04, 13: 0.02}, chosen=9) == pytest.approx(2.0)


def test_length_ratio_when_the_best_error_is_zero() -> None:
    assert length_ratio({9: 0.0, 13: 0.02}, chosen=9) == 1.0
    assert length_ratio({9: 0.0, 13: 0.02}, chosen=13) == math.inf  # no ratio to an error of 0
    assert length_ratio({9: 0.0, 13: 0.0}, chosen=13) == 1.0  # as good as the best is the best
    assert length_ratio({9: 0.0}, chosen=9) == 1.0


def test_length_ratio_of_a_length_that_was_not_scored_is_refused_with_the_ones_that_were() -> None:
    with pytest.raises(ValueError, match=r"length 11.*9, 13, 17"):
        length_ratio({17: 0.03, 9: 0.04, 13: 0.02}, chosen=11)
    with pytest.raises(ValueError, match="length 9"):
        length_ratio({}, chosen=9)


def test_length_ratio_leaves_out_the_lengths_with_no_error() -> None:
    assert length_ratio({9: NAN, 13: 0.02, 17: 0.03}, chosen=17) == pytest.approx(1.5)
    assert math.isnan(length_ratio({9: NAN, 13: 0.02}, chosen=9))  # nothing to compare
    assert math.isnan(length_ratio({9: NAN}, chosen=9))


# --- the band and the grid

Kept = Callable[[tuple[float, float], np.ndarray], float]


def test_band_kept_counts_the_true_frequencies_inside() -> None:
    assert band_kept((10.0, 40.0), np.array([5.0, 10.0, 20.0, 40.0, 60.0])) == pytest.approx(0.6)


def test_grid_kept_counts_the_true_velocities_inside() -> None:
    inside = grid_kept((100.0, 400.0), np.array([80.0, 100.0, 250.0, 400.0, 450.0, 900.0]))
    assert inside == pytest.approx(0.5)
    assert grid_kept((100.0, 400.0), np.array([100.0, 250.0])) == 1.0
    assert grid_kept((100.0, 400.0), np.array([50.0, 450.0])) == 0.0


@pytest.mark.parametrize("kept", [band_kept, grid_kept])
def test_what_is_nan_in_the_truth_is_left_out_and_nothing_left_is_nan(kept: Kept) -> None:
    assert kept((10.0, 40.0), np.array([NAN, 20.0, 60.0, NAN])) == pytest.approx(0.5)
    for truth in (np.array([]), np.array([NAN, NAN])):
        assert math.isnan(kept((10.0, 40.0), truth))


@pytest.mark.parametrize("kept", [band_kept, grid_kept])
def test_a_range_must_run_from_low_to_high(kept: Kept) -> None:
    for backwards in ((40.0, 10.0), (NAN, 10.0), (10.0, NAN)):
        with pytest.raises(ValueError, match="low"):
            kept(backwards, np.array([20.0]))
    assert kept((20.0, 20.0), np.array([20.0, 21.0])) == pytest.approx(0.5)  # one value


# --- Vs

# 2 m at 200 m/s, 3 m at 300 m/s, then 500 m/s from 5 m down.
GROUND = VelocityModel(
    thicknesses_m=np.array([2.0, 3.0, 1_000.0]),
    shear_velocities_m_per_s=np.array([200.0, 300.0, 500.0]),
    compressional_velocities_m_per_s=np.array([500.0, 700.0, 1_200.0]),
    densities_kg_per_m3=np.array([1_800.0, 1_900.0, 2_000.0]),
    shear_velocity_stds_m_per_s=np.zeros(3),
    position=Coordinate(x_m=0.0, y_m=0.0, z_m=0.0),
)
DEPTHS_M = np.arange(0.0, 10.0, 0.1)


def true_shear_velocities_m_per_s(depths_m: np.ndarray) -> np.ndarray:
    """GROUND's Vs at `depths_m`, an interface belonging to the layer below."""
    return np.where(depths_m < 2.0, 200.0, np.where(depths_m < 5.0, 300.0, 500.0))


def test_shear_velocity_score_is_the_median_error_of_the_model_down_to_the_informed_depth() -> None:
    true_m_per_s = true_shear_velocities_m_per_s(DEPTHS_M)
    assert shear_velocity_score(DEPTHS_M, true_m_per_s * 1.1, GROUND, 8.0) == pytest.approx(0.1)
    assert shear_velocity_score(DEPTHS_M, true_m_per_s, GROUND, 8.0) == 0.0
    # |0.5 - 1|
    assert shear_velocity_score(DEPTHS_M, true_m_per_s / 2, GROUND, 8.0) == pytest.approx(0.5)


def test_shear_velocity_score_ignores_what_lies_deeper_than_the_informed_depth() -> None:
    depths_m = np.array([1.0, 3.0, 8.0, 9.0])
    # Twice the truth under 5 m.
    model_m_per_s = true_shear_velocities_m_per_s(depths_m) * np.array([1.0, 1.0, 2.0, 2.0])
    assert shear_velocity_score(depths_m, model_m_per_s, GROUND, 5.0) == 0.0
    # The errors are 0, 0, 1, 1.
    assert shear_velocity_score(depths_m, model_m_per_s, GROUND, 9.0) == pytest.approx(0.5)


def test_shear_velocity_score_counts_the_informed_depth_itself() -> None:
    # At 5 m the truth is 500 m/s, not 1_000.
    depths_m, model_m_per_s = np.array([1.0, 5.0]), np.array([200.0, 1_000.0])
    # 0 and 1: both counted.
    assert shear_velocity_score(depths_m, model_m_per_s, GROUND, 5.0) == pytest.approx(0.5)
    assert shear_velocity_score(depths_m, model_m_per_s, GROUND, 4.99) == 0.0


def test_shear_velocity_score_is_the_median_not_the_mean() -> None:
    depths_m = np.array([1.0, 1.5, 3.0, 4.0, 4.5])
    factors = np.array([1.0, 1.0, 1.0, 1.0, 3.0])  # one depth far off
    model_m_per_s = true_shear_velocities_m_per_s(depths_m) * factors
    assert shear_velocity_score(depths_m, model_m_per_s, GROUND, 5.0) == 0.0


def test_an_interface_belongs_to_the_layer_below() -> None:
    at_2_m, at_5_m = np.array([2.0]), np.array([5.0])
    # Not the 200 m/s above it.
    assert shear_velocity_score(at_2_m, np.array([300.0]), GROUND, 10.0) == 0.0
    assert shear_velocity_score(at_2_m, np.array([200.0]), GROUND, 10.0) == pytest.approx(1 / 3)
    assert shear_velocity_score(at_5_m, np.array([500.0]), GROUND, 10.0) == 0.0  # the half-space's
    assert shear_velocity_score(np.array([4.999]), np.array([300.0]), GROUND, 10.0) == 0.0


def test_shear_velocity_score_reads_the_half_space_at_any_depth_under_the_last_interface() -> None:
    depths_m = np.array([6.0, 50.0, 5_000.0])  # the half-space's thickness is ignored
    assert shear_velocity_score(depths_m, np.array([500.0, 500.0, 500.0]), GROUND, 1e6) == 0.0


def test_shear_velocity_score_leaves_out_a_depth_where_the_model_has_none() -> None:
    depths_m = np.array([1.0, 3.0, 4.0])
    model_m_per_s = np.array([NAN, 330.0, 330.0])
    assert shear_velocity_score(depths_m, model_m_per_s, GROUND, 5.0) == pytest.approx(0.1)


def test_shear_velocity_score_with_no_depth_to_score_is_nan() -> None:
    depths_m, model_m_per_s = np.array([6.0, 7.0]), np.array([500.0, 500.0])
    # All under the informed depth.
    assert math.isnan(shear_velocity_score(depths_m, model_m_per_s, GROUND, 5.0))
    assert math.isnan(shear_velocity_score(depths_m[:0], model_m_per_s[:0], GROUND, 5.0))
    assert math.isnan(shear_velocity_score(depths_m, np.full(2, NAN), GROUND, 10.0))


def test_shear_velocity_score_is_refused_depths_and_a_model_that_do_not_fit_together() -> None:
    with pytest.raises(ValueError, match="one 1D shape"):
        shear_velocity_score(DEPTHS_M, np.ones(DEPTHS_M.size - 1), GROUND, 5.0)
    with pytest.raises(ValueError, match="one 1D shape"):
        shear_velocity_score(DEPTHS_M.reshape(2, -1), np.ones(DEPTHS_M.size), GROUND, 5.0)
    with pytest.raises(ValueError, match="one 1D shape"):  # the same shape, but not 1D
        shear_velocity_score(DEPTHS_M.reshape(2, -1), np.ones((2, DEPTHS_M.size // 2)), GROUND, 5.0)
    for bad in (np.array([-0.1, 1.0]), np.array([NAN, 1.0]), np.array([math.inf, 1.0])):
        with pytest.raises(ValueError, match="depths must be finite and >= 0"):
            shear_velocity_score(bad, np.array([200.0, 200.0]), GROUND, 5.0)


def test_the_truth_s_own_ground_sampled_every_tenth_of_a_metre_scores_zero() -> None:
    ground = built().truth.column_at(10.0)
    depths_m = np.arange(0.0, 20.0, 0.1)

    def layer_shear_velocity_m_per_s(depth_m: float) -> float:
        top_m = 0.0
        for thickness_m, shear_velocity_m_per_s in zip(
            ground.thicknesses_m[:-1].tolist(),
            ground.shear_velocities_m_per_s[:-1].tolist(),
            strict=True,
        ):
            if depth_m < top_m + thickness_m:
                return shear_velocity_m_per_s
            top_m += thickness_m
        return float(ground.shear_velocities_m_per_s[-1])

    model_m_per_s = np.array(
        [layer_shear_velocity_m_per_s(depth_m) for depth_m in depths_m.tolist()]
    )
    assert len(set(model_m_per_s.tolist())) > 2  # a layered ground
    assert shear_velocity_score(depths_m, model_m_per_s, ground, 15.0) == 0.0
    assert shear_velocity_score(depths_m, model_m_per_s * 1.03, ground, 15.0) == pytest.approx(0.03)


@cache
def built_as(lateral_change: LateralChange) -> Line:
    """SPEC's line, its ground changing as `lateral_change` says."""
    return make_line(
        SPEC.replace(ground=DrawnGround(family=Family.GRADIENT, change=lateral_change))
    )


def test_mode_0_change_is_the_spread_of_the_true_mode_0_under_the_windows() -> None:
    unchanged = built()
    assert mode_0_change(unchanged.truth, unchanged.receiver_positions, 5) == pytest.approx(
        1.0, abs=1e-9
    )
    for lateral_change in (LateralChange.VARYING, LateralChange.FAULT):
        line = built_as(lateral_change)
        x_m = line.receiver_positions
        frequencies_hz = np.array([15.0])
        under = [
            line.truth.mode_0_under(x_m[i], x_m[i + 4], frequencies_hz)[0]
            for i in range(x_m.size - 4)
        ]
        change = mode_0_change(line.truth, x_m, 5)
        assert change == pytest.approx(max(under) / min(under), rel=1e-12)
        assert change >= max(under[0], under[-1]) / min(under[0], under[-1])
    assert math.isnan(
        mode_0_change(unchanged.truth, unchanged.receiver_positions, 13)
    )  # no window fits


# The yardstick's reading of an image (ridge_error), on images built with known ridges.

RIDGE_FREQUENCIES_HZ = np.linspace(10.0, 50.0, 41)
RIDGE_VELOCITIES_M_PER_S = np.linspace(100.0, 500.0, 401)
RIDGE_TRUE_M_PER_S = 300.0 - 3.0 * RIDGE_FREQUENCIES_HZ  # m/s, the true mode 0
RIDGE_TRACE_COUNT = 16  # a noise floor of 2/√16 = 0.5


def _image(*ridges: tuple[np.ndarray, float, np.ndarray | None]) -> WindowImage:
    """An image of `ridges` (each its velocities by frequency, height, and the frequencies it
    holds: None, all), 5 m/s wide, over a level 0.05."""
    values = np.full((RIDGE_FREQUENCIES_HZ.size, RIDGE_VELOCITIES_M_PER_S.size), 0.05)
    for velocity_m_per_s, height, where in ridges:
        held = np.ones(RIDGE_FREQUENCIES_HZ.size, bool) if where is None else where
        bump = height * np.exp(
            -(((RIDGE_VELOCITIES_M_PER_S[None, :] - velocity_m_per_s[:, None]) / 5.0) ** 2)
        )
        values = np.where(held[:, None], np.maximum(values, bump), values)
    return WindowImage(
        frequencies_hz=RIDGE_FREQUENCIES_HZ,
        velocities_m_per_s=RIDGE_VELOCITIES_M_PER_S,
        energies=values,
        trace_count=RIDGE_TRACE_COUNT,
    )


def test_the_yardstick_reads_the_slowest_ridge_above_the_noise() -> None:
    half = RIDGE_FREQUENCIES_HZ < 30.0
    on_truth = (RIDGE_TRUE_M_PER_S, 0.8, None)
    # A ridge on the truth: no error.
    assert ridge_error(_image(on_truth), RIDGE_TRUE_M_PER_S, RIDGE_FREQUENCIES_HZ) == 0.0
    # A slower ridge above the noise floor over half the band: it is read there, an error of 1/2.
    slower = (RIDGE_TRUE_M_PER_S - 60.0, 0.7, half)
    assert ridge_error(
        _image(on_truth, slower), RIDGE_TRUE_M_PER_S, RIDGE_FREQUENCIES_HZ
    ) == pytest.approx(half.mean())
    # The same slower ridge under the floor is not read.
    assert (
        ridge_error(
            _image(on_truth, (RIDGE_TRUE_M_PER_S - 60.0, 0.3, half)),
            RIDGE_TRUE_M_PER_S,
            RIDGE_FREQUENCIES_HZ,
        )
        == 0.0
    )
    # No image: 1; no finite truth: NaN.
    assert ridge_error(None, RIDGE_TRUE_M_PER_S, RIDGE_FREQUENCIES_HZ) == 1.0
    assert math.isnan(
        ridge_error(
            _image(on_truth), np.full(RIDGE_FREQUENCIES_HZ.size, np.nan), RIDGE_FREQUENCIES_HZ
        )
    )


def test_the_yardstick_counts_only_the_frequencies_the_truth_holds() -> None:
    # The truth missing over the first third, the ridge only over the middle third: 1/2 of the
    # frequencies the truth holds are missed.
    first, middle = (
        RIDGE_FREQUENCIES_HZ < 23.0,
        (RIDGE_FREQUENCIES_HZ >= 23.0) & (RIDGE_FREQUENCIES_HZ < 37.0),
    )
    true_m_per_s = np.where(first, np.nan, RIDGE_TRUE_M_PER_S)
    error = ridge_error(
        _image((RIDGE_TRUE_M_PER_S, 0.8, middle)), true_m_per_s, RIDGE_FREQUENCIES_HZ
    )
    held = ~first
    assert error == pytest.approx(1 - (middle & held).sum() / held.sum())

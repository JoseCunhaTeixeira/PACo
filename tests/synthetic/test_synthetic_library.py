"""The synthetic library (paco.synthetic.library): its 260 seeded lines, drawn in the ranges the
plan gives and in the ones the module chooses where the plan is silent, and the smoke set drawn from
it. Each is a line's file of synthlines (LineFile), its ground drawn."""

import hashlib
import json
import math
from collections import Counter
from enum import Enum
from functools import cache
from itertools import product
from typing import Any

import numpy as np
import pytest
from sigpipe.algorithms.forward.families import Family
from sigpipe.algorithms.forward.waveform.modal.paths import GRID_FREQUENCIES_HZ
from sigpipe.algorithms.forward.waveform.modal.shots import AIR_HIGH_PASS_FREQUENCY_HZ
from sigpipe.objects.forward.modeling import ModeExcitation, PassiveField, ShotContent
from sigpipe.objects.forward.wavelet import BandWavelet
from sigpipe.objects.grounds.ground import LateralChange
from sigpipe.objects.model import Model
from sigpipe.pipelines.steps.forward import BAD_KINDS
from synthlines.config import DrawnGround, LineFile, Noise, Receivers, Record, Shots, Source
from synthlines.lines import Line, make_line

from paco.synthetic import library as library_module
from paco.synthetic.library import drawn, library, line_span_m, smoke

SPECS = library()
ACTIVE = [s for s in SPECS if s.mode == "active"]
PASSIVE_ACTIVE = [s for s in SPECS if s.mode == "passive-active"]
PASSIVE = [s for s in SPECS if s.mode == "passive"]
SHOT_LINES = ACTIVE + PASSIVE_ACTIVE
MODES = ("active", "passive-active", "passive")
# Mode 0 excited over every frequency of GRID: the wavelet alone shapes it.
MODE_0 = ModeExcitation(
    mode=0,
    strength=1.0,
    min_frequency_hz=float(GRID_FREQUENCIES_HZ[0]),
    max_frequency_hz=float(GRID_FREQUENCIES_HZ[-1]),
)


def family(file: LineFile) -> Family:
    return drawn(file).family


def lateral_change(file: LineFile) -> LateralChange:
    return drawn(file).change


def angle_between_degrees(first_degrees: float, second_degrees: float) -> float:
    """The angle (degrees, 0 to 180) between two directions (degrees)."""
    return abs((first_degrees - second_degrees + 180.0) % 360.0 - 180.0)


def estimated_time_s(file: LineFile) -> float:
    return library_module._estimated_time_s(file)  # pyright: ignore[reportPrivateUsage]


def changed(file: LineFile, **changes: Any) -> LineFile:  # noqa: ANN401
    """`file` with `changes`, a section's key written section__key."""
    sections: dict[str, dict[str, Any]] = {}
    top: dict[str, Any] = {}
    for key, value in changes.items():
        section, _, name = key.partition("__")
        if name:
            sections.setdefault(section, {})[name] = value
        else:
            top[key] = value
    edited = {name: getattr(file, name).replace(**values) for name, values in sections.items()}
    return file.replace(**top, **edited)


def plain(value: object) -> bool:
    """Whether `value` is made of Python's own values (and enums) only, no numpy scalar."""
    if isinstance(value, tuple):
        return all(plain(item) for item in value)
    if isinstance(value, Model):
        return all(plain(getattr(value, name)) for name in type(value).model_fields)
    return isinstance(value, Enum) or type(value).__module__ in ("builtins", "pathlib")


# The set.


def test_library_is_fixed_and_covers_every_case() -> None:
    specs = library()
    assert specs == library() and len(specs) == 260
    assert {family(s) for s in specs} == set(Family)
    assert {lateral_change(s) for s in specs} == set(LateralChange)
    assert {s.mode for s in specs} == {"active", "passive-active", "passive"}
    assert any(s.source.content.air_wave > 0 for s in specs) and any(
        s.noise.max_trigger_error > 0 for s in specs
    )


def test_the_library_holds_180_active_40_passive_active_and_40_passive_lines() -> None:
    assert Counter(s.mode for s in SPECS) == {"active": 180, "passive-active": 40, "passive": 40}
    assert all((s.field is not None) == (s.mode == "passive") for s in SPECS)


def test_every_mode_holds_every_family_and_lateral_change() -> None:
    cases = set(product(Family, LateralChange))
    for mode in MODES:
        lines = [s for s in SPECS if s.mode == mode]
        assert {(family(s), lateral_change(s)) for s in lines} == cases
        families = Counter(family(s) for s in lines)
        assert max(families.values()) - min(families.values()) <= 1  # each family as often


def test_about_one_line_in_eight_is_unchanged() -> None:
    # The others vary along the line, alone or with a fault or a channel in it.
    assert 0.10 <= sum(lateral_change(s) is LateralChange.NONE for s in SPECS) / len(SPECS) <= 0.16
    varied = Counter(
        lateral_change(s) for s in SPECS if lateral_change(s) is not LateralChange.NONE
    )
    assert set(varied) == {LateralChange.VARYING, LateralChange.FAULT, LateralChange.CHANNEL}


def test_every_line_is_one_of_its_own_made_of_python_values() -> None:
    assert len(set(SPECS)) == 260 and len({s.seed for s in SPECS}) == 260
    assert all(plain(file) for file in SPECS)
    assert all(isinstance(s.ground, DrawnGround) for s in SPECS)


# The fingerprint.

# The sha256 of the lines' files as JSON (every key of the 260, one line each): the library is a
# fixed set its scores are tracked on, so a change to its draws, from this module or from numpy's
# generator, must fail here and be pinned anew on purpose. Pinned under numpy PINNED_NUMPY when the
# library moved onto synthlines' files, its 260 lines then compared key by key with the old
# generator's specs, all equal (the set last redrawn with lines varying along them, shots between
# receivers on half of them and Q drawn per line); pinned again each time synthlines' files gain
# fields, the 260 then compared key by key with the ones before, equal but those fields at their
# defaults (last: the receivers' positions, the record's quantity, the wavelet's kind and
# SPECFEM2D's options, which a modal line does not use); and each time keys were named in full
# (the ground's change and water_table_depth, the receivers' spacing, the record's duration and
# sampling_frequency, the wavelet's min_frequency and max_frequency, the content's
# mode_excitations, direct_p_wave and quality_factor; then the noise's min_frequency,
# max_frequency, burst_count, spike_count, traffic_strength, min_trigger_error and
# max_trigger_error, and the field's, sigpipe's PassiveField: source_count, min_distance,
# max_distance, azimuth_spread_degrees, azimuth_degrees, min_frequency and max_frequency), the 260
# then compared with the ones before, equal value by value: the old keys rebuilt from the new ones
# gave the old digest, cf6356a5, each time. Last pinned when the specfem2d settings became
# sigpipe's Specfem2D, named in full (geometry, absorbing_boundary, time_step, pml_element_count,
# max_pml_stretching, bulk_quality_factor, standard_linear_solid_count, source_type,
# par_file_entries): the 260 without them equal to the ones before, and theirs the same defaults.
FINGERPRINT = "539e7e4f6b9b7c94f30e2dd599e88a31b0df31e0cd2ccf5f0c3f1d64fba08911"
PINNED_NUMPY = "2.5.3"


def test_the_library_is_the_set_that_was_pinned() -> None:
    digest = hashlib.sha256("\n".join(s.model_dump_json() for s in SPECS).encode()).hexdigest()
    assert digest == FINGERPRINT, (
        f"The library's lines are not the pinned set (they hash to {digest}; numpy "
        f"{np.__version__} now, {PINNED_NUMPY} when pinned). A change to a range or to the order of "
        "the draws is deliberate: pin the new digest, and time the 260 lines again (the heaviest must "
        "stay under 3 minutes and 4 GB); one from a numpy upgrade means its generator's draws "
        "changed, and the set the scores are tracked on with them."
    )


# The geometry.


def test_the_geometry_is_drawn_in_the_plans_ranges() -> None:
    spacings_m, receiver_counts = {0.5, 1, 1.5, 2, 3, 5}, {24, 48, 72, 96}
    sampling_frequencies_hz = {500, 1_000, 2_000}
    assert {s.receivers.spacing for s in SPECS} == spacings_m
    assert {s.receivers.count for s in SPECS} == receiver_counts
    assert {s.record.sampling_frequency for s in SPECS} == sampling_frequencies_hz
    # The passive lines' band ends by 60 Hz.
    assert {s.record.sampling_frequency for s in PASSIVE} <= {500, 1_000}
    for s in SPECS:
        low_s, high_s = (60, 300) if s.mode == "passive" else (1, 4)
        assert low_s <= s.record.duration <= high_s


def test_a_shot_record_is_long_enough_for_slow_waves_to_cross_the_line_where_4_s_allows() -> None:
    for s in SHOT_LINES:
        assert s.record.duration >= min(4.0, line_span_m(s) / 100.0)
    # ... and is no longer than it must be on the lines that are short.
    assert any(s.record.duration < 2.0 for s in SHOT_LINES) and any(
        s.record.duration == 4.0 for s in SHOT_LINES
    )


def test_shot_lines_are_shot_every_one_to_eight_spacings_half_between() -> None:
    assert {s.shots.every for s in SHOT_LINES} == {1, 2, 3, 4, 6, 8}
    assert all(s.shots == Shots() for s in PASSIVE)
    assert 0.4 <= sum(s.shots.between for s in SHOT_LINES) / len(SHOT_LINES) <= 0.6
    for every in (1, 8):  # both placements at the densest and at the sparsest
        assert {s.shots.between for s in SHOT_LINES if s.shots.every == every} == {True, False}


def test_the_quality_factor_is_drawn_per_line_in_its_range() -> None:
    # Log-uniform, rounded to 0.1: from 10 to 60 on shot lines, from 30 to 60 on passive lines.
    shot_factors = [s.source.content.quality_factor for s in SHOT_LINES]
    passive_factors = [s.source.content.quality_factor for s in PASSIVE]
    assert all(10 <= q <= 60 and round(q, 1) == q for q in shot_factors)
    assert all(30 <= q <= 60 and round(q, 1) == q for q in passive_factors)
    assert min(shot_factors) < 12 and max(shot_factors) > 50 and len(set(shot_factors)) > 100
    below = sum(q < math.sqrt(10 * 60) for q in shot_factors)
    assert 0.4 < below / len(shot_factors) < 0.6  # log-uniform
    assert min(passive_factors) < 35 and max(passive_factors) > 55


# The content.


def test_the_content_is_drawn_in_the_plans_ranges() -> None:
    for s in SHOT_LINES:
        c = s.source.content
        assert 0.05 <= c.direct_p_wave <= 0.8 and 0 <= c.head_waves <= 0.6
        assert 0 <= c.reflections <= 0.2 and 0 <= c.air_wave <= 0.5
    for attribute in ("head_waves", "reflections", "air_wave"):  # none on a line in four, about
        values = [getattr(s.source.content, attribute) for s in SHOT_LINES]
        assert 0.1 < values.count(0.0) / len(values) < 0.4 and max(values) > 0


def test_mode_0_is_excited_over_grid_and_modes_1_and_2_over_the_wavelets_high_bands() -> None:
    for s in SHOT_LINES:
        mode_0, *higher = s.source.content.mode_excitations
        assert mode_0 == MODE_0  # the wavelet alone shapes it
        modes = [excited.mode for excited in higher]
        # No mode above mode 2: the modes' cache holds no more curves of the longest line.
        assert modes == sorted(set(modes)) and set(modes) <= {1, 2}
        for excited in higher:
            assert 0 < excited.strength <= 1.2
            assert (
                0
                < excited.min_frequency_hz
                < excited.max_frequency_hz
                <= s.source.wavelet.max_frequency_hz
            )
    for mode in (1, 2):
        strengths = [
            excited.strength
            for s in SHOT_LINES
            for excited in s.source.content.mode_excitations
            if excited.mode == mode
        ]
        assert 0.4 * len(SHOT_LINES) < len(strengths) < 0.9 * len(SHOT_LINES)
        assert min(strengths) < 0.2 and max(strengths) > 1.0


def test_the_wavelet_and_the_record_fit_each_other() -> None:
    for s in SHOT_LINES:
        wavelet = s.source.wavelet
        assert 2 <= wavelet.min_frequency_hz <= 10 and 40 <= wavelet.max_frequency_hz <= 66.6
        # Its top edge ends inside GRID, where the modes are known: the surface waves hold all
        # of it, and start at their arrival (see sigpipe's modal_shot).
        assert wavelet.highest_frequency_hz <= GRID_FREQUENCIES_HZ[-1]
        # The shot's own checks: the Nyquist frequency over the wavelet's top edge, an air wave's
        # high pass under the wavelet.
        assert s.record.sampling_frequency / 2 >= wavelet.highest_frequency_hz
        assert (
            s.source.content.air_wave == 0 or wavelet.max_frequency_hz > AIR_HIGH_PASS_FREQUENCY_HZ
        )


def test_a_passive_line_s_content_is_mode_0_alone_and_holds_no_shot() -> None:
    # Its field's sources excite mode 0 and mode 1 whatever its content says: the content gives its
    # Q.
    for s in PASSIVE:
        content = s.source.content
        assert content.mode_excitations == (MODE_0,)
        assert (content.direct_p_wave, content.head_waves) == (0.0, 0.0)
        assert (content.reflections, content.air_wave) == (0.0, 0.0)
        assert (s.noise.min_trigger_error, s.noise.max_trigger_error) == (0.0, 0.0)


# The noise.


def test_the_noise_is_drawn_in_the_plans_ranges() -> None:
    noises = [s.noise for s in SPECS]
    assert {n.snr_db for n in noises} == {10, 20, 40}
    assert {n.burst_count for n in noises} == {0, 1, 2, 3}
    assert {n.spike_count for n in noises} == {0, 1, 2, 3}
    assert {len(n.bad_traces) for n in noises} == {0, 1, 2, 3}
    assert {kind for n in noises for kind, _ in n.bad_traces} == set(BAD_KINDS)
    for s in SPECS:
        receivers = [receiver for _, receiver in s.noise.bad_traces]
        assert len(set(receivers)) == len(receivers) and all(
            0 <= r < s.receivers.count for r in receivers
        )
        assert s.noise.traffic_strength == 0 or 0.5 <= s.noise.traffic_strength <= 3


def test_traffic_and_trigger_errors_come_on_a_line_in_four_and_three() -> None:
    assert 0.15 < sum(s.noise.traffic_strength > 0 for s in SPECS) / len(SPECS) < 0.35
    triggered = sum(s.noise.max_trigger_error > 0 for s in SHOT_LINES)
    assert 0.25 < triggered / len(SHOT_LINES) < 0.42


def test_noise_is_white_on_about_two_lines_in_three_and_band_limited_on_the_rest() -> None:
    banded = [s for s in SPECS if s.noise.min_frequency is not None]
    assert 0.25 < len(banded) / len(SPECS) < 0.42
    for mode in MODES:  # both kinds in every mode
        lows_hz = [s.noise.min_frequency for s in SPECS if s.mode == mode]
        assert None in lows_hz and any(low_hz is not None for low_hz in lows_hz)
    for s in banded:
        low_hz, high_hz = s.noise.min_frequency, s.noise.max_frequency
        assert low_hz is not None and high_hz is not None  # both edges or neither
        assert 1 <= low_hz <= 20 and 5 - 1e-9 <= high_hz - low_hz <= 40 + 1e-9  # machinery, wind
        assert high_hz < s.record.sampling_frequency / 2


def test_trigger_errors_are_1_to_20_ms_constant_or_varying_from_shot_to_shot() -> None:
    errors_s = [
        (s.noise.min_trigger_error, s.noise.max_trigger_error)
        for s in SHOT_LINES
        if s.noise.max_trigger_error > 0
    ]
    assert all(0.001 <= least_s <= most_s <= 0.020 for least_s, most_s in errors_s)
    assert any(least_s == most_s for least_s, most_s in errors_s) and any(
        least_s < most_s for least_s, most_s in errors_s
    )


# The passive fields.


def test_passive_fields_are_drawn_in_the_plans_ranges() -> None:
    fields = [s.field for s in PASSIVE if s.field is not None]
    assert len(fields) == 40
    assert all(
        50 <= f.source_count <= 400 and 30 <= f.azimuth_spread_degrees <= 360 for f in fields
    )
    assert max(f.source_count for f in fields) > 200
    assert min(f.azimuth_spread_degrees for f in fields) < 90
    for s in PASSIVE:
        assert s.field is not None
        low_hz, high_hz = s.field.min_frequency_hz, s.field.max_frequency_hz
        assert (
            1 <= low_hz <= 5 and 20 <= high_hz <= 60 and high_hz < s.record.sampling_frequency / 2
        )
        assert float(GRID_FREQUENCIES_HZ[0]) <= low_hz < high_hz <= float(GRID_FREQUENCIES_HZ[-1])


def test_a_passive_field_lies_far_beyond_the_line() -> None:
    for s in PASSIVE:
        assert s.field is not None
        nearest_m, farthest_m = s.field.min_distance_m, s.field.max_distance_m
        assert nearest_m >= max(100.0, line_span_m(s))
        assert 2 * nearest_m <= farthest_m <= 4 * nearest_m + 1


def test_every_passive_field_covers_the_lines_axis() -> None:
    """A field missing the axis shows c / cos(theta) in its correlations, not mode 0."""
    narrow = 0
    for s in PASSIVE:
        assert s.field is not None
        spread_degrees, azimuth_degrees = s.field.azimuth_spread_degrees, s.field.azimuth_degrees
        if spread_degrees < 180:
            narrow += 1
            nearest_end_degrees = min(
                angle_between_degrees(azimuth_degrees, 0.0),
                angle_between_degrees(azimuth_degrees, 180.0),
            )
            assert nearest_end_degrees <= spread_degrees / 2
    assert narrow >= 5  # the test holds something


# The smoke set.


def test_smoke_set_is_a_subset() -> None:
    assert set(smoke()) <= set(library()) and len(smoke()) == 12


def test_the_smoke_set_covers_every_family_lateral_change_mode_and_traffic_and_is_the_same() -> (
    None
):
    chosen = smoke()
    assert smoke() == chosen and len(set(chosen)) == 12
    assert {family(s) for s in chosen} == set(Family)
    assert {lateral_change(s) for s in chosen} == set(LateralChange)
    assert {s.mode for s in chosen} == set(MODES)
    assert any(s.noise.traffic_strength > 0 for s in chosen)  # a smoke line hears a vehicle


def test_the_smoke_set_covers_both_shot_placements() -> None:
    assert {s.shots.between for s in smoke() if s.mode != "passive"} == {True, False}


def test_the_smoke_lines_are_at_least_40_m_long() -> None:
    # An array of 11.5 m (the shortest) resolves no ridge below about 20 Hz.
    assert all(line_span_m(s) >= 40.0 for s in smoke())
    assert any(line_span_m(s) < 40.0 for s in SPECS)


def test_the_smoke_lines_are_light_and_come_in_the_librarys_order() -> None:
    chosen = smoke()
    assert all(estimated_time_s(s) < 3.0 for s in chosen)  # each makes in a few seconds
    assert [s for s in SPECS if s in chosen] == list(chosen)


# The smoke set, pinned: later steps' fast tests and the user's sheets are built on its lines, and
# smoke() picks them with a fitted cost model (_estimated_time_s) that a re-fit could move. Their indices
# in the library, and a digest of what make_line draws for them (the ground, the shots' places and
# times), which the files' fingerprint does not pin: the ground is drawn again until the core finds
# mode 0 on it, and the shots are placed and timed inside make_line. The records' bytes are not
# pinned: they are not the same from one machine's floats to another's. Pinned anew when the lines
# moved onto synthlines, whose end shots and trigger errors draw from streams of their own (the
# grounds are the old ones: synthlines' tests compare them); and each time the grounds' fields were
# renamed, by sigpipe's columns and then in full, and when sigpipe's grounds took them over (the
# ground's change, change_start, change_end and water_table_depth, a variation's span, the
# truth's source_positions: the same draws, the old keys rebuilt from the new ones gave the old
# digest, df01e668).
SMOKE_INDICES = [13, 21, 26, 51, 81, 134, 138, 163, 181, 194, 204, 243]
SMOKE_DRAWS = "94743b326b5f403e651bbd0625bd408374adcf8fe1decb15e877cf3d774fb234"


@cache
def smoke_lines() -> tuple[Line, ...]:
    return tuple(make_line(file) for file in smoke())


def drawn_by(line: Line) -> str:
    """What make_line drew for `line`, as JSON: its ground, its shots' places and times."""
    truth = line.truth
    return truth.ground.model_dump_json() + json.dumps([truth.source_positions, truth.shot_times])


def test_the_smoke_set_is_the_set_that_was_pinned() -> None:
    indices = [SPECS.index(s) for s in smoke()]
    assert indices == SMOKE_INDICES, (
        f"smoke() picks other lines ({indices}): a change to the cost model or to the traits it "
        "covers is deliberate, and the sets later steps are built on move with it: pin them anew."
    )


def test_what_the_smoke_lines_draw_is_what_was_pinned() -> None:
    digest = hashlib.sha256("\n".join(map(drawn_by, smoke_lines())).encode()).hexdigest()
    assert digest == SMOKE_DRAWS, (
        f"The smoke lines draw other grounds, shots or trigger errors (they hash to {digest}): a "
        "change to make_line's draws or to the core's verdicts on the grounds moves them."
    )


def test_each_smoke_line_is_made_as_its_spec_says() -> None:
    for file, line in zip(smoke(), smoke_lines(), strict=True):
        shot_records = 0 if file.mode == "passive" else 2 + len(file.interior_shots())
        assert len(line.records) == max(1, shot_records)
        assert len(line.truth.source_positions) == shot_records
        samples = round(file.record.duration * file.record.sampling_frequency)
        for stream in line.records.values():
            assert stream.amplitudes.shape == (file.receivers.count, samples)
            assert np.isfinite(stream.amplitudes).all()


# What a line costs to make.

# Heavy lines of the ranges: 96 receivers 5 m apart, 2 kHz, 4 s, mode 0 to mode 2 with every body
# wave, a gradient ground; timed four at a time once the core scanned every period, on threads. The
# estimate, fitted on the library's own times before that, is within a factor 2 of them.
HEAVY = LineFile(
    ground=DrawnGround(family=Family.GRADIENT, change=LateralChange.VARYING),
    receivers=Receivers(count=96, spacing=5.0),
    shots=Shots(every=8),
    record=Record(duration=4.0, sampling_frequency=2_000.0),
    source=Source(
        wavelet=BandWavelet(min_frequency_hz=5.0, max_frequency_hz=80.0),
        content=ShotContent(
            mode_excitations=(
                ModeExcitation(mode=0, strength=1.0, min_frequency_hz=5.0, max_frequency_hz=80.0),
                ModeExcitation(mode=1, strength=0.8, min_frequency_hz=15.0, max_frequency_hz=70.0),
                ModeExcitation(mode=2, strength=0.6, min_frequency_hz=30.0, max_frequency_hz=80.0),
            ),
            direct_p_wave=0.5,
            head_waves=0.3,
            reflections=0.1,
            air_wave=0.2,
        ),
    ),
    noise=Noise(burst_count=2, spike_count=1),
    seed=1,
    mode="active",
)
HEAVY_PASSIVE = changed(
    HEAVY,
    mode="passive",
    shots=Shots(),
    record__duration=300.0,
    field=PassiveField(
        source_count=400,
        min_distance_m=500.0,
        max_distance_m=1_500.0,
        azimuth_spread_degrees=360.0,
        azimuth_degrees=0.0,
        min_frequency_hz=2.0,
        max_frequency_hz=60.0,
    ),
)


@pytest.mark.parametrize(
    ("file", "measured_time_s"),
    [
        (HEAVY, 42.2),  # a varying line of 13 shots
        (changed(HEAVY, shots__every=4), 55.6),  # of 25 shots
        (changed(HEAVY, ground__change=LateralChange.FAULT), 39.6),  # with a fault, of 13 shots
        (HEAVY_PASSIVE, 85.1),  # a passive line of 300 s from 400 sources over 2 to 60 Hz
    ],
)
def test_the_estimate_follows_the_times_measured_on_the_heaviest_lines_within_a_factor_of_2(
    file: LineFile, measured_time_s: float
) -> None:
    assert measured_time_s / 2 < estimated_time_s(file) < measured_time_s * 2


def test_a_vehicle_a_mode_and_a_shot_each_cost_more() -> None:
    light = changed(
        HEAVY, receivers__count=24, shots__every=None, ground__change=LateralChange.NONE
    )
    assert estimated_time_s(changed(light, noise__traffic_strength=1.0)) > estimated_time_s(light)
    assert estimated_time_s(changed(light, shots__every=4)) > estimated_time_s(light)
    only_mode_0 = ShotContent(
        mode_excitations=(
            ModeExcitation(mode=0, strength=1.0, min_frequency_hz=5.0, max_frequency_hz=80.0),
        ),
        direct_p_wave=0.5,
    )
    assert estimated_time_s(changed(light, source__content=only_mode_0)) < estimated_time_s(light)


def test_no_line_is_estimated_to_take_more_than_three_minutes_to_make() -> None:
    # The estimate falls short by up to 2.1 times on the heaviest lines (196 s measured for 95 s
    # estimated, four lines at a time): 100 s estimated is about three minutes.
    assert max(estimated_time_s(s) for s in SPECS) < 100.0

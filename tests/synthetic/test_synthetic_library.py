"""The synthetic library (paco.synthetic.library): its 180 seeded profiles, drawn in the ranges the
plan gives and in the ones the module chooses where the plan is silent, and the smoke set drawn from
it. Each is a ProfileSpec; `describe` makes its profile's description, its ground drawn. The tests
check the descriptions the library draws, not their records: SPECFEM2D models them at the
synthetic-data step."""

import hashlib
import json
import math
from collections import Counter
from enum import Enum
from functools import cache
from itertools import product
from pathlib import Path
from statistics import median

import numpy as np
from sigpipe.applications.profile.modeling import (
    ChangingGround,
    ProfileDescription,
    Receivers,
    ShotSource,
    receiver_positions_m,
)
from sigpipe.objects.forward.modeling import Specfem2D
from sigpipe.objects.forward.noises import BAD_KINDS
from sigpipe.objects.grounds.ground import LateralChange
from sigpipe.objects.model import Model

from paco.synthetic import library as library_module
from paco.synthetic.families import GRID_FREQUENCIES_HZ, Family
from paco.synthetic.library import (
    ProfileSpec,
    describe,
    library,
    profile_span_m,
    sheet_window_receiver_count,
    smoke,
)
from paco.synthetic.truth import profile_truth

SPECS = library()


def work(spec: ProfileSpec) -> float:
    return library_module._work(spec)  # pyright: ignore[reportPrivateUsage]


@cache
def smoke_descriptions() -> tuple[ProfileDescription, ...]:
    """The descriptions of the smoke profiles, in their order (drawing a ground takes seconds)."""
    return tuple(describe(spec) for spec in smoke())


def plain(value: object) -> bool:
    """Whether `value` is made of Python's own values (and enums) only, no numpy scalar."""
    if isinstance(value, tuple):
        return all(plain(item) for item in value)
    if isinstance(value, Model):
        return all(plain(getattr(value, name)) for name in type(value).model_fields)
    return isinstance(value, Enum) or type(value).__module__ in ("builtins", "pathlib")


def floats_out(value: object, floats: list[float]) -> object:
    """`value` (JSON's) with each of its floats taken out, in order, into `floats`."""
    if isinstance(value, dict):
        return {key: floats_out(item, floats) for key, item in value.items()}
    if isinstance(value, list):
        return [floats_out(item, floats) for item in value]
    if isinstance(value, float):
        floats.append(value)
        return float
    return value


# The set.


def test_library_is_fixed_and_covers_every_case() -> None:
    specs = library()
    assert specs == library() and len(specs) == 180
    assert {s.family for s in specs} == set(Family)
    assert {s.change for s in specs} == set(LateralChange)
    assert any(s.noise.max_trigger_error_s > 0 for s in specs)


def test_the_library_holds_every_family_and_lateral_change() -> None:
    assert {(s.family, s.change) for s in SPECS} == set(product(Family, LateralChange))
    families = Counter(s.family for s in SPECS)
    assert max(families.values()) - min(families.values()) <= 1  # each family as often


def test_about_one_profile_in_nine_is_unchanged() -> None:
    # The others vary along the profile, alone or with a fault or a channel in it.
    assert 0.10 <= sum(s.change is LateralChange.NONE for s in SPECS) / len(SPECS) <= 0.14
    varied = Counter(s.change for s in SPECS if s.change is not LateralChange.NONE)
    assert set(varied) == {LateralChange.VARYING, LateralChange.FAULT, LateralChange.CHANNEL}


def test_every_profile_is_one_of_its_own_made_of_python_values() -> None:
    assert len(set(SPECS)) == 180 and len({s.seed for s in SPECS}) == 180
    assert all(plain(spec) for spec in SPECS)


# The fingerprint.

# The sha256 of the profiles' specs as JSON (one line each): the library is a fixed set its scores
# are tracked on, so a change to its draws, from this module or from numpy's generator, must fail
# here and be pinned anew on purpose. Pinned under numpy PINNED_NUMPY when the library moved onto
# sigpipe's profile descriptions: 180 active profiles, no passive profile, modal content or traffic
# (their draws gone, every value after them drawn anew), its Q drawn as before (log-uniform, 10 to
# 60); pinned anew when sigpipe's shots gained their depths (depths_m, None: on the surface), the
# draws the same (without it, the specs hash to the digest before, 7a0b4825...), and when they
# gained their end shots' spacings (end_spacing_count, None: drawn 1 to 10, as before; 384d0225...).
FINGERPRINT = "89ba68309520197ded4012379f11ec2397cbff64e52ffefa10f7224583647d14"
PINNED_NUMPY = "2.5.3"


def test_the_library_is_the_set_that_was_pinned() -> None:
    digest = hashlib.sha256("\n".join(s.model_dump_json() for s in SPECS).encode()).hexdigest()
    assert digest == FINGERPRINT, (
        f"The library's profiles are not the pinned set (they hash to {digest}; numpy "
        f"{np.__version__} now, {PINNED_NUMPY} when pinned). A change to a range or to the order of "
        "the draws is deliberate: pin the new digest; one from a numpy upgrade means its "
        "generator's draws changed, and the set the scores are tracked on with them."
    )


# The geometry.


def test_the_geometry_is_drawn_in_the_plans_ranges() -> None:
    spacings_m, receiver_counts = {0.5, 1, 1.5, 2, 3, 5}, {24, 48, 72, 96}
    sampling_frequencies_hz = {500, 1_000, 2_000}
    assert {s.spacing_m for s in SPECS} == spacings_m
    assert {s.receiver_count for s in SPECS} == receiver_counts
    assert {s.record.sampling_frequency_hz for s in SPECS} == sampling_frequencies_hz
    assert all(1 <= s.record.duration_s <= 4 for s in SPECS)
    assert all(s.record.quantity == "displacement" for s in SPECS)


def test_a_shot_record_is_long_enough_for_slow_waves_to_cross_the_profile_where_4_s_allows() -> (
    None
):
    for s in SPECS:
        assert s.record.duration_s >= min(4.0, profile_span_m(s) / 100.0)
    # ... and is no longer than it must be on the profiles that are short.
    assert any(s.record.duration_s < 2.0 for s in SPECS) and any(
        s.record.duration_s == 4.0 for s in SPECS
    )


def test_the_profiles_are_shot_every_one_to_eight_spacings_half_between() -> None:
    assert {s.shots.every for s in SPECS} == {1, 2, 3, 4, 6, 8}
    assert 0.4 <= sum(s.shots.between for s in SPECS) / len(SPECS) <= 0.6
    for every in (1, 8):  # both placements at the densest and at the sparsest
        assert {s.shots.between for s in SPECS if s.shots.every == every} == {True, False}


def test_the_quality_factor_is_drawn_per_profile_in_its_range() -> None:
    # Log-uniform, rounded to 0.1, from 10 to 60.
    factors = [s.quality_factor for s in SPECS]
    assert all(10 <= q <= 60 and round(q, 1) == q for q in factors)
    assert min(factors) < 12 and max(factors) > 50 and len(set(factors)) > 100
    below = sum(q < math.sqrt(10 * 60) for q in factors)
    assert 0.4 < below / len(factors) < 0.6  # log-uniform


def test_the_wavelet_and_the_record_fit_each_other() -> None:
    for s in SPECS:
        wavelet = s.wavelet
        assert 2 <= wavelet.min_frequency_hz <= 10 and 40 <= wavelet.max_frequency_hz <= 66.6
        # Its top edge ends inside GRID, where the truth's modes are known.
        assert wavelet.highest_frequency_hz <= GRID_FREQUENCIES_HZ[-1]
        # The Nyquist frequency over the wavelet's top edge.
        assert s.record.sampling_frequency_hz / 2 >= wavelet.highest_frequency_hz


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
            0 <= r < s.receiver_count for r in receivers
        )
        assert not s.noise.clean and s.noise.draw == 0


def test_trigger_errors_come_on_a_profile_in_three() -> None:
    triggered = sum(s.noise.max_trigger_error_s > 0 for s in SPECS)
    assert 0.25 < triggered / len(SPECS) < 0.42


def test_noise_is_white_on_about_two_profiles_in_three_and_band_limited_on_the_rest() -> None:
    banded = [s for s in SPECS if s.noise.min_frequency_hz is not None]
    assert 0.25 < len(banded) / len(SPECS) < 0.42
    for s in banded:
        low_hz, high_hz = s.noise.min_frequency_hz, s.noise.max_frequency_hz
        assert low_hz is not None and high_hz is not None  # both edges or neither
        assert 1 <= low_hz <= 20 and 5 - 1e-9 <= high_hz - low_hz <= 40 + 1e-9  # machinery, wind
        assert high_hz < s.record.sampling_frequency_hz / 2


def test_trigger_errors_are_1_to_20_ms_constant_or_varying_from_shot_to_shot() -> None:
    errors_s = [
        (s.noise.min_trigger_error_s, s.noise.max_trigger_error_s)
        for s in SPECS
        if s.noise.max_trigger_error_s > 0
    ]
    assert all(0.001 <= least_s <= most_s <= 0.020 for least_s, most_s in errors_s)
    assert any(least_s == most_s for least_s, most_s in errors_s) and any(
        least_s < most_s for least_s, most_s in errors_s
    )


# The smoke set.


def test_smoke_set_is_a_subset() -> None:
    assert set(smoke()) <= set(library()) and len(smoke()) == 12


def test_the_smoke_set_covers_every_family_and_lateral_change_and_is_the_same() -> None:
    chosen = smoke()
    assert smoke() == chosen and len(set(chosen)) == 12
    assert {s.family for s in chosen} == set(Family)
    assert {s.change for s in chosen} == set(LateralChange)


def test_the_smoke_set_covers_both_shot_placements() -> None:
    assert {s.shots.between for s in smoke()} == {True, False}


def test_the_smoke_profiles_are_at_least_40_m_long() -> None:
    # An array of 11.5 m (the shortest) resolves no ridge below about 20 Hz.
    assert all(profile_span_m(s) >= 40.0 for s in smoke())
    assert any(profile_span_m(s) < 40.0 for s in SPECS)


def test_the_smoke_profiles_are_light_and_come_in_the_librarys_order() -> None:
    chosen = smoke()
    assert all(work(s) < median(work(s) for s in SPECS) for s in chosen)
    assert [s for s in SPECS if s in chosen] == list(chosen)


# The smoke set, pinned: later steps' fast tests and the validation sheets are built on its
# profiles, and smoke() picks them by a proxy of their cost (_work) that a change could move. Their
# indices in the library, and the grounds `describe` draws for them (tests/references), which the
# specs' fingerprint does not pin: the ground is drawn again until mode 0 exists on it along the
# lattice of the truth. Pinned under numpy PINNED_NUMPY, each value within SMOKE_GROUNDS_MARGIN:
# numpy rounds the last bits of its exponentials, logarithms and powers by the machine's SIMD (an
# ulp between AVX-512's and AVX2's).
SMOKE_INDICES = [16, 21, 22, 45, 60, 61, 78, 97, 124, 162, 164, 179]
SMOKE_GROUNDS = Path(__file__).parent.parent / "references" / "smoke_grounds.json"
SMOKE_GROUNDS_MARGIN = 1e-12


def test_the_smoke_set_is_the_set_that_was_pinned() -> None:
    indices = [SPECS.index(s) for s in smoke()]
    assert indices == SMOKE_INDICES, (
        f"smoke() picks other profiles ({indices}): a change to the proxy of the cost or to the traits "
        "it covers is deliberate, and the sets later steps are built on move with it: pin them anew."
    )


def test_what_the_smoke_profiles_describe_is_what_was_pinned() -> None:
    grounds = []
    for description in smoke_descriptions():
        ground = description.ground
        assert isinstance(ground, ChangingGround)
        grounds.append(ground.ground.model_dump(mode="json"))
    drawn_values, pinned_values = [], []
    moved = (
        "The smoke profiles describe other grounds: a change to the families' draws or to the lattice "
        "mode 0 is guaranteed on moves them."
    )
    assert floats_out(grounds, drawn_values) == floats_out(
        json.loads(SMOKE_GROUNDS.read_text()), pinned_values
    ), moved
    np.testing.assert_allclose(
        drawn_values, pinned_values, rtol=SMOKE_GROUNDS_MARGIN, atol=0, err_msg=moved
    )


def test_each_smoke_profile_is_described_as_its_spec_says() -> None:
    for spec, description in zip(smoke(), smoke_descriptions(), strict=True):
        assert description.receivers == Receivers(
            count=spec.receiver_count, spacing_m=spec.spacing_m
        )
        assert (description.shots, description.record) == (spec.shots, spec.record)
        assert description.source == ShotSource(wavelet=spec.wavelet)
        assert (description.quality_factor, description.noise) == (spec.quality_factor, spec.noise)
        assert description.seed == spec.seed
        # One geometry for every profile, the one that runs a ground changing along the profile,
        # meshed in rows: the library's boundaries each run across its grounds.
        assert description.specfem2d == Specfem2D(
            geometry="plane_strain", source_type="vertical", meshing="rows"
        )
        ground = description.ground
        assert isinstance(ground, ChangingGround) and ground.ground.change is spec.change
        span_m = receiver_positions_m(description.receivers)[-1]
        assert 0 <= ground.ground.change_start_m <= ground.ground.change_end_m <= span_m


def test_mode_0_exists_at_every_frequency_where_the_truth_reads_the_ground() -> None:
    # The lattice of the truth, the receivers and the middle of each pair of neighbours: mode 0 is
    # guaranteed there whatever the spacing, on a fault, a channel, a varying ground, an unchanged
    # one.
    by_change = {
        spec.change: (spec, d) for spec, d in zip(smoke(), smoke_descriptions(), strict=True)
    }
    assert set(by_change) == set(LateralChange)
    for spec, description in by_change.values():
        section = profile_truth(description).curves_of(0)
        assert section is not None and len(section.curves) == 2 * spec.receiver_count - 1
        assert all(
            np.array_equal(curve.frequencies_hz, GRID_FREQUENCIES_HZ) for curve in section.curves
        )


def test_a_sheets_windows_hold_a_quarter_of_the_profiles_receivers_from_5_to_12() -> None:
    assert [sheet_window_receiver_count(count) for count in (8, 20, 24, 40, 48, 96)] == [
        5,
        5,
        6,
        10,
        12,
        12,
    ]

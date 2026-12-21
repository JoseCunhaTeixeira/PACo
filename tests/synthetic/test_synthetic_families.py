"""Grounds drawn at random (paco.synthetic.families): layered grounds drawn from their families,
and a profile's ground along its length, unchanged or varying."""

import copy
import json
import math
from collections.abc import Callable, Iterable, Sequence
from itertools import pairwise
from pathlib import Path

import numpy as np
import pytest
from layered_grounds import layered, layers_of
from sigpipe.algorithms.forward.dispersion.seismic import mode_velocities
from sigpipe.objects.dispersion.dispersion import VelocityType, WaveType
from sigpipe.objects.grounds.ground import LateralChange, ProfileGround, Variation
from sigpipe.objects.grounds.velocity_model import VelocityModel

from paco.synthetic import families
from paco.synthetic.families import (
    GRID_FREQUENCIES_HZ,
    Family,
    draw_ground,
    draw_profile_ground,
    draw_variation,
)

# Interfaces at 2 and 6 m; the half-space's thickness (the last) is ignored.
SOIL = layered(
    thicknesses_m=(2.0, 4.0, 10.0),
    shear_velocities_m_per_s=(150.0, 250.0, 600.0),
    compressional_velocities_m_per_s=(400.0, 600.0, 1_400.0),
    densities_kg_per_m3=(1_700.0, 1_800.0, 2_000.0),
)


def draws(family: Family, count: int = 200) -> list[VelocityModel]:
    rng = np.random.default_rng(42)
    return [draw_ground(family, rng) for _ in range(count)]


def ratios(values: Iterable[float]) -> list[float]:
    """Each value over the one above it."""
    return [lower / upper for upper, lower in pairwise(values)]


def inside(values: Iterable[float], low: float, high: float) -> bool:
    """Every value within [low, high], to the rounding of a product."""
    return all(low * (1 - 1e-9) <= v <= high * (1 + 1e-9) for v in values)


def test_every_family_draws_a_valid_ground() -> None:
    rng = np.random.default_rng(1)
    for family in Family:
        for _ in range(20):
            g = draw_ground(family, rng)
            assert g.densities_kg_per_m3 is not None  # a drawn ground's are its own
            # Drawn, not inverted: its Vs has no spread to know (0 would say it is known exactly).
            assert g.shear_velocity_stds_m_per_s is None
            assert (
                len(g.shear_velocities_m_per_s)
                == len(g.compressional_velocities_m_per_s)
                == len(g.densities_kg_per_m3)
                == len(g.thicknesses_m)
                >= 2
            )
            assert all(v > 0 for v in g.shear_velocities_m_per_s) and all(
                p > s * 2**0.5
                for p, s in zip(
                    g.compressional_velocities_m_per_s, g.shear_velocities_m_per_s, strict=True
                )
            )


def test_draws_are_deterministic() -> None:
    a = [draw_ground(f, np.random.default_rng(7)) for f in Family]
    b = [draw_ground(f, np.random.default_rng(7)) for f in Family]
    assert [g.model_dump_json() for g in a] == [g.model_dump_json() for g in b]


def test_vp_vs_ratio_and_density_stay_in_their_ranges() -> None:
    for family in Family:
        for g in draws(family, 50):
            assert inside(
                (
                    p / s
                    for p, s in zip(
                        g.compressional_velocities_m_per_s, g.shear_velocities_m_per_s, strict=True
                    )
                ),
                1.7,
                3.5,
            )
            assert g.densities_kg_per_m3 is not None and inside(g.densities_kg_per_m3, 1_600, 2_200)


def test_a_drawn_half_space_has_sigpipes_forward_models_thickness() -> None:
    assert all(g.thicknesses_m[-1] == 1_000.0 for f in Family for g in draws(f, 20))


@pytest.mark.parametrize("family", list(Family))
def test_a_drawn_half_space_lies_in_the_range_its_family_keeps_along_a_profile(
    family: Family,
) -> None:
    low_m_per_s, high_m_per_s = families._HALF_SPACE_SHEAR_VELOCITY_M_PER_S[family]  # pyright: ignore[reportPrivateUsage]

    half_spaces_m_per_s = [g.shear_velocities_m_per_s[-1] for g in draws(family, 50)]

    assert inside(half_spaces_m_per_s, low_m_per_s, high_m_per_s)


def test_gradient_rises_layer_by_layer_to_its_half_space() -> None:
    grounds = draws(Family.GRADIENT)
    assert {g.layer_count - 1 for g in grounds} == {4, 5, 6, 7}
    for g in grounds:
        assert inside(g.shear_velocities_m_per_s[:1], 100, 250) and inside(
            g.shear_velocities_m_per_s[-1:], 400, 1_200
        )
        assert inside(ratios(g.shear_velocities_m_per_s), 1.15, 1.5)  # the half-space one more step
        assert inside(g.thicknesses_m[:-1], 1, 6)


def test_steps_jump_from_a_soft_top_to_a_stiff_half_space() -> None:
    grounds = draws(Family.STEPS)
    assert {g.layer_count - 1 for g in grounds} == {2, 3, 4}
    for g in grounds:
        assert inside(g.shear_velocities_m_per_s[:1], 100, 300) and inside(
            g.shear_velocities_m_per_s[-1:], 500, 1_500
        )
        assert inside(ratios(g.shear_velocities_m_per_s), 1.5, 3.0)
        assert inside(g.thicknesses_m[:-1], 1, 6)


def test_inversion_has_a_softer_layer_between_a_stiffer_one_and_the_half_space() -> None:
    for g in draws(Family.INVERSION, 5_000):  # a half-space under the softer layer is rare
        assert g.layer_count == 4
        top_m_per_s, stiff_m_per_s, soft_m_per_s, half_space_m_per_s = g.shear_velocities_m_per_s
        assert inside([top_m_per_s], 100, 250) and inside([half_space_m_per_s], 400, 1_000)
        assert inside([stiff_m_per_s / top_m_per_s], 1.5, 2.5) and inside(
            [soft_m_per_s / stiff_m_per_s], 0.5, 0.8
        )
        assert half_space_m_per_s > soft_m_per_s
        assert inside(g.thicknesses_m[:-1], 1, 6)


def test_stiff_crust_lies_over_soft_soil() -> None:
    for g in draws(Family.STIFF_CRUST):
        assert g.layer_count == 3
        assert inside(g.shear_velocities_m_per_s[:1], 300, 600) and inside(
            g.thicknesses_m[:1], 0.5, 2
        )
        assert inside(g.shear_velocities_m_per_s[1:2], 100, 200) and inside(
            g.thicknesses_m[1:2], 3, 8
        )
        assert inside(g.shear_velocities_m_per_s[2:], 400, 900)


def test_thin_layers_alternate_around_a_gradient_from_150_to_500() -> None:
    grounds = draws(Family.THIN_LAYERS)
    assert {g.layer_count - 1 for g in grounds} == set(range(6, 11))
    for g in grounds:
        n = g.layer_count - 1
        swing = np.array(g.shear_velocities_m_per_s[:n]) / np.linspace(150.0, 500.0, n + 1)[:n] - 1
        assert inside(np.abs(swing), 0.10, 0.25)
        assert np.all(np.sign(swing[1:]) == -np.sign(swing[:-1]))
        assert g.shear_velocities_m_per_s[-1] == 500.0
        assert inside(g.thicknesses_m[:-1], 0.5, 1.5)


def test_shallow_bedrock_is_soft_soil_a_few_metres_thick() -> None:
    for g in draws(Family.SHALLOW_BEDROCK):
        assert g.layer_count == 2
        assert inside(g.shear_velocities_m_per_s[:1], 150, 300) and inside(
            g.shear_velocities_m_per_s[1:], 800, 2_000
        )
        assert inside(g.thicknesses_m[:1], 2, 8)


def test_deep_bedrock_is_a_gradient_over_bedrock_tens_of_metres_down() -> None:
    grounds = draws(Family.DEEP_BEDROCK)
    assert {g.layer_count - 1 for g in grounds} == {4, 5, 6, 7}
    for g in grounds:
        assert inside(g.shear_velocities_m_per_s[:1], 100, 250) and inside(
            g.shear_velocities_m_per_s[-1:], 800, 2_000
        )
        assert inside(ratios(g.shear_velocities_m_per_s[:-1]), 1.15, 1.5)
        assert g.shear_velocities_m_per_s[-1] >= 1.15 * g.shear_velocities_m_per_s[-2]
        assert inside([sum(g.thicknesses_m[:-1])], 15, 40)


@pytest.mark.parametrize(
    ("family", "counts"),
    [
        (Family.GRADIENT, range(5, 9)),
        (Family.STEPS, range(3, 6)),
        (Family.INVERSION, [4]),
        (Family.STIFF_CRUST, [3]),
        (Family.THIN_LAYERS, range(7, 12)),
        (Family.SHALLOW_BEDROCK, [2]),
        (Family.DEEP_BEDROCK, range(5, 9)),
    ],
)
def test_a_layer_count_is_kept_and_any_other_refused(family: Family, counts: Sequence[int]) -> None:
    rng = np.random.default_rng(0)
    for n in counts:
        assert all(draw_ground(family, rng, layer_count=n).layer_count == n for _ in range(10))
    for n in (1, counts[0] - 1, counts[-1] + 1, 50):
        with pytest.raises(ValueError, match="layers"):
            draw_ground(family, rng, layer_count=n)


def unvaried(profile: ProfileGround) -> ProfileGround:
    """`profile` without its variation: its grounds as the change puts them."""
    return profile.replace(variation=None)


def test_the_kinds_of_change_of_a_profile_ground() -> None:
    rng = np.random.default_rng(5)
    profile = unvaried(draw_profile_ground(Family.STEPS, LateralChange.FAULT, 100.0, rng))
    assert layers_of(profile.column(profile.change_start_m - 1)) == layers_of(profile.left)
    assert layers_of(profile.column(profile.change_start_m + 1)) == layers_of(profile.right)
    flat = draw_profile_ground(Family.STEPS, LateralChange.NONE, 100.0, rng)
    assert layers_of(flat.column(0.0)) == layers_of(flat.column(100.0))


def test_an_unchanged_profile_has_one_ground() -> None:
    profile = draw_profile_ground(
        Family.INVERSION, LateralChange.NONE, 60.0, np.random.default_rng(1)
    )
    assert profile.right == profile.left and profile.variation is None
    assert all(
        layers_of(profile.column(x_m)) == layers_of(profile.left)
        for x_m in (-5.0, 0.0, 30.0, 60.0, 80.0)
    )


def test_a_fault_and_a_channel_lie_at_least_a_metre_inside_the_profile() -> None:
    rng = np.random.default_rng(11)
    for length_m in (10.0, 24.0, 100.0):
        for change in (LateralChange.FAULT, LateralChange.CHANNEL):
            for _ in range(10):
                profile = draw_profile_ground(Family.GRADIENT, change, length_m, rng)
                assert 1.0 <= profile.change_start_m <= profile.change_end_m <= length_m - 1.0


VARYING_KINDS = (LateralChange.VARYING, LateralChange.FAULT, LateralChange.CHANNEL)


def factors_along(
    profile: ProfileGround, lattice_step_m: float = 1.0
) -> list[tuple[np.ndarray, np.ndarray]]:
    """`profile`'s variation factors (thickness, velocity) at its lattice points."""
    variation = profile.variation
    assert variation is not None
    length_m = variation.span_m[1]
    return [
        (np.asarray(thickness_factors), np.asarray(velocity_factors))
        for thickness_factors, velocity_factors in (
            variation.factors(x_m)
            for x_m in [*np.arange(0.0, length_m, lattice_step_m).tolist(), length_m]
        )
    ]


def test_a_varying_profile_spans_the_whole_profile() -> None:
    rng = np.random.default_rng(12)
    for length_m in (10.0, 24.0, 100.0):
        profile = draw_profile_ground(Family.GRADIENT, LateralChange.VARYING, length_m, rng)
        assert (profile.change_start_m, profile.change_end_m) == (
            0.0,
            length_m,
        ) and profile.right == profile.left
        assert profile.variation is not None and profile.variation.span_m == (0.0, length_m)


@pytest.mark.parametrize("change", VARYING_KINDS)
def test_a_varying_profile_stays_within_its_drawn_size(
    change: LateralChange, monkeypatch: pytest.MonkeyPatch
) -> None:
    strengths: list[float] = []  # each variation's drawn, the kept profile's last

    def drawn(
        layer_count: int,
        span_m: tuple[float, float],
        rng: np.random.Generator,
        *,
        trend: bool = False,
    ) -> Variation:
        strengths.append(_next_strength(rng))
        return draw_variation(layer_count, span_m, rng, trend=trend)

    monkeypatch.setattr(families, "draw_variation", drawn)
    rng = np.random.default_rng(21)
    for family in Family:
        profile = draw_profile_ground(family, change, 80.0, rng)
        assert profile.variation is not None
        bound_t, bound_v = _drawn_bounds(strengths[-1])
        bound_t *= math.exp(abs(profile.variation.trend) / 2)  # the trend, half of it either end
        deep = _deeper(profile.left.layer_count)
        for thickness_factors, velocity_factors in factors_along(profile):
            assert thickness_factors[-1] == 1.0
            for i, factor in enumerate(thickness_factors[:-1]):
                limit = bound_t if i in deep else 1.5
                assert 1 / limit - 1e-12 <= factor <= limit + 1e-12
            for i, factor in enumerate(velocity_factors):
                limit = bound_v if i in deep else 1.25
                assert 1 / limit - 1e-12 <= factor <= limit + 1e-12


@pytest.mark.parametrize("family", list(Family))
def test_a_varying_profile_keeps_its_family_everywhere(family: Family) -> None:
    rng = np.random.default_rng(22)
    low_m_per_s, high_m_per_s = families._HALF_SPACE_SHEAR_VELOCITY_M_PER_S[family]  # pyright: ignore[reportPrivateUsage]
    for change in VARYING_KINDS:
        profile = draw_profile_ground(family, change, 60.0, rng)
        for x_m in np.arange(0.0, 60.5, 1.0).tolist():
            base, ground = unvaried(profile).column(x_m), profile.column(x_m)
            for (b, c), (v, w) in zip(
                pairwise(base.shear_velocities_m_per_s),
                pairwise(ground.shear_velocities_m_per_s),
                strict=True,
            ):
                assert np.sign(c - b) == np.sign(w - v), (change, x_m)
            assert low_m_per_s <= ground.shear_velocities_m_per_s[-1] <= high_m_per_s
            assert all(
                p > s * math.sqrt(2)
                for p, s in zip(
                    ground.compressional_velocities_m_per_s,
                    ground.shear_velocities_m_per_s,
                    strict=True,
                )
            )


def _deeper(layer_count: int) -> range:
    """The deeper layers' indices: the nearer half of the layers above the half-space, one at
    least."""
    above = layer_count - 1
    count = min(above, max(1, math.ceil(above / 2)))
    return range(above - count, above)


def _next_strength(rng: np.random.Generator) -> float:
    """The strength draw_variation draws first from `rng` (a variation does not hold it), `rng`
    left as it is."""
    return float(copy.deepcopy(rng).uniform(0.0, 1.0))


def _drawn_bounds(strength: float) -> tuple[float, float]:
    """The deeper layers' thickness and velocity bounds at `strength`: 1.5 to 3, 1.25 to 1.6."""
    return (
        math.exp(math.log(1.5) + strength * math.log(2.0)),
        math.exp(math.log(1.25) + strength * math.log(1.28)),
    )


def test_the_deeper_layers_vary_within_their_drawn_bound() -> None:
    rng = np.random.default_rng(31)
    for _ in range(400):
        n = int(rng.integers(2, 9))
        strength = _next_strength(rng)
        variation = draw_variation(n, (0.0, 200.0), rng)
        bound_t, bound_v = _drawn_bounds(strength)
        deep = _deeper(n)
        for x_m in np.linspace(0.0, 200.0, 101).tolist():
            thickness_factors, velocity_factors = variation.factors(x_m)
            for i in range(n - 1):
                limit = bound_t if i in deep else 1.5
                assert 1 / limit - 1e-12 <= thickness_factors[i] <= limit + 1e-12, (n, i, x_m)
            for i in range(n):
                limit = bound_v if i in deep else 1.25
                assert 1 / limit - 1e-12 <= velocity_factors[i] <= limit + 1e-12, (n, i, x_m)


def test_the_strength_spans_gentle_to_strong() -> None:
    rng = np.random.default_rng(32)
    strengths: list[float] = []
    widest = 1.0
    for _ in range(400):
        n = int(rng.integers(2, 9))
        strengths.append(_next_strength(rng))
        variation = draw_variation(n, (0.0, 200.0), rng)
        for x_m in np.linspace(0.0, 200.0, 101).tolist():
            thickness_factors, _ = variation.factors(x_m)
            widest = max(
                widest, *(max(thickness_factors[i], 1 / thickness_factors[i]) for i in _deeper(n))
            )
    assert min(strengths) < 0.1 and max(strengths) > 0.9
    assert widest > 2.5


def test_the_variation_is_smooth() -> None:
    # The largest size (3 times in thickness, a deeper layer's) over the shortest wavelength
    # (10 m), a metre apart, and the largest trend (4 times over the profile's 100 m).
    bound = 2 * math.pi * math.log(3.0) / 10 + math.log(4.0) / 100
    rng = np.random.default_rng(23)
    for family in Family:
        profile = draw_profile_ground(family, LateralChange.VARYING, 100.0, rng)
        logs = [np.log(np.concatenate(f)) for f in factors_along(profile)]
        for before, after in pairwise(logs):
            assert np.abs(after - before).max() <= bound


def test_a_varying_profile_trends_its_deeper_layers_a_fault_and_a_channel_do_not() -> None:
    rng = np.random.default_rng(33)
    trends = []
    for _ in range(300):
        profile = draw_profile_ground(Family.GRADIENT, LateralChange.VARYING, 60.0, rng)
        assert profile.variation is not None
        trends.append(profile.variation.trend)
    # Up to 4 times end to end, thickening or thinning, from none (log-uniform from 1 to 4).
    assert all(abs(t) <= math.log(4.0) + 1e-12 for t in trends)
    assert min(trends) < -1.2 and max(trends) > 1.2
    assert min(abs(t) for t in trends) < 0.05
    for change in (LateralChange.FAULT, LateralChange.CHANNEL):
        profile = draw_profile_ground(Family.GRADIENT, change, 60.0, rng)
        assert profile.variation is not None and profile.variation.trend == 0.0


def test_the_trend_thickens_the_deeper_layers_from_one_end_to_the_other() -> None:
    # Four layers over the half-space, no wiggle: the deeper two thicken 4 times end to end,
    # half the change either side of the profile's middle; the shallower ones and every velocity
    # stay.
    still = (0.0, ((10.0, 0.0, 1.0),))
    variation = Variation(
        span_m=(0.0, 40.0),
        thickness_curves=(still,) * 4,
        velocity_curves=(still,) * 5,
        trend=math.log(4.0),
    )

    for x_m, expected in ((0.0, 0.5), (20.0, 1.0), (40.0, 2.0), (-5.0, 0.5), (50.0, 2.0)):
        thickness_factors, velocity_factors = variation.factors(x_m)
        assert thickness_factors == pytest.approx((1.0, 1.0, expected, expected, 1.0)), x_m
        assert velocity_factors == pytest.approx((1.0,) * 5)
    thinning = variation.replace(trend=-math.log(4.0))
    assert thinning.factors(0.0)[0] == pytest.approx((1.0, 1.0, 2.0, 2.0, 1.0))


@pytest.mark.parametrize("change", [LateralChange.FAULT, LateralChange.CHANNEL])
def test_a_fault_and_a_channel_vary_on_both_sides(change: LateralChange) -> None:
    profile = draw_profile_ground(Family.GRADIENT, change, 100.0, np.random.default_rng(25))
    before = [
        layers_of(profile.column(x_m))
        for x_m in np.arange(0.0, profile.change_start_m - 0.5, 1.0).tolist()
    ]
    after = [
        layers_of(profile.column(x_m))
        for x_m in np.arange(profile.change_end_m + 1.0, 100.5, 1.0).tolist()
    ]
    assert len(set(before)) == len(before) and len(set(after)) == len(after)


@pytest.mark.parametrize("change", VARYING_KINDS)
def test_beyond_the_profile_the_ground_is_its_ends(change: LateralChange) -> None:
    profile = draw_profile_ground(Family.STEPS, change, 50.0, np.random.default_rng(26))
    assert layers_of(profile.column(-7.0)) == layers_of(profile.column(0.0))
    assert layers_of(profile.column(57.0)) == layers_of(profile.column(50.0))


def has_mode_0(ground: VelocityModel) -> bool:
    """Whether the ground's fundamental mode exists at every frequency of GRID_FREQUENCIES_HZ,
    below the half-space's Vs (dispersion forward's phase velocities)."""
    velocities_m_per_s = mode_velocities(
        ground, GRID_FREQUENCIES_HZ, wave_type="rayleigh", velocity_type="phase", mode_count=1
    )[0]
    return bool((velocities_m_per_s < ground.shear_velocities_m_per_s[-1]).all())


def test_mode_0_exists_at_every_lattice_point_of_a_varying_profile() -> None:
    rng = np.random.default_rng(27)
    for family in Family:
        profile = draw_profile_ground(family, LateralChange.VARYING, 40.0, rng)
        for x_m in range(41):
            assert has_mode_0(profile.column(float(x_m))), (family, x_m)


def test_a_variation_draw_is_hashable_and_its_own() -> None:
    a, b = (draw_variation(4, (0.0, 30.0), np.random.default_rng(3)) for _ in range(2))
    assert a == b and hash(a) == hash(b) and isinstance(a, Variation)
    assert a != draw_variation(4, (0.0, 30.0), np.random.default_rng(4))


def test_a_fault_changes_the_ground_at_its_change_start_between_two_grounds_of_one_family() -> None:
    profile = draw_profile_ground(
        Family.SHALLOW_BEDROCK, LateralChange.FAULT, 80.0, np.random.default_rng(3)
    )
    assert profile.left.model_dump_json() != profile.right.model_dump_json()
    assert profile.left.layer_count == profile.right.layer_count
    assert layers_of(unvaried(profile).column(0.0)) == layers_of(profile.left)
    assert layers_of(unvaried(profile).column(80.0)) == layers_of(profile.right)


def test_a_channel_is_a_softer_lens_between_its_change_start_and_end() -> None:
    rng = np.random.default_rng(4)
    for family in (Family.GRADIENT, Family.DEEP_BEDROCK, Family.THIN_LAYERS):
        for _ in range(8):
            profile = unvaried(draw_profile_ground(family, LateralChange.CHANNEL, 100.0, rng))
            left, right = layers_of(profile.left), layers_of(profile.right)
            assert (
                layers_of(profile.column(profile.change_start_m - 1.0))
                == left
                == layers_of(profile.column(profile.change_end_m + 1.0))
            )
            assert (
                layers_of(profile.column((profile.change_start_m + profile.change_end_m) / 2))
                == right
            )
            lens, ground = profile.right, profile.left
            assert all(
                a < b
                for a, b in zip(
                    lens.shear_velocities_m_per_s[:-1],
                    ground.shear_velocities_m_per_s[:-1],
                    strict=True,
                )
            )
            assert all(
                a < b
                for a, b in zip(
                    lens.compressional_velocities_m_per_s[:-1],
                    ground.compressional_velocities_m_per_s[:-1],
                    strict=True,
                )
            )
            # Cut into the layers, not the half-space under them.
            assert lens.shear_velocities_m_per_s[-1] == ground.shear_velocities_m_per_s[-1]
            assert lens.thicknesses_m.tolist() == ground.thicknesses_m.tolist()


def test_a_profile_too_short_to_hold_a_change_is_refused() -> None:
    with pytest.raises(ValueError, match="long"):
        draw_profile_ground(Family.STEPS, LateralChange.FAULT, 6.0, np.random.default_rng(0))


def smallest_features(
    profile: ProfileGround, length_m: float, highest_frequency_hz: float
) -> tuple[float, float, float]:
    """The thinnest layer of `profile` over 0 to `length_m`, the tightest fold of its boundaries (a
    radius of curvature) and the shortest step at a change between two boundaries' ends (inf:
    none), each over the shortest S wavelength at it: the slowest Vs there over
    `highest_frequency_hz`."""
    cuts_m = sorted(
        {x for x in (profile.change_start_m, profile.change_end_m) if 0.0 < x < length_m}
    )
    thinnest = tightest = shortest = math.inf
    for start_m, end_m in pairwise([0.0, *cuts_m, length_m]):
        positions_m = np.linspace(start_m, end_m, int((end_m - start_m) / 0.02) + 1)[1:-1]
        columns = [profile.column(float(x)) for x in positions_m]
        thicknesses_m = np.array([c.thicknesses_m[:-1] for c in columns]).T
        wavelengths_m = np.array([c.shear_velocities_m_per_s for c in columns]).T / (
            highest_frequency_hz
        )
        thinnest = min(thinnest, float((thicknesses_m / wavelengths_m[:-1]).min()))
        depths_m = np.cumsum(thicknesses_m, axis=0)
        slopes = np.gradient(depths_m, positions_m, axis=1)
        bends = np.abs(np.gradient(slopes, positions_m, axis=1)) / (1 + slopes**2) ** 1.5
        slower_m = np.minimum(wavelengths_m[:-1], wavelengths_m[1:])
        radii = 1 / np.maximum(bends[:, 2:-2], 1e-12)
        tightest = min(tightest, float((radii / slower_m[:, 2:-2]).min()))
    for cut_m in cuts_m:
        sides = [profile.column(cut_m - 1e-9), profile.column(cut_m + 1e-9)]
        ends_m = np.sort(np.concatenate([np.cumsum(s.thicknesses_m[:-1]) for s in sides]))
        for upper_m, lower_m in pairwise(ends_m.tolist()):
            if lower_m - upper_m > 1e-6:
                middle_m = (upper_m + lower_m) / 2
                slowest_m_per_s = min(
                    float(
                        s.shear_velocities_m_per_s[
                            np.searchsorted(np.cumsum(s.thicknesses_m[:-1]), middle_m)
                        ]
                    )
                    for s in sides
                )
                step = (lower_m - upper_m) / (slowest_m_per_s / highest_frequency_hz)
                shortest = min(shortest, step)
    return thinnest, tightest, shortest


@pytest.mark.parametrize(
    ("family", "change"),
    [(Family.THIN_LAYERS, LateralChange.FAULT), (Family.DEEP_BEDROCK, LateralChange.FAULT)],
)
def test_no_feature_of_a_profile_drawn_for_its_waves_is_smaller_than_an_eighth_of_their_shortest(
    family: Family, change: LateralChange
) -> None:
    # A layer, a fold or a step smaller than an eighth of the shortest S wavelength at it is one
    # the waves do not see, and a mesh following it needs elements far smaller than they do.
    # Drawn not knowing its waves, such a profile has steps that small at its fault.
    length_m, highest_frequency_hz = 60.0, 80.0

    def draw(seed: int, frequency_hz: float | None) -> ProfileGround:
        rng = np.random.default_rng(seed)
        return draw_profile_ground(family, change, length_m, rng, highest_frequency_hz=frequency_hz)

    assert smallest_features(draw(1, None), length_m, highest_frequency_hz)[2] < 1 / 8
    for seed in range(2):
        features = smallest_features(draw(seed, highest_frequency_hz), length_m, 80.0)
        assert min(features) >= 1 / 8 * (1 - 1e-3), (seed, features)


def test_a_step_at_a_fault_smaller_than_the_smallest_feature_is_no_step() -> None:
    # At 100 Hz an eighth of the shortest S wavelength at the right ground's first boundary is
    # 0.2 m (the slowest Vs there, 160 m/s): the boundary, 1 cm under the left's at the fault,
    # ends on it; the second, 2 m under the left's deepest, stays where it was drawn.
    left = layered(
        thicknesses_m=(2.0, 3.0, 1_000.0),
        shear_velocities_m_per_s=(170.0, 300.0, 600.0),
        compressional_velocities_m_per_s=(400.0, 700.0, 1_400.0),
        densities_kg_per_m3=(1_700.0, 1_800.0, 2_000.0),
    )
    right = left.replace(
        thicknesses_m=np.array([2.01, 5.0, 1_000.0]),
        shear_velocities_m_per_s=np.array([160.0, 320.0, 600.0]),
    )
    profile = ProfileGround(
        change=LateralChange.FAULT, left=left, right=right, change_start_m=20.0, change_end_m=20.0
    )
    merged = families._fault_ends_merged(profile, 100.0)  # pyright: ignore[reportPrivateUsage]
    np.testing.assert_allclose(np.cumsum(merged.right.thicknesses_m[:-1]), [2.0, 7.01])
    assert merged.left == left
    # At 10 kHz the smallest feature there is 2 mm: the 1 cm step stays.
    assert families._fault_ends_merged(profile, 10_000.0) == profile  # pyright: ignore[reportPrivateUsage]


@pytest.mark.parametrize("highest_frequency_hz", [0.0, -1.0, math.nan, math.inf])
def test_a_profile_is_drawn_for_waves_of_a_positive_finite_frequency(
    highest_frequency_hz: float,
) -> None:
    with pytest.raises(ValueError, match="highest_frequency_hz"):
        draw_profile_ground(
            Family.STEPS,
            LateralChange.NONE,
            30.0,
            np.random.default_rng(0),
            highest_frequency_hz=highest_frequency_hz,
        )


@pytest.mark.parametrize("change", list(LateralChange))
def test_profile_grounds_are_deterministic(change: LateralChange) -> None:
    a, b = (
        draw_profile_ground(Family.THIN_LAYERS, change, 60.0, np.random.default_rng(9))
        for _ in range(2)
    )
    assert a.model_dump_json() == b.model_dump_json()


def lattice(length_m: float, lattice_step_m: float) -> list[float]:
    """The positions `lattice_step_m` apart from the start of a profile `length_m` long, its end
    too."""
    return [*np.arange(0.0, length_m, lattice_step_m).tolist(), length_m]


def test_a_ground_lacking_mode_0_only_between_metres_is_found_on_a_finer_lattice(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def varying(seed: int) -> ProfileGround:
        variation = draw_variation(SOIL.layer_count, (0.0, 50.0), np.random.default_rng(seed))
        return ProfileGround(
            change=LateralChange.VARYING,
            left=SOIL,
            right=SOIL,
            change_start_m=0.0,
            change_end_m=50.0,
            variation=variation,
        )

    first, second = varying(0), varying(1)  # no ground of the second is the first's
    lacking = layers_of(
        first.column(7.5)
    )  # a ground that no whole metre of the first profile gives
    assert all(layers_of(first.column(float(m))) != lacking for m in range(51))
    for lattice_step_m in (0.5, 0.75):  # the lattices that 7.5 m lies on
        assert 7.5 in lattice(50.0, lattice_step_m)
        assert all(
            layers_of(second.column(x_m)) != lacking for x_m in lattice(50.0, lattice_step_m)
        )
    monkeypatch.setattr(families, "_has_mode_0", lambda ground: layers_of(ground) != lacking)  # pyright: ignore[reportUnknownLambdaType]

    def draw(**keywords: float) -> tuple[ProfileGround, int]:
        drawn = [first, second]
        monkeypatch.setattr(families, "_draw_profile", lambda *_: drawn.pop(0))  # pyright: ignore[reportUnknownLambdaType]
        profile = draw_profile_ground(
            Family.STEPS, LateralChange.VARYING, 50.0, np.random.default_rng(0), **keywords
        )
        return profile, len(drawn)

    assert draw() == (first, 1)  # whole metres by default: it is not looked at
    assert draw(lattice_step_m=1.0) == (first, 1)
    assert draw(lattice_step_m=0.5) == (
        second,
        0,
    )  # on the lattice, it is: the profile is drawn again
    assert draw(lattice_step_m=0.75) == (second, 0)


@pytest.mark.parametrize("lattice_step_m", [0.5, 0.75, 1.0])
@pytest.mark.parametrize("change", list(LateralChange))
def test_every_point_of_the_lattice_has_mode_0_on_grid(
    change: LateralChange, lattice_step_m: float
) -> None:
    length_m = (
        46 * lattice_step_m + 0.3
    )  # the profile's end is off the lattice: it is a point of it all the same
    points = lattice(length_m, lattice_step_m)
    assert points == [*(k * lattice_step_m for k in range(47)), length_m]
    rng = np.random.default_rng(14)
    for family in (Family.GRADIENT, Family.THIN_LAYERS, Family.STIFF_CRUST):
        profile = draw_profile_ground(family, change, length_m, rng, lattice_step_m=lattice_step_m)
        for x_m in points:
            assert has_mode_0(profile.column(x_m)), (family, x_m)


@pytest.mark.parametrize("lattice_step_m", [0.0, -0.5, math.nan, math.inf])
def test_a_lattice_step_must_be_positive_and_finite(lattice_step_m: float) -> None:
    rng = np.random.default_rng(0)
    state = rng.bit_generator.state
    with pytest.raises(ValueError, match="lattice_step_m"):
        draw_profile_ground(
            Family.STEPS, LateralChange.NONE, 30.0, rng, lattice_step_m=lattice_step_m
        )
    assert rng.bit_generator.state == state  # refused before any draw


def positions_a_metre_apart(length_m: float) -> list[float]:
    """The positions a metre apart along a profile `length_m` (m) long, from its start to its
    end."""
    return [*np.arange(0.0, length_m, 1.0).tolist(), length_m]


def test_the_grid_is_1_to_120_hz_by_half_a_hertz() -> None:
    assert GRID_FREQUENCIES_HZ[0] == 1.0 and GRID_FREQUENCIES_HZ[-1] == 120.0
    assert GRID_FREQUENCIES_HZ.size == 239
    np.testing.assert_allclose(np.diff(GRID_FREQUENCIES_HZ), 0.5)
    assert not GRID_FREQUENCIES_HZ.flags.writeable  # one array every module shares


def test_every_draw_has_mode_0_on_the_whole_grid() -> None:
    rng = np.random.default_rng(1)
    for family in Family:
        for _ in range(100):
            assert has_mode_0(draw_ground(family, rng))


@pytest.mark.parametrize("change", list(LateralChange))
def test_every_ground_along_a_profile_has_mode_0_on_the_whole_grid(change: LateralChange) -> None:
    rng = np.random.default_rng(2)
    for family in Family:
        for length_m in (12.0, 30.5):
            for _ in range(4):
                profile = draw_profile_ground(family, change, length_m, rng)
                assert all(
                    has_mode_0(profile.column(position_m))
                    for position_m in positions_a_metre_apart(length_m)
                ), (family, length_m)


def missing_mode_0_where(
    monkeypatch: pytest.MonkeyPatch, missing: Callable[[VelocityModel], bool]
) -> None:
    """Have the grounds module find no fundamental mode in the grounds that are `missing` it."""
    real = families.mode_velocities

    def mode_velocities_without(
        ground: VelocityModel,
        frequencies_hz: np.ndarray,
        *,
        wave_type: WaveType,
        velocity_type: VelocityType,
        mode_count: int,
    ) -> np.ndarray:
        velocities_m_per_s = real(
            ground,
            frequencies_hz,
            wave_type=wave_type,
            velocity_type=velocity_type,
            mode_count=mode_count,
        )
        return np.full(velocities_m_per_s.shape, np.nan) if missing(ground) else velocities_m_per_s

    monkeypatch.setattr(families, "mode_velocities", mode_velocities_without)


def top_3_to_4_m_thick(ground: VelocityModel) -> bool:
    return 3.0 < ground.thicknesses_m[0] < 4.0


def top_100_to_150_m_s(ground: VelocityModel) -> bool:
    return 100.0 < ground.shear_velocities_m_per_s[0] < 150.0


def test_a_ground_without_mode_0_is_drawn_again(monkeypatch: pytest.MonkeyPatch) -> None:
    rng = np.random.default_rng(8)
    assert any(top_3_to_4_m_thick(draw_ground(Family.GRADIENT, rng)) for _ in range(50))

    missing_mode_0_where(monkeypatch, top_3_to_4_m_thick)
    rng = np.random.default_rng(8)
    assert not any(top_3_to_4_m_thick(draw_ground(Family.GRADIENT, rng)) for _ in range(50))


def test_a_ground_drawn_again_keeps_the_layers_it_was_asked_for(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    missing_mode_0_where(monkeypatch, top_3_to_4_m_thick)
    rng = np.random.default_rng(9)
    for layer_count in (5, 8):
        for _ in range(30):
            ground = draw_ground(Family.GRADIENT, rng, layer_count=layer_count)
            assert ground.layer_count == layer_count and not top_3_to_4_m_thick(ground)


@pytest.mark.parametrize(
    ("change", "missing"),
    [
        pytest.param(LateralChange.CHANNEL, top_100_to_150_m_s, id="a channel's lens"),
        pytest.param(LateralChange.VARYING, top_3_to_4_m_thick, id="a varying profile's grounds"),
    ],
)
def test_a_profile_with_a_ground_lacking_mode_0_along_it_is_drawn_again(
    monkeypatch: pytest.MonkeyPatch,
    change: LateralChange,
    missing: Callable[[VelocityModel], bool],
) -> None:
    length_m = 40.0

    def draw(seed: int) -> ProfileGround:
        return draw_profile_ground(Family.GRADIENT, change, length_m, np.random.default_rng(seed))

    def reaches_missing(profile: ProfileGround) -> bool:
        return any(
            missing(profile.column(position_m)) for position_m in positions_a_metre_apart(length_m)
        )

    assert any(reaches_missing(draw(seed)) for seed in range(20))  # not yet redrawn: some do

    missing_mode_0_where(monkeypatch, missing)
    for seed in range(20):
        profile = draw(seed)
        assert not reaches_missing(profile), seed
        # The same seed, the same profile, redrawn or not.
        assert profile.model_dump_json() == draw(seed).model_dump_json()


REFERENCES = Path(__file__).parent.parent / "references" / "specs.json"


def test_the_references_grounds_are_drawn_again() -> None:
    # Five profiles the modal generator drew before SPECFEM2D's profiles replaced it
    # (tests/references), each named by its family, change and seed: each receiver's column, dry,
    # drawn again from the profile's seed, to the rounding of a product; a varying profile's
    # densities its layers' own as drawn (the modal generator scaled them with the velocities).
    for name, entry in json.loads(REFERENCES.read_text()).items():
        spec, receiver_positions_m = entry["spec"], entry["receiver_positions_m"]
        profile = draw_profile_ground(
            Family(spec["family"]),
            LateralChange(spec["change"]),
            receiver_positions_m[-1],
            np.random.default_rng(spec["seed"]),
            lattice_step_m=entry["step_m"],
        )
        for position_m, expected in zip(receiver_positions_m, entry["columns"], strict=True):
            for values, wanted in zip(layers_of(profile.column(position_m)), expected, strict=True):
                np.testing.assert_allclose(
                    values, wanted, rtol=1e-12, atol=0, err_msg=f"{name} at {position_m} m"
                )

"""Each window's model checked as the original's G5 checked an inversion whose layers the data
chose (PACo e972a64, qc/g5_model.py: judge_model's free branch, _free_flags, _no_mode,
_plausibility; docs/gates/G5.md), on the report sigpipe saved beside it (its ModelReport, its
limits read from its measures): what each check finds, a mark or a refusal, and the re-inversion
it asks, other FreeLayers and Sampling, the cheapest first: the layer cap waits until the chains
agree and no Vs bound holds the posterior, the fit until all three are settled. The retries'
bounds are retries.py's: MODEL_RETRIES a window, LONGER_RUNS twice as long."""

from collections.abc import Sequence

from sigpipe.objects.inversion.inversion import FreeLayers, Sampling
from sigpipe.objects.measures.report import (
    BandFit,
    BoundFraction,
    ModelFit,
    ModelReport,
    number_text,
)

from paco.assistant.checks.curves import percent_text
from paco.assistant.checks.retries import Judgement
from paco.assistant.record import Mark, Retry

# A window's re-inversions, at most.
MODEL_RETRIES = 6
# Unconverged chains run this many times as long, at most this many times.
LONGER_RUN_FACTOR = 2
LONGER_RUNS = 2
# Layers the data may choose, at most, the half-space included; this many more where their models
# pile at the cap.
MAX_LAYER_COUNT = 10
MORE_LAYERS = 2
# A Vs bound the posterior piles at moves out by this factor, the least down, the most up.
WIDEN_LOW = 0.8
WIDEN_HIGH = 1.25
# m/s: a layered median's Vs outside is marked, never refused.
PLAUSIBLE_VS_M_PER_S = (50.0, 2_500.0)
# The re-pick suggested where the layered median has no mode 0: below this fraction of the
# lowest frequency it misses.
REPICK_FRACTION = 0.95
# m: a depth within this of the surface is the surface.
DEPTH_MARGIN_M = 1e-6
# The prior's Vs bound the posterior piles at, by the parameter and the side it piles at
# (sigpipe's BoundFraction), and its name in the marks.
VS_BOUNDS = {
    ("shear_velocity_m_per_s_of_top_layer", "min"): "min_shear_velocity_m_per_s",
    ("shear_velocity_m_per_s_of_half_space", "min"): "min_shear_velocity_m_per_s",
    ("shear_velocity_m_per_s_of_top_layer", "max"): "max_shear_velocity_m_per_s",
    ("shear_velocity_m_per_s_of_half_space", "max"): "max_shear_velocity_m_per_s",
}
VS_BOUND_WORDS = {
    "prior.min_shear_velocity_m_per_s": "the least",
    "prior.max_shear_velocity_m_per_s": "the most",
}


def judge_model(
    report: ModelReport, prior: FreeLayers, sampling: Sampling, longer_runs: int
) -> Judgement:
    """A window's model as G5 judged an inversion whose layers the data chose, on its `report`
    (its limits those its measures were judged at), `prior` and `sampling` as its chains ran them
    (the bounds resolved), its chains run longer `longer_runs` times already: what each check
    finds, and the re-inversion it asks. No mode 0 at some picks, the data informing no depth
    and, once settled, both models misfitting, refuse; the rest are marks."""
    measures = report.inversion
    max_fraction = _limit(report, "at_bound")
    piled = [one for one in measures.bound_fractions if one.fraction > max_fraction]
    median = measures.fit("median")
    marks: list[Mark] = [_no_mode(median)] if median.missing_point_count else []
    retries: list[Retry] = []
    if not report.converged and longer_runs < LONGER_RUNS:
        iterations = LONGER_RUN_FACTOR * sampling.iteration_count
        said = f"Its chains did not converge: {iterations:_} iterations."
        marks.append(Mark(check="not_converged", said=said))
        retries.append(
            Retry(checks=("not_converged",), settings={"sampling.iteration_count": iterations})
        )
    elif not report.converged:
        marks.append(_unconverged(report.chains_agree, longer_runs))
    widened = _widened(piled, prior)
    if widened:
        named = ", ".join(
            f"{VS_BOUND_WORDS[name]} to {number_text(value)} m/s" for name, value in widened.items()
        )
        said = f"Its posterior piles at a bound of its Vs: widened, {named}."
        marks.append(Mark(check="at_vs_bound", said=said))
        retries.append(Retry(checks=("at_vs_bound",), settings=widened))
    more = False
    for share in piled:
        piling = f"{percent_text(share.fraction)} of its models"
        if share.parameter == "layer_count" and prior.max_layer_count < MAX_LAYER_COUNT:
            if report.chains_agree and not widened:
                count = min(MAX_LAYER_COUNT, prior.max_layer_count + MORE_LAYERS)
                said = f"{piling} hold the most layers allowed: {count} allowed."
                marks.append(Mark(check="at_layer_cap", said=said))
                retries.append(
                    Retry(checks=("at_layer_cap",), settings={"prior.max_layer_count": count})
                )
                more = True
        elif share.parameter == "layer_count":
            said = f"{piling} hold the most layers allowed, {prior.max_layer_count}."
            marks.append(Mark(check="most_layers", said=said))
        elif share.parameter == "depth_m_of_deepest_interface":
            said = (
                f"{piling} put an interface at the deepest allowed, {number_text(share.value)} "
                "m: the curve resolves no deeper."
            )
            marks.append(Mark(check="deep_interface", said=said))
    informed_m = measures.informed_depth_m
    if informed_m is not None and informed_m <= DEPTH_MARGIN_M:
        if report.chains_agree:
            said = "The data inform no depth: its Vs is the prior's."
            marks.append(Mark(check="prior_only", said=said, refuses=True))
    elif not report.informed and informed_m is not None:
        said = (
            f"The data inform it down to {number_text(informed_m)} m of the "
            f"{number_text(report.model_depth_m)} m its half-space may start at."
        )
        marks.append(Mark(check="too_deep", said=said))
    # What the posterior fits is judged once its chains agree, no bound holds it and the layers
    # it may have are allowed.
    if report.chains_agree and not widened and not more:
        marks += _fit(measures.fit("ensemble"), median, _limit(report, "normalized_rms_layered"))
    marks += _plausibility(measures.layered_shear_velocities_m_per_s)
    return Judgement(marks=tuple(marks), retries=tuple(retries))


def _unconverged(agree: bool, longer_runs: int) -> Mark:
    """Chains run longer `longer_runs` times, still unconverged: few samples where they `agree`,
    else disagreeing."""
    after = f"after running {LONGER_RUN_FACTOR} times as long {longer_runs} times"
    if agree:
        said = f"Its chains agree but hold few independent samples {after}: rough uncertainties."
        return Mark(check="few_samples", said=said)
    said = f"Its chains still disagree {after}: the posterior holds several models."
    return Mark(check="chains_disagree", said=said)


def _widened(piled: Sequence[BoundFraction], prior: FreeLayers) -> dict[str, float]:
    """The prior's Vs bounds the posterior piles at (`piled`), moved out: the least by WIDEN_LOW,
    the most by WIDEN_HIGH, to the m/s, by setting."""
    widened: dict[str, float] = {}
    for share in piled:
        field = VS_BOUNDS.get((share.parameter, share.bound))
        bound = None if field is None else getattr(prior, field)
        if field is not None and bound is not None:
            factor = WIDEN_LOW if share.bound == "min" else WIDEN_HIGH
            widened[f"prior.{field}"] = round(factor * bound)
    return widened


def _fit(ensemble: ModelFit, median: ModelFit, max_rms: float) -> list[Mark]:
    """The ensemble's worst band misfitting over `max_rms`: refused where the layered median
    misfits too, else the median across the models blurring the interfaces they place apart."""
    worst = max(ensemble.bands, key=_band_rms, default=None)
    if worst is None or _band_rms(worst) <= max_rms:
        return []
    low_m, high_m = worst.wavelength_band_m
    where = f"{number_text(low_m)} to {number_text(high_m)} m of wavelength"
    value = "no mode" if worst.normalized_rms is None else number_text(worst.normalized_rms)
    if _fits(median, max_rms):
        said = (
            f"The ensemble misfits ({value}) at {where} where the layered median fits: the median "
            "across the models blurs the interfaces they place apart."
        )
        return [Mark(check="median_blurs", said=said)]
    said = f"It misfits ({value}) at {where}, over {number_text(max_rms)}, as its layered median."
    return [Mark(check="misfit", said=said, refuses=True)]


def _fits(fit: ModelFit, max_rms: float) -> bool:
    """Whether `fit` has a mode at every picked point and no band beyond `max_rms`."""
    return fit.missing_point_count == 0 and all(_band_rms(band) <= max_rms for band in fit.bands)


def _band_rms(band: BandFit) -> float:
    """A band's normalized RMS; one without a mode infinitely misfit."""
    return float("inf") if band.normalized_rms is None else band.normalized_rms


def _no_mode(median: ModelFit) -> Mark:
    """The layered median has no mode 0 at some picked points: refused, a re-pick below the
    lowest of them suggested."""
    said = (
        f"The layered median has no mode 0 at {median.missing_point_count} of the picked points: "
        "a higher mode may be picked there"
    )
    lowest_hz = median.lowest_missing_frequency_hz
    if lowest_hz is not None:
        said += f"; pick it again below {number_text(REPICK_FRACTION * lowest_hz)} Hz"
    return Mark(check="no_mode_0", said=f"{said}.", refuses=True)


def _plausibility(velocities_m_per_s: Sequence[float]) -> list[Mark]:
    """A layered median's Vs outside what soils and rocks near the surface have: marked."""
    low, high = PLAUSIBLE_VS_M_PER_S
    outside = [one for one in velocities_m_per_s if not low <= one <= high]
    if not outside:
        return []
    said = (
        f"Its layered median has Vs of {', '.join(number_text(one) for one in outside)} m/s, "
        f"outside {number_text(low)} to {number_text(high)} m/s."
    )
    return [Mark(check="implausible_vs", said=said)]


def _limit(report: ModelReport, name: str) -> float:
    """The limit `report`'s measure `name` was judged at."""
    (measure,) = [one for one in report.measures if one.name == name]
    if measure.threshold is None:
        raise ValueError(f"The measure {name} holds no limit.")
    return measure.threshold

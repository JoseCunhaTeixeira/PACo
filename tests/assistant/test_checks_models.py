"""Each window's model checked as the original's G5 checked an inversion whose layers the data chose
(paco.assistant.checks.models), on the report of a short inversion of the stored profile edited to
hold what each check finds; then the models compared along the profile as G6 compared them
(check_profile_models)."""

from pathlib import Path

import pytest
from assistant_profiles import passing, with_bounds
from sigpipe.applications.profile.inversion import load_model_report, load_result
from sigpipe.applications.profile.manifest import MANIFEST_FILE, RunManifest
from sigpipe.applications.profile.picking import load_curves
from sigpipe.objects.dispersion.dispersion import DispersionCurve
from sigpipe.objects.inversion.inversion import FreeLayers, InversionResult, Sampling
from sigpipe.objects.measures.report import BoundFraction, ModelFit, ModelReport

from paco.assistant.checks import profile as profile_checks
from paco.assistant.checks.models import (
    LONGER_RUNS,
    MAX_LAYER_COUNT,
    MORE_LAYERS,
    WIDEN_HIGH,
    WIDEN_LOW,
    judge_model,
)
from paco.assistant.checks.profile import check_profile_models

type Ran = tuple[ModelReport, FreeLayers, Sampling]


def with_fits(report: ModelReport, ensemble: ModelFit, median: ModelFit) -> ModelReport:
    """`report` with the fits of its ensemble and its layered median."""
    return report.model_copy(
        update={"inversion": report.inversion.model_copy(update={"fits": (ensemble, median)})}
    )


@pytest.fixture
def ran(inverted: tuple[Path, str]) -> Ran:
    """The short inversion's report, holding nothing a check finds, its prior and sampling as its
    chains ran them."""
    run_folder, unit = inverted
    report = load_model_report(run_folder / unit)
    result = load_result(run_folder / unit)
    assert report is not None and result is not None and isinstance(result.prior, FreeLayers)
    return passing(report), result.prior, result.sampling


def test_a_model_holding_nothing_a_check_finds_passes(ran: Ran) -> None:
    report, prior, sampling = ran

    judgement = judge_model(report, prior, sampling, longer_runs=0)

    assert judgement.marks == () and judgement.retries == ()


def test_unconverged_chains_run_twice_as_long_twice_at_most(ran: Ran) -> None:
    report, prior, sampling = ran
    unconverged = report.model_copy(update={"converged": False})

    for longer_runs in range(LONGER_RUNS):
        judgement = judge_model(unconverged, prior, sampling, longer_runs)
        assert [mark.check for mark in judgement.marks] == ["not_converged"]
        assert [(retry.checks, retry.settings) for retry in judgement.retries] == [
            (("not_converged",), {"sampling.iteration_count": 2 * sampling.iteration_count})
        ]
    spent = judge_model(unconverged, prior, sampling, LONGER_RUNS)
    disagreeing = unconverged.model_copy(update={"chains_agree": False})
    still = judge_model(disagreeing, prior, sampling, LONGER_RUNS)

    assert spent.retries == () and [mark.check for mark in spent.marks] == ["few_samples"]
    assert still.retries == () and [mark.check for mark in still.marks] == ["chains_disagree"]
    assert not any(mark.refuses for mark in (*spent.marks, *still.marks))


def test_a_vs_bound_piled_is_widened(ran: Ran) -> None:
    report, prior, sampling = ran
    assert prior.min_shear_velocity_m_per_s is not None
    assert prior.max_shear_velocity_m_per_s is not None
    piled = with_bounds(
        report,
        BoundFraction(
            parameter="shear_velocity_m_per_s_of_top_layer",
            bound="min",
            value=prior.min_shear_velocity_m_per_s,
            fraction=0.3,
        ),
        BoundFraction(
            parameter="shear_velocity_m_per_s_of_half_space",
            bound="max",
            value=prior.max_shear_velocity_m_per_s,
            fraction=0.2,
        ),
        # Under the fraction a bound may hold: left as it is.
        BoundFraction(
            parameter="shear_velocity_m_per_s_of_half_space",
            bound="min",
            value=prior.min_shear_velocity_m_per_s,
            fraction=0.05,
        ),
    )

    judgement = judge_model(piled, prior, sampling, longer_runs=0)

    assert [mark.check for mark in judgement.marks] == ["at_vs_bound"]
    assert [(retry.checks, retry.settings) for retry in judgement.retries] == [
        (
            ("at_vs_bound",),
            {
                "prior.min_shear_velocity_m_per_s": round(
                    WIDEN_LOW * prior.min_shear_velocity_m_per_s
                ),
                "prior.max_shear_velocity_m_per_s": round(
                    WIDEN_HIGH * prior.max_shear_velocity_m_per_s
                ),
            },
        )
    ]


def test_the_layer_cap_grows_by_two_up_to_ten(ran: Ran) -> None:
    report, prior, sampling = ran
    piled = with_bounds(
        report, BoundFraction(parameter="layer_count", bound="max", value=8, fraction=0.5)
    )

    asked = [
        judge_model(piled, prior.replace(max_layer_count=count), sampling, 0).retries
        for count in (8, 9)
    ]
    at_most = judge_model(piled, prior.replace(max_layer_count=MAX_LAYER_COUNT), sampling, 0)
    # The cheapest fix first: the cap waits until the chains agree.
    waiting = judge_model(
        piled.model_copy(update={"chains_agree": False, "converged": False}),
        prior.replace(max_layer_count=8),
        sampling,
        0,
    )

    assert [[(retry.checks, retry.settings) for retry in retries] for retries in asked] == [
        [(("at_layer_cap",), {"prior.max_layer_count": 8 + MORE_LAYERS})],
        [(("at_layer_cap",), {"prior.max_layer_count": MAX_LAYER_COUNT})],
    ]
    assert at_most.retries == () and [mark.check for mark in at_most.marks] == ["most_layers"]
    assert [retry.checks for retry in waiting.retries] == [("not_converged",)]


def test_a_model_informed_short_of_its_half_space_is_not_marked(ran: Ran) -> None:
    # The sections draw the depth the data inform and veil what lies below it: no mark says it.
    report, prior, sampling = ran
    shallow = report.model_copy(
        update={
            "informed": False,
            "inversion": report.inversion.model_copy(
                update={"informed_depth_m": 0.3 * report.model_depth_m}
            ),
        }
    )

    judgement = judge_model(shallow, prior, sampling, longer_runs=0)

    assert judgement.retries == () and judgement.marks == ()


def test_a_model_the_data_inform_nowhere_is_refused(ran: Ran) -> None:
    report, prior, sampling = ran
    prior_only = report.model_copy(
        update={
            "informed": False,
            "inversion": report.inversion.model_copy(update={"informed_depth_m": 0.0}),
        }
    )

    judgement = judge_model(prior_only, prior, sampling, longer_runs=0)

    assert [(mark.check, mark.refuses) for mark in judgement.marks] == [("prior_only", True)]


def test_no_mode_0_at_picks_refuses_and_suggests_a_repick(ran: Ran) -> None:
    report, prior, sampling = ran
    ensemble, median = report.inversion.fits
    missing = median.model_copy(
        update={"missing_point_count": 3, "lowest_missing_frequency_hz": 30.0}
    )

    judgement = judge_model(with_fits(report, ensemble, missing), prior, sampling, 0)

    (mark,) = judgement.marks
    assert (mark.check, mark.refuses) == ("no_mode_0", True)
    assert "below 28.5 Hz" in mark.said
    assert judgement.retries == ()


def test_a_misfit_refuses_only_where_the_layered_median_misfits_too(ran: Ran) -> None:
    report, prior, sampling = ran
    ensemble, median = report.inversion.fits

    def misfitting(fit: ModelFit) -> ModelFit:
        worst = fit.bands[0].model_copy(update={"normalized_rms": 3.5})
        return fit.model_copy(update={"bands": (worst, *fit.bands[1:])})

    blurred = judge_model(with_fits(report, misfitting(ensemble), median), prior, sampling, 0)
    refused = judge_model(
        with_fits(report, misfitting(ensemble), misfitting(median)), prior, sampling, 0
    )
    # Judged once the chains agree: before, only the longer run.
    unsettled = judge_model(
        with_fits(report, misfitting(ensemble), misfitting(median)).model_copy(
            update={"chains_agree": False, "converged": False}
        ),
        prior,
        sampling,
        0,
    )

    assert [(mark.check, mark.refuses) for mark in blurred.marks] == [("median_blurs", False)]
    assert [(mark.check, mark.refuses) for mark in refused.marks] == [("misfit", True)]
    assert [mark.check for mark in unsettled.marks] == ["not_converged"]


def test_an_implausible_vs_is_marked(ran: Ran) -> None:
    report, prior, sampling = ran
    implausible = report.model_copy(
        update={
            "inversion": report.inversion.model_copy(
                update={"layered_shear_velocities_m_per_s": (30.0, 400.0, 3_000.0)}
            )
        }
    )

    judgement = judge_model(implausible, prior, sampling, longer_runs=0)

    assert [(mark.check, mark.refuses) for mark in judgement.marks] == [("implausible_vs", False)]


def _units(run_folder: Path) -> list[str]:
    """The run's windows holding mode 0, along the profile."""
    manifest = RunManifest.load(run_folder / MANIFEST_FILE)
    return [
        window.folder
        for window in sorted(manifest.windows, key=lambda window: window.xmid_m)
        if window.status == "succeeded"
        and any(curve.mode == 0 for curve in load_curves(run_folder / window.folder))
    ]


def test_a_model_off_its_neighbours_is_marked_and_kept(
    inverted: tuple[Path, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    run_folder, unit = inverted
    saved, result = load_model_report(run_folder / unit), load_result(run_folder / unit)
    assert saved is not None and result is not None
    report = passing(saved)
    units = _units(run_folder)
    # Room on either side: no window's neighbours reach past the profile's ends and the outlier.
    assert len(units) >= 7
    outlier = units[len(units) // 2]
    ensemble = result.models["ensemble"]
    (curve,) = [one for one in load_curves(run_folder / unit) if one.mode == 0]

    def loaded(folder: Path) -> InversionResult:
        # Every model the inverted one, the outlier's half as fast again.
        factor = 1.5 if folder.name == outlier else 1.0
        faster = ensemble.replace(
            shear_velocities_m_per_s=factor * ensemble.shear_velocities_m_per_s
        )
        return result.model_copy(update={"models": {**result.models, "ensemble": faster}})

    def reported(_folder: Path) -> ModelReport:
        return report

    def curves(off: DispersionCurve) -> None:
        # Every window's curve the same, the outlier's `off`.
        def picked(folder: Path) -> tuple[DispersionCurve, ...]:
            return (off if folder.name == outlier else curve,)

        monkeypatch.setattr(profile_checks, "load_curves", picked)

    monkeypatch.setattr(profile_checks, "load_result", loaded)
    monkeypatch.setattr(profile_checks, "load_model_report", reported)
    curves(curve)
    alike = check_profile_models(run_folder, units)
    curves(curve.replace(velocities_m_per_s=1.5 * curve.velocities_m_per_s))
    changed = check_profile_models(run_folder, units)

    # Its curve fitting its neighbours': another model fits the same data, marked and kept.
    assert [(mark.check, mark.refuses) for mark in alike[outlier]] == [("non_unique", False)]
    # Its curve off there too: a change in the ground.
    assert [mark.check for mark in changed[outlier]] == ["a_change"]
    assert not any(alike.get(one) for one in units if one != outlier)

"""The windows' inversions as the assistant's record says them (a window failed, or inverted again
as its model's checks ask, within their bounds: never past the retries, never changing a setting
the user gave), and the Silex model the petrophysical inversion is asked with: the one covering
the most windows."""

from collections.abc import Mapping, Sequence
from pathlib import Path

import pytest
from assistant_profiles import passing, with_bounds
from sigpipe.applications.profile.inversion import OnWindow, load_model_report
from sigpipe.applications.profile.manifest import InversionOutcome
from sigpipe.objects.inversion.inversion import FreeLayers, InversionResult, Sampling
from sigpipe.objects.inversion.silex import RangeGap, SilexCard
from sigpipe.objects.measures.report import BoundFraction, ModelReport

from paco.assistant import inversion
from paco.assistant.checks.models import LONGER_RUN_FACTOR, MODEL_RETRIES, WIDEN_LOW
from paco.assistant.inversion import covering_silex_model, invert_windows
from paco.assistant.record import Failure, Mark
from paco.assistant.settings import PRIOR, SAMPLING

# What each model's trained range leaves out of each window's mode 0 (sigpipe's range_gaps).
COVERAGE: dict[str, dict[str, tuple[RangeGap, ...]]] = {
    "two": {"xmid_5.00": (), "xmid_7.00": ("ends_early",), "xmid_9.00": ()},
    "two_too": {"xmid_5.00": (), "xmid_7.00": (), "xmid_9.00": ("too_fast",)},
    "three": {"xmid_5.00": (), "xmid_7.00": (), "xmid_9.00": ()},
    "none": {"xmid_5.00": ("starts_late",), "xmid_7.00": ("too_slow",), "xmid_9.00": ("too_fast",)},
}
# The bounds a window's curve gives, where the prior leaves them out.
BOUND_NAMES = (
    "min_shear_velocity_m_per_s",
    "max_shear_velocity_m_per_s",
    "min_depth_m",
    "max_depth_m",
)
FOUND = FreeLayers(
    min_shear_velocity_m_per_s=60.0,
    max_shear_velocity_m_per_s=900.0,
    min_depth_m=0.5,
    max_depth_m=20.0,
)


@pytest.fixture
def report(inverted: tuple[Path, str]) -> ModelReport:
    """The short inversion's report, holding nothing a check finds."""
    run_folder, unit = inverted
    saved = load_model_report(run_folder / unit)
    assert saved is not None
    return passing(saved)


class Inverting:
    """invert_profile stood in for: each call's windows kept, each with the prior and sampling it
    ran (its own where the call gives them), each window's result as its chains would have run
    them (the bounds the prior leaves out, FOUND's), the windows in `failing` failing at the
    calls (counted from 1) they name."""

    def __init__(self, failing: dict[str, set[int]] | None = None) -> None:
        self.calls: list[dict[str, tuple[FreeLayers, Sampling]]] = []
        self.ran: dict[str, InversionResult] = {}
        self.failing = failing or {}

    def __call__(
        self, _run_folder: Path, units: Sequence[str], prior: FreeLayers, sampling: Sampling,
        *_: object, on_window: OnWindow | None = None,
        own_settings: Mapping[str, tuple[FreeLayers, Sampling]] | None = None, **__: object,
    ) -> tuple[InversionOutcome, ...]:  # fmt: skip
        settings = {unit: (own_settings or {}).get(unit, (prior, sampling)) for unit in units}
        self.calls.append(settings)
        outcomes = []
        for unit, (own_prior, own_sampling) in settings.items():
            if len(self.calls) in self.failing.get(unit, set()):
                outcomes.append(
                    InversionOutcome(unit=unit, error_type="RuntimeError", message="lost")
                )
                continue
            found = {
                name: getattr(own_prior, name)
                if getattr(own_prior, name) is not None
                else getattr(FOUND, name)
                for name in BOUND_NAMES
            }
            self.ran[unit] = InversionResult.model_construct(
                prior=own_prior.replace(**found), sampling=own_sampling
            )
            outcomes.append(InversionOutcome(unit=unit, duration_s=1.0))
        for done, outcome in enumerate(outcomes, 1):
            if on_window is not None:
                on_window(done, len(outcomes), outcome)
        return tuple(outcomes)


def stand_in(
    monkeypatch: pytest.MonkeyPatch, inverting: Inverting, reports: dict[str, ModelReport]
) -> None:
    """invert_profile stood in by `inverting`, each window's report `reports`' and its result
    `inverting`'s; the models along the profile not compared (check_profile_models' own tests)."""

    def reported(folder: Path) -> ModelReport:
        return reports[folder.name]

    def loaded(folder: Path) -> InversionResult:
        return inverting.ran[folder.name]

    def uncompared(*_: object) -> dict[str, tuple[Mark, ...]]:
        return {}

    monkeypatch.setattr(inversion, "invert_profile", inverting)
    monkeypatch.setattr(inversion, "load_model_report", reported)
    monkeypatch.setattr(inversion, "load_result", loaded)
    monkeypatch.setattr(inversion, "check_profile_models", uncompared)


def test_a_window_whose_chains_did_not_converge_is_inverted_again_and_a_failure_recorded(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, report: ModelReport
) -> None:
    # xmid_7.00's chains do not converge, and its second inversion fails; xmid_9.00's fails.
    told: list[str] = []
    inverting = Inverting({"xmid_7.00": {2}, "xmid_9.00": {1}})
    unconverged = report.model_copy(update={"converged": False})
    stand_in(monkeypatch, inverting, {"xmid_5.00": report, "xmid_7.00": unconverged})

    choices, checks, failures = invert_windows(
        tmp_path,
        ["xmid_5.00", "xmid_7.00", "xmid_9.00"],
        1,
        on_progress=told.append,
    )

    # Each inversion told as it finished, of its pass's: the windows, then those inverted again.
    assert told == [
        "inverting the windows for Vs: 1 of 3",
        "inverting the windows for Vs: 2 of 3",
        "inverting the windows for Vs: 3 of 3",
        "inverting again the windows the checks ask: 1 of 1",
    ]
    iterations = SAMPLING.iteration_count
    assert [
        {unit: sampling.iteration_count for unit, (_, sampling) in call.items()}
        for call in inverting.calls
    ] == [
        dict.fromkeys(("xmid_5.00", "xmid_7.00", "xmid_9.00"), iterations),
        {"xmid_7.00": LONGER_RUN_FACTOR * iterations},
    ]
    # Its first inversion kept, said not converged; the one that failed has no choices.
    assert set(choices) == set(checks) == {"xmid_5.00", "xmid_7.00"}
    assert choices["xmid_7.00"][-1].why == "the default: its chains did not converge"
    assert choices["xmid_5.00"][-1].why == "the default: its chains converged"
    assert checks["xmid_5.00"].verdict == "passed"
    assert [mark.check for mark in checks["xmid_7.00"].marks] == ["not_converged"]
    assert failures == (
        Failure(where="xmid_7.00", error="inverted again: RuntimeError: lost"),
        Failure(where="xmid_9.00", error="RuntimeError: lost"),
    )


def test_given_iterations_hold_the_longer_run_back(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, report: ModelReport
) -> None:
    # xmid_7.00's chains do not converge, its iterations the user's: not inverted again. Each
    # window inverted with the user's deepest interface: no choice made for it, nor for the
    # iterations.
    inverting = Inverting()
    unconverged = report.model_copy(update={"converged": False})
    stand_in(monkeypatch, inverting, {"xmid_5.00": report, "xmid_7.00": unconverged})
    prior = PRIOR.replace(max_depth_m=12.0)
    sampling = Sampling(iteration_count=50_000)

    choices, checks, failures = invert_windows(
        tmp_path,
        ["xmid_5.00", "xmid_7.00"],
        1,
        prior=prior,
        sampling=sampling,
        given=frozenset({"prior.max_depth_m", "sampling.iteration_count"}),
    )

    assert [list(call.values()) for call in inverting.calls] == [[(prior, sampling)] * 2]
    assert failures == ()
    assert [mark.check for mark in checks["xmid_7.00"].marks] == ["not_converged", "held_back"]
    # The iterations its chains ran, not those a longer run would have.
    assert checks["xmid_7.00"].marks[0].said == "Its chains did not converge: 50_000 iterations."
    assert "sampling.iteration_count" in checks["xmid_7.00"].marks[-1].said
    for unit in ("xmid_5.00", "xmid_7.00"):
        assert [(choice.setting, choice.value, choice.origin) for choice in choices[unit]] == [
            ("prior.min_shear_velocity_m_per_s", "60", "rules"),
            ("prior.max_shear_velocity_m_per_s", "900", "rules"),
            ("prior.min_depth_m", "0.5", "rules"),
        ]


def test_six_reinversions_at_most(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, report: ModelReport
) -> None:
    # The posterior piles at the top layer's least Vs however far it is widened.
    inverting = Inverting()
    piled = with_bounds(
        report,
        BoundFraction(
            parameter="shear_velocity_m_per_s_of_top_layer", bound="min", value=1.0, fraction=0.5
        ),
    )
    stand_in(monkeypatch, inverting, {"xmid_5.00": piled})

    choices, checks, _ = invert_windows(tmp_path, ["xmid_5.00"], 1)

    assert len(inverting.calls) == 1 + MODEL_RETRIES
    (check,) = checks.values()
    assert len(check.retries) == MODEL_RETRIES
    assert all(retry.checks == ("at_vs_bound",) for retry in check.retries)
    assert [mark.check for mark in check.marks] == ["at_vs_bound"]
    # Widened each time from the bound before, the last said as the check's.
    widened = 60.0
    for _ in range(MODEL_RETRIES):
        widened = round(WIDEN_LOW * widened)
    (bound,) = [
        one for one in choices["xmid_5.00"] if one.setting == "prior.min_shear_velocity_m_per_s"
    ]
    assert (bound.value, bound.origin) == (f"{widened:g}", "check")


def test_the_windows_a_pass_inverts_again_share_the_workers_each_with_its_settings(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, report: ModelReport
) -> None:
    # xmid_5.00 piles at its top layer's least Vs, xmid_7.00's chains do not converge: inverted
    # again in one inversion of the profile, each as its own check asks.
    inverting = Inverting()
    piled = with_bounds(
        report,
        BoundFraction(
            parameter="shear_velocity_m_per_s_of_top_layer", bound="min", value=1.0, fraction=0.5
        ),
    )
    unconverged = report.model_copy(update={"converged": False})
    stand_in(monkeypatch, inverting, {"xmid_5.00": piled, "xmid_7.00": unconverged})

    invert_windows(tmp_path, ["xmid_5.00", "xmid_7.00"], 1)

    again = inverting.calls[1]
    assert set(again) == {"xmid_5.00", "xmid_7.00"}
    (widened, kept), (same, longer) = again["xmid_5.00"], again["xmid_7.00"]
    assert widened.min_shear_velocity_m_per_s == round(WIDEN_LOW * 60.0) and kept == SAMPLING
    assert same == PRIOR
    assert longer.iteration_count == LONGER_RUN_FACTOR * SAMPLING.iteration_count


@pytest.fixture
def coverage(monkeypatch: pytest.MonkeyPatch) -> None:
    def covered(_run_folder: Path, card: SilexCard) -> dict[str, tuple[RangeGap, ...]]:
        return COVERAGE[card.name]

    monkeypatch.setattr(inversion, "silex_model_coverage", covered)


def cards(*names: str) -> list[SilexCard]:
    # Their names alone: the coverage is stood in for.
    return [SilexCard.model_construct(name=name) for name in names]


@pytest.mark.usefixtures("coverage")
def test_the_model_covering_the_most_windows_is_chosen(tmp_path: Path) -> None:
    chosen = covering_silex_model(tmp_path, cards("two", "three", "none"))
    assert chosen is not None and chosen.name == "three"


@pytest.mark.usefixtures("coverage")
def test_of_models_covering_as_many_the_first_is_chosen(tmp_path: Path) -> None:
    chosen = covering_silex_model(tmp_path, cards("two_too", "two", "none"))
    assert chosen is not None and chosen.name == "two_too"


@pytest.mark.usefixtures("coverage")
def test_no_model_is_chosen_when_none_covers_a_window(tmp_path: Path) -> None:
    assert covering_silex_model(tmp_path, cards("none")) is None
    assert covering_silex_model(tmp_path, []) is None

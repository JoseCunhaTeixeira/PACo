"""The windows' inversions as the workflow's record says them (a window failed, or whose chains did
not converge; the user's bounds and iterations), and the Silex model the petrophysical inversion is
asked with: the one covering the most windows."""

from collections.abc import Sequence
from pathlib import Path

import pytest
from sigpipe.applications.line.inversion import OnWindow
from sigpipe.applications.line.manifest import InversionOutcome
from sigpipe.objects.inversion.inversion import FreeLayers, InversionResult, Sampling
from sigpipe.objects.inversion.silex import RangeGap, SilexCard
from sigpipe.objects.measures.report import ModelReport

from paco.workflow import inversion
from paco.workflow.inversion import PRIOR, RETRY_FACTOR, covering_silex_model, invert_windows
from paco.workflow.record import Failure

# What each model's trained range leaves out of each window's mode 0 (sigpipe's range_gaps).
COVERAGE: dict[str, dict[str, tuple[RangeGap, ...]]] = {
    "two": {"xmid_5.00": (), "xmid_7.00": ("ends_early",), "xmid_9.00": ()},
    "two_too": {"xmid_5.00": (), "xmid_7.00": (), "xmid_9.00": ("too_fast",)},
    "three": {"xmid_5.00": (), "xmid_7.00": (), "xmid_9.00": ()},
    "none": {"xmid_5.00": ("starts_late",), "xmid_7.00": ("too_slow",), "xmid_9.00": ("too_fast",)},
}


def test_a_window_whose_chains_did_not_converge_is_inverted_again_and_a_failure_recorded(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    calls: list[tuple[tuple[str, ...], int]] = []
    told: list[tuple[int, int]] = []

    # xmid_7.00's chains do not converge, and its second inversion fails; xmid_9.00's fails.
    def inverting(
        _run_folder: Path, units: Sequence[str], _prior: object, sampling: Sampling, *_: object,
        on_window: OnWindow, **__: object,
    ) -> tuple[InversionOutcome, ...]:  # fmt: skip
        calls.append((tuple(units), sampling.iteration_count))
        outcomes = (
            (InversionOutcome(unit="xmid_7.00", error_type="RuntimeError", message="lost"),)
            if len(calls) > 1
            else (
                InversionOutcome(unit="xmid_5.00", duration_s=1.0),
                InversionOutcome(unit="xmid_7.00", duration_s=1.0),
                InversionOutcome(unit="xmid_9.00", error_type="ValueError", message="no curve"),
            )
        )
        for done, outcome in enumerate(outcomes, 1):
            on_window(done, len(outcomes), outcome)
        return outcomes

    def reported(folder: Path) -> ModelReport:
        return ModelReport.model_construct(converged=folder.name != "xmid_7.00")

    def loaded(_folder: Path) -> InversionResult:
        return result

    bounds = FreeLayers(
        min_shear_velocity_m_per_s=60.0,
        max_shear_velocity_m_per_s=900.0,
        min_depth_m=0.5,
        max_depth_m=20.0,
    )
    result = InversionResult.model_construct(prior=bounds, sampling=inversion.SAMPLING)
    monkeypatch.setattr(inversion, "invert_line", inverting)
    monkeypatch.setattr(inversion, "load_model_report", reported)
    monkeypatch.setattr(inversion, "load_result", loaded)

    choices, failures = invert_windows(
        tmp_path,
        ["xmid_5.00", "xmid_7.00", "xmid_9.00"],
        1,
        on_progress=lambda done, total: told.append((done, total)),
    )

    # Each inversion told as it finished, the one done again among those to do.
    assert told == [(1, 3), (2, 3), (3, 3), (4, 4)]
    iterations = inversion.SAMPLING.iteration_count
    assert calls == [
        (("xmid_5.00", "xmid_7.00", "xmid_9.00"), iterations),
        (("xmid_7.00",), RETRY_FACTOR * iterations),
    ]
    # Its first inversion kept, said not converged; the one that failed has no choices.
    assert set(choices) == {"xmid_5.00", "xmid_7.00"}
    assert choices["xmid_7.00"][-1].why == "sigpipe's sampling; its chains did not converge"
    assert choices["xmid_5.00"][-1].why == "sigpipe's sampling; its chains converged"
    assert failures == (
        Failure(where="xmid_7.00", error="inverted again: RuntimeError: lost"),
        Failure(where="xmid_9.00", error="ValueError: no curve"),
    )


def test_the_users_iterations_invert_no_window_again_and_their_bounds_are_every_windows(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # xmid_7.00's chains do not converge, its iterations the user's: not inverted again. Each
    # window inverted with the user's deepest interface: no choice made for it, nor for the
    # iterations.
    calls: list[tuple[object, Sampling]] = []

    def inverting(
        _run_folder: Path, units: Sequence[str], prior: object, sampling: Sampling, *_: object,
        **__: object,
    ) -> tuple[InversionOutcome, ...]:  # fmt: skip
        calls.append((prior, sampling))
        return tuple(InversionOutcome(unit=unit, duration_s=1.0) for unit in units)

    def reported(folder: Path) -> ModelReport:
        return ModelReport.model_construct(converged=folder.name != "xmid_7.00")

    def loaded(_folder: Path) -> InversionResult:
        return result

    prior = PRIOR.replace(max_depth_m=12.0)
    sampling = Sampling(iteration_count=50_000)
    bounds = prior.replace(
        min_shear_velocity_m_per_s=60.0, max_shear_velocity_m_per_s=900.0, min_depth_m=0.5
    )
    result = InversionResult.model_construct(prior=bounds, sampling=sampling)
    monkeypatch.setattr(inversion, "invert_line", inverting)
    monkeypatch.setattr(inversion, "load_model_report", reported)
    monkeypatch.setattr(inversion, "load_result", loaded)

    choices, failures = invert_windows(
        tmp_path, ["xmid_5.00", "xmid_7.00"], 1, prior=prior, sampling=sampling, retry=False
    )

    assert calls == [(prior, sampling)] and failures == ()
    for unit in ("xmid_5.00", "xmid_7.00"):
        assert [(choice.setting, choice.value) for choice in choices[unit]] == [
            ("prior.min_shear_velocity_m_per_s", "60"),
            ("prior.max_shear_velocity_m_per_s", "900"),
            ("prior.min_depth_m", "0.5"),
        ]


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

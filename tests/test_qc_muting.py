"""The mute trial: a mute kept only where it gives more windows passing G3 than no mute, without
losing the long wavelengths; never over a muting the user gave, nor on a passive line."""

from pathlib import Path
from typing import Any

import numpy as np
import pytest
from sigpipe.algorithms.presets import make_preset
from sigpipe.base.acquisition import LinearAcquisition
from sigpipe.base.coordinate import Coordinate
from sigpipe.base.stream import Stream
from sigpipe.dataio.run import find_run, list_runs

from paco.evaluation.defects import REFRACTED
from paco.evaluation.defects import _refracted as refracted  # pyright: ignore[reportPrivateUsage]
from paco.qc import LINE, QCConfig, compare_settings, latest, process_line, read_attempts
from paco.qc.coherence import CoherenceRules
from paco.qc.g1_signal import SignalThresholds, judge_fast_arrivals
from paco.qc.models import GateResult, Metric, Override
from paco.qc.muting import (
    MuteChoice,
    MuteRules,
    MuteTrial,
    _decide,  # pyright: ignore[reportPrivateUsage]
    describe_mutes,
    given_muting,
    line_trigger,
    mutable,
    read_mute_choice,
)
from paco.settings import Settings

CONE: dict[str, Any] = {"method": "mute", "vmin": 113.5, "vmax": 332.7, "width": 0.05, "taper": 20}
WIDER: dict[str, Any] = {"method": "mute", "vmin": 75.6, "vmax": 499.1, "width": 0.05, "taper": 20}
STANDARD: dict[str, Any] = {
    "method": "mute",
    "vmin": 80.0,
    "vmax": 1_500.0,
    "width": 0.05,
    "taper": 20,
}


def _trial(candidate: str, muting: dict[str, Any] | None, passed: int, longest: float) -> MuteTrial:
    return MuteTrial(
        candidate=candidate,  # pyright: ignore[reportArgumentType]
        muting=muting,
        verdicts=("pass",) * passed + ("reject",) * (15 - passed),
        passed=passed,
        wavelengths_m=(5.0, longest),
    )


def _first_breaks(error: float | None) -> GateResult:
    metric = Metric(name="trigger_error_s", value=error, passed=True)
    return GateResult(gate="G1", unit="1.dat", verdict="pass", metrics=(metric,))


def test_the_trigger_is_set_where_the_first_breaks_put_the_shots_before_the_mutes() -> None:
    # The files say the shot comes 20 ms in, the first breaks put it 15 to 19 ms earlier: every
    # record's trigger at their median, 3 ms in, so that each mute cuts around the shot.
    files = {"1.dat": 0.02, "2.dat": 0.02, "3.dat": 0.02}
    early = {
        name: _first_breaks(error)
        for name, error in zip(files, (-0.015, -0.017, -0.019), strict=True)
    }

    trigger, (note,) = line_trigger(early, files, 0.01)

    assert trigger == {"trigger": {"t0": 0.003}}
    assert note.startswith(
        "trigger t0 0.003 s: where the first breaks put the shots, 17 ms before their files' "
        "trigger (the median of the 3 records G1 kept), set before the mute trial"
    )
    # Within G1's limit, or not measured: the files' triggers stay; never before the start.
    assert line_trigger({"1.dat": _first_breaks(-0.004)}, files, 0.01) == ({}, ())
    assert line_trigger({"1.dat": _first_breaks(None)}, files, 0.01) == ({}, ())
    assert line_trigger({"1.dat": _first_breaks(-0.03)}, files, 0.01)[0] == {"trigger": {"t0": 0}}


def test_the_mute_most_windows_pass_is_kept_the_tightest_on_a_tie() -> None:
    none = _trial("none", None, 12, 39.5)

    # One more window passing: the cone kept.
    assert _decide([none, _trial("cone", CONE, 13, 55.5)])[0].candidate == "cone"
    # As many as no mute: the mute, the tighter.
    assert _decide([none, _trial("cone", CONE, 12, 39.5)])[0].candidate == "cone"
    # Tied on the most: the narrowest velocity window, the cone's 113.5 to 332.7 m/s.
    tied = [none, _trial("standard", STANDARD, 14, 60), _trial("wider", WIDER, 14, 59),
            _trial("cone", CONE, 14, 53)]  # fmt: skip
    assert _decide(tied)[0].candidate == "cone"
    # The wider cone, 75.6 to 499.1 m/s, tighter than the standard mute's 80 to 1500 m/s.
    assert _decide(tied[:3])[0].candidate == "wider"


def test_more_windows_passing_win_over_deeper_curves() -> None:
    # The count first: 14 windows passing with curves to 30 m, against 10 to 40 m.
    none = _trial("none", None, 10, 40.0)
    assert _decide([none, _trial("cone", CONE, 14, 30.0)])[0].candidate == "cone"


def test_the_trial_says_each_candidate_and_why_it_was_not_kept(tmp_path: Path) -> None:
    trials = [
        _trial("none", None, 13, 17.0),
        _trial("cone", CONE, 14, 17.0).model_copy(
            update={"refused": "+1 trial windows passing against no mute, 2 more needed"}
        ),
    ]
    choice = MuteChoice(
        chosen="none",
        muting=None,
        cone_m_s=(170.2, 185.0, 221.8),
        length=9,
        xmids=(1.0, 2.0),
        trials=tuple(trials),
        notes=("muting none: the mute trial.",),
    )
    (tmp_path / "mute.json").write_text(choice.model_dump_json(), encoding="utf-8")

    assert describe_mutes(choice) == (
        "no mute (kept): 13 of 15 trial windows passed G3, wavelengths 5 to 17 m",
        "the cone 113.5 to 332.7 m/s: 14 of 15 trial windows passed G3, wavelengths 5 to 17 m; "
        "not kept: +1 trial windows passing against no mute, 2 more needed",
    )
    assert read_mute_choice(tmp_path) == choice
    assert read_mute_choice(tmp_path / "elsewhere") is None


@pytest.mark.parametrize(
    ("mode", "can"), [("active", True), ("passive-active", True), ("passive", False)]
)
def test_only_a_shots_line_is_muted(mode: str, can: bool) -> None:
    assert mutable(make_preset(mode)) == can


def test_a_muting_the_user_gave_has_no_trial() -> None:
    assert given_muting({"muting": {"method": "mute", "vmin": 100, "vmax": 600}})
    assert not given_muting({"masw": {"length": 24}})
    assert not given_muting(None)


def _shot(refraction: float) -> Stream:
    """A surface wave at 200 m/s from a source 2 m before the first of 24 receivers 1 m apart,
    and with `refraction`, a head wave at 1200 m/s of that amplitude relative to it."""
    rng = np.random.default_rng(0)
    ts = np.arange(1_000) / 1_000.0
    receivers = tuple(Coordinate(x=2.0 + i, y=0.0, z=0.0) for i in range(24))
    acquisition = LinearAcquisition(source=Coordinate(x=0.0, y=0.0, z=0.0), receivers=receivers)
    xt = rng.standard_normal((24, ts.size)) * 0.01

    def wavelet(tau: np.ndarray) -> np.ndarray:
        return np.where(tau >= 0, tau * np.exp(-40 * tau) * np.cos(40 * np.pi * tau), 0.0) * 108.7

    for i, offset in enumerate(acquisition.offsets):
        xt[i] += wavelet(ts - offset / 200.0) + refraction * wavelet(ts - offset / 1_200.0)
    return Stream(xt=xt, ts=ts, sampling_freq=1_000.0, acquisition=acquisition)


def test_g1_mutes_a_record_whose_arrivals_outrun_the_cone() -> None:
    thresholds = SignalThresholds()
    passed = GateResult(gate="G1", unit="1.mseed", verdict="pass")

    clean = judge_fast_arrivals(passed, _shot(0.0), 0.0, CONE, thresholds, 3.0)
    refracted = judge_fast_arrivals(passed, _shot(1.0), 0.0, CONE, thresholds, 3.0)

    (measured,) = clean.metrics
    assert clean.verdict == "pass" and measured.name == "fast_arrivals" and measured.passed
    # A head wave as strong as the surface wave: the record muted around the cone.
    assert refracted.verdict == "retry"
    (flag,) = refracted.flags
    assert flag.name == "fast_arrivals" and isinstance(flag.action, Override)
    assert flag.action.overrides == {"muting": CONE}


@pytest.mark.slow
def test_the_demo_line_is_tried_with_mutes_and_keeps_the_most_passing(
    demo_input_dir: Path, tmp_path: Path
) -> None:
    settings = Settings(input_dir=demo_input_dir, output_dir=tmp_path, workers=2)

    report = process_line(
        "active_test_profile", {"masw": {"length": 24, "step": 24}}, settings, QCConfig()
    )

    run_folder = find_run(report.run_id, settings)
    choice = read_mute_choice(run_folder)
    # Five candidates on the ladder's 27 sample windows; the most passing kept, the tightest on a
    # tie (the narrowest velocity window).
    assert choice is not None
    assert [trial.candidate for trial in choice.trials] == [
        "none", "standard", "wider", "cone", "tight",
    ]  # fmt: skip
    assert {len(trial.verdicts) for trial in choice.trials} == {CoherenceRules().trials}
    best = max(trial.passed for trial in choice.trials)
    widths = {
        trial.candidate: float(trial.muting["vmax"]) / float(trial.muting["vmin"])
        for trial in choice.trials
        if trial.passed == best and trial.muting is not None
    }
    assert choice.chosen == (min(widths, key=widths.__getitem__) if widths else "none")
    # Every candidate with the shots' trigger where their first breaks put them, 18 ms before
    # the files' 20 ms.
    assert choice.trigger == {"t0": 0.0016}
    # The line takes it: its note among the line's changes, the records muted as it says.
    line = latest(read_attempts(run_folder), LINE, "phase_shift")
    assert line is not None
    noted = any(note.startswith("muting mute") for note in line.notes)
    assert noted == (choice.muting is not None)
    # Given by the user, a muting is theirs: no trial.
    muted = {
        "masw": {"length": 24, "step": 24},
        "muting": {"method": "mute", "vmin": 100.0, "vmax": 900.0},
    }
    given = process_line("active_test_profile", muted, settings, QCConfig())
    assert read_mute_choice(find_run(given.run_id, settings)) is None


@pytest.mark.slow
def test_compare_tries_settings_apart_from_the_runs(demo_input_dir: Path, tmp_path: Path) -> None:
    settings = Settings(input_dir=demo_input_dir, output_dir=tmp_path, workers=2)
    variants = [{"masw": {"length_m": 16.5}}, {"masw": {"length": 24}}]

    compared = compare_settings("active_test_profile", variants, "depth", settings, QCConfig())

    first, second = compared.variants
    # The length in metres converted: 16.5 m are 12 receivers 1.5 m apart.
    assert (first.length, second.length) == (12, 24)
    assert first.windows == second.windows == 9
    depths = {variant.label: variant.depth_m for variant in compared.variants}
    assert compared.best == max(depths, key=lambda label: depths[label] or 0.0)
    assert compared.did.startswith(
        "Compared 2 variants of active_test_profile on the depth of investigation"
    )
    assert compared.table[0].startswith("variant 1") and "(best)" in " ".join(compared.table)
    # No run made or changed, and the trials' working files removed once compared.
    assert list_runs(settings) == []
    assert not (tmp_path / "active_test_profile" / "compare").exists()


@pytest.mark.slow
def test_strong_refractions_are_muted_with_the_tight_cone(
    demo_input_dir: Path, tmp_path: Path
) -> None:
    # The evaluation's active_refracted, its head wave at 0.8 of each trace's peak: it pulls the
    # gathers' fast quartile up; their median holds, and its tight cone takes the head wave out
    # of the line's windows of 24 receivers.
    name, _, velocity, ratio = REFRACTED
    inputs = tmp_path / "inputs"
    refracted(demo_input_dir / "active_test_profile", inputs / name, velocity, ratio)
    settings = Settings(input_dir=inputs, output_dir=tmp_path / "outputs", workers=2)

    report = process_line(name, {"masw": {"length": 24, "step": 24}}, settings, QCConfig())

    choice = read_mute_choice(find_run(report.run_id, settings))
    assert choice is not None and choice.chosen == "tight"
    none, *_, tight = choice.trials
    assert tight.passed == max(trial.passed for trial in choice.trials) > none.passed
    # The cone widened keeps the head wave; the tight cone, around the median, alone cuts it.
    assert choice.cone_m_s is not None
    _, median, fast = choice.cone_m_s
    assert median * MuteRules().widening < velocity < fast * MuteRules().widening

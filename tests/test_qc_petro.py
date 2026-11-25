"""The petrophysical inversion the QC way: the range check, G7 on each window, G8 along the line,
on made-up measures, then the whole flow on active_test_profile's 25 shots, where the one bundled
Silex model covers one of the two curves G4 passes (the other starts above the 22 Hz and ends
below the 43 Hz it needs). Needs sigpipe's silex and santiludo extras."""

import importlib.util
import shutil
from pathlib import Path

import numpy as np
import pytest
from local_lines import ACTIVE, PROFILE_SHOTS, link_active, present
from sigpipe.masw.quality.line import Series
from sigpipe.masw.runs import RunError, find_run, run_processing
from sigpipe.masw.runs.history import forget

if not all(importlib.util.find_spec(name) for name in ("santiludo", "keras", "keras_nlp")):
    pytest.skip("needs PACo's petro extra", allow_module_level=True)

from sigpipe.masw.inversion.measuring import BandFit, ModelFit
from sigpipe.masw.petro.measuring import PetroMeasures

from paco.qc import (
    Budgets,
    Flag,
    GateResult,
    Keep,
    PetroLineThresholds,
    PetroThresholds,
    QCConfig,
    archived_attempts,
    downstream,
    invert_petro_line,
    judge_petro,
    judge_petro_line,
    judge_run,
    petro_models,
    read_attempts,
)
from paco.qc.petro import MEASURES_FILE
from paco.settings import Settings

GRAND_EST = "grand_est_15-50hz_193-415mps"


def _measures(misfits: tuple[float | None, ...], n_missing: int = 0) -> PetroMeasures:
    bands = tuple(
        BandFit(wavelength_m=(2.0 * i + 1, 2.0 * i + 2), n_points=4, misfit=misfit, residual=0.01)
        for i, misfit in enumerate(misfits)
    )
    known = [misfit for misfit in misfits if misfit is not None]
    return PetroMeasures(
        silex_model=GRAND_EST,
        fit=ModelFit(
            model="petro",
            misfit=max(known) if known else None,
            n_missing=n_missing,
            bands=bands,
        ),
        soils=("silt", "sand"),
        thicknesses_m=(2.0, 6.0),
        ns=(8, 9),
        water_table_m=3.0,
        vs_at_depths=((1.0, 180.0), (2.0, 220.0)),
    )


def test_a_soil_column_that_gives_the_curve_back_passes_g7() -> None:
    result = judge_petro("xmid_4.00", _measures((0.8, 1.2, None)), PetroThresholds())

    assert result.verdict == "pass" and not result.flags
    metrics = {metric.name: metric for metric in result.metrics}
    assert metrics["misfit_middle"].value == 1.2 and metrics["misfit_long"].passed
    assert metrics["water_table"].value == 3.0


def test_g7_rejects_a_misfit_and_says_what_could_change_it() -> None:
    alone = judge_petro("xmid_4.00", _measures((0.8, 2.6, 1.0)), PetroThresholds())
    other = judge_petro("xmid_4.00", _measures((0.8, 2.6, 1.0)), PetroThresholds(), ["alps_x"])

    (flag,) = alone.flags
    assert alone.verdict == "reject" and flag.name == "misfit" and not flag.fixable
    assert "2.6 at middle wavelengths (3-4 m)" in flag.message
    assert "no other model covers this curve" in flag.message
    assert "invert_petro with alps_x" in other.flags[0].message and other.flags[0].fixable


def test_g7_rejects_points_without_a_mode_or_without_uncertainties() -> None:
    no_mode = judge_petro("xmid_4.00", _measures((0.8, 1.0, None), n_missing=2), PetroThresholds())
    unweighed = judge_petro("xmid_4.00", _measures((None, None, None)), PetroThresholds())

    assert no_mode.verdict == "reject" and no_mode.flags[0].name == "no_mode"
    assert unweighed.verdict == "reject" and unweighed.flags[0].name == "no_uncertainty"


def _profiles(off: float = 1.0) -> list[Series]:
    """Five windows of Vs by depth, the middle one `off` times the others."""
    depths = np.array([1.0, 2.0, 3.0])
    return [
        Series(f"xmid_{x:.2f}", x, depths, np.array([180.0, 220.0, 260.0]) * (off if x == 3 else 1))
        for x in (1.0, 2.0, 3.0, 4.0, 5.0)
    ]


def _tables(middle: float = 1.5) -> dict[str, float]:
    return {f"xmid_{x:.2f}": middle if x == 3 else 1.5 for x in (1.0, 2.0, 3.0, 4.0, 5.0)}


def test_g8_passes_a_line_whose_windows_agree() -> None:
    results = judge_petro_line(_profiles(), _tables(), {}, PetroLineThresholds())

    assert [result.verdict for result in results] == ["pass"] * 6
    assert results[-1].unit == "line"


def test_g8_leaves_out_an_outlier_the_curves_do_not_show() -> None:
    vs = judge_petro_line(_profiles(off=1.4), _tables(), {}, PetroLineThresholds())
    table = judge_petro_line(_profiles(), _tables(middle=4.0), {}, PetroLineThresholds())

    assert [result.verdict for result in vs[:5]] == ["pass", "pass", "reject", "pass", "pass"]
    assert vs[2].flags[0].name == "petro_outlier" and "rock physics' Vs" in vs[2].flags[0].message
    assert table[2].verdict == "reject" and "water table" in table[2].flags[0].message


def test_g8_compares_the_water_table_in_metres_and_only_close_windows() -> None:
    # 0.5 m among 1.5 m ones: one of the model's steps, 67 % relative.
    one_step = judge_petro_line(_profiles(), _tables(middle=0.5), {}, PetroLineThresholds())
    # The middle window 40 steps from the others, with a water table 5 m deeper.
    far = [
        Series(
            one.unit,
            40.0 if one.xmid == 3 else one.xmid,
            one.x,
            one.values * 1.4 ** (one.xmid == 3),
        )
        for one in _profiles()
    ]
    alone = judge_petro_line(far, _tables(middle=8.0), {}, PetroLineThresholds())

    assert one_step[2].verdict == "pass"
    water = {metric.name: metric for metric in one_step[2].metrics}["water_table_jump"]
    assert (water.value, water.unit) == (1.0, "m")
    (lone,) = [result for result in alone if result.unit == "xmid_3.00"]
    assert lone.verdict == "pass" and not lone.flags  # no neighbour within 3 steps


def test_g8_keeps_a_change_the_curves_show_too() -> None:
    curve = GateResult(
        gate="G4",
        unit="xmid_3.00",
        verdict="pass",
        flags=(
            Flag(
                name="shared_change",
                message="The curve changes with one side.",
                stage="picking",
                action=Keep(note="geology"),
            ),
        ),
    )

    results = judge_petro_line(
        _profiles(off=1.4), _tables(), {"xmid_3.00": curve}, PetroLineThresholds()
    )

    assert results[2].verdict == "pass" and results[2].flags[0].name == "petro_change"


def test_g8_needs_two_models_for_a_section() -> None:
    (window, line) = judge_petro_line(_profiles()[:1], _tables(), {}, PetroLineThresholds(), (2.0,))

    assert window.verdict == "pass" and line.verdict == "reject"
    assert line.flags[0].name == "gaps"


def test_redoing_the_seismic_inversion_keeps_the_petrophysical_one() -> None:
    assert "petro_inversion" not in downstream("inversion")
    assert downstream("picking") == ("picking", "inversion", "petro_inversion")


@pytest.fixture(scope="module")
def judged(tmp_path_factory: pytest.TempPathFactory) -> tuple[Settings, str, Path]:
    """active_test_profile's 25 shots in 24-receiver windows every 12, judged up to G4 with no
    retry: the 7 shots of the other tests give no curve the model covers."""
    present(ACTIVE)
    root = tmp_path_factory.mktemp("petro")
    inputs = root / "inputs"
    inputs.mkdir()
    link_active(inputs, PROFILE_SHOTS)
    settings = Settings(input_dir=inputs, output_dir=root / "outputs", workers=2)
    with pytest.MonkeyPatch.context() as patch:
        patch.chdir(root)
        windows = {"masw": {"length": 24, "step": 12}}
        run_id = run_processing("active_test_profile", "active", windows, settings).run_id
        judge_run(run_id, settings, QCConfig(budgets=Budgets(per_gate_and_unit=0)))
    return settings, run_id, find_run(run_id, settings)


@pytest.mark.slow
def test_a_model_says_how_many_curves_it_covers(judged: tuple[Settings, str, Path]) -> None:
    settings, run_id, _ = judged

    choice = petro_models(run_id, settings)

    # Counted on the curves not rejected (G3 and G4 passed or flagged them): G3 passes 2 of the 7
    # windows, flags 4 and rejects 1.
    (card,) = choice.models
    assert (card.name, card.n_covered) == (GRAND_EST, 2)
    assert card.covers == "2 of the 6 curves not rejected; 4 end below 43 Hz; 2 start above 22 Hz"
    assert card.trained_on == (
        "15-50 Hz, 193-415 m/s; soils clay, loam, silt, sand; up to 4 layers down to 20 m; "
        "water tables 1-10 m"
    )
    assert choice.next.startswith(f"Call invert_petro with model {GRAND_EST}")


@pytest.mark.slow
def test_the_covered_curves_are_inverted_and_judged(judged: tuple[Settings, str, Path]) -> None:
    settings, run_id, run_folder = judged

    report, described = invert_petro_line(run_id, GRAND_EST, settings)

    petro = [a for a in read_attempts(run_folder) if a.stage == "petro_inversion"]
    windows = [a for a in petro if a.unit != "line"]
    assert len(windows) == 2  # the curves the model covers
    for window in windows:
        assert window.parameters == {"model": GRAND_EST} and window.status == "succeeded"
        assert {"G7", "G8"} <= set(window.results)
        assert (run_folder / window.unit / MEASURES_FILE).exists()
    line = next(unit for unit in report.units if unit.unit == "line")
    assert line.verdicts["G8"] == "pass"  # two models: a section
    assert described.startswith(f"Silex model {GRAND_EST} covers 2 of the 6 curves not rejected.")
    assert "Left out, outside its range: 4 end below 43 Hz; 2 start above 22 Hz." in described
    assert "The 2 models G7 and G8 passed: soils by thickness" in described
    assert (run_folder / "PetroInversion_Section_0000.png").exists()

    # Again: a new inversion replaces the last, nothing of it kept: each window afresh, the first
    # one's files and attempt gone, what it was run with carried.
    invert_petro_line(run_id, GRAND_EST, settings)

    for window in windows:
        assert archived_attempts(run_folder / window.unit) == ()
        assert (run_folder / window.unit / MEASURES_FILE).exists()
    again = [
        a for a in read_attempts(run_folder) if a.stage == "petro_inversion" and a.unit != "line"
    ]
    assert [(a.attempt, a.replaced) for a in again] == [(1, {"model": GRAND_EST})] * 2


@pytest.mark.slow
def test_a_soil_column_made_by_hand_is_kept_or_replaced_as_the_user_chooses(
    judged: tuple[Settings, str, Path], tmp_path: Path
) -> None:
    source_settings, run_id, source = judged
    settings = source_settings.model_copy(update={"output_dir": tmp_path / "outputs"})
    shutil.copytree(source.parent.parent, tmp_path / "outputs")
    run_folder = find_run(run_id, settings)
    invert_petro_line(run_id, GRAND_EST, settings)
    # The two windows the model covers.
    unit, other = sorted(
        {
            a.unit
            for a in read_attempts(run_folder)
            if a.stage == "petro_inversion" and a.unit != "line"
        }
    )
    window = run_folder / unit
    # Made again in PAC's Petrophysical inversion page: the assistant's history of it erased,
    # as PAC does.
    forget(run_folder, unit, "petro_inversion", later=False, results=False)
    made = (window / MEASURES_FILE).read_bytes()

    # The line inverted again: the other window alone, the one made by hand kept as it is.
    invert_petro_line(run_id, GRAND_EST, settings)
    assert (window / MEASURES_FILE).read_bytes() == made
    assert not (window / "by_hand").exists()
    # Both made by hand: nothing else to invert, said so.
    forget(run_folder, other, "petro_inversion", later=False, results=False)
    with pytest.raises(RunError, match="hold soil columns made by hand, kept as they are"):
        invert_petro_line(run_id, GRAND_EST, settings)
    assert (window / MEASURES_FILE).read_bytes() == made

    invert_petro_line(run_id, GRAND_EST, settings, replace_hand=True)

    (aside,) = (window / "by_hand").iterdir()
    assert aside.name.startswith("petro_inversion_")
    assert (aside / MEASURES_FILE).read_bytes() == made
    assert (window / MEASURES_FILE).exists()


@pytest.mark.slow
def test_an_unknown_model_is_refused(judged: tuple[Settings, str, Path]) -> None:
    settings, run_id, _ = judged

    with pytest.raises(ValueError, match="Unknown bundled Silex model 'nowhere'"):
        invert_petro_line(run_id, "nowhere", settings)

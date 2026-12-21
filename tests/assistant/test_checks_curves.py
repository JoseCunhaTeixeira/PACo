"""A window's curve of mode 0 checked as the original's G3 (paco.assistant.checks.curves), on the
computed profile's middle window: a clean curve passes, the air wave refuses, a mode jump re-picked
within the band cut at the jump and then a narrower corridor, too few points re-picked with
looser rules, more of the ridge never under its floor, a pick off its data re-picked where
it stands out, sharpness and prominence marking only by default, a band the user gave holding
its re-pick back, and a re-pick finding nothing refusing the window."""

import shutil
from pathlib import Path

import numpy as np
import pytest
from sigpipe.algorithms.dispersion.resolution import max_resolvable_wavelength
from sigpipe.algorithms.measures.curve import measure_curve
from sigpipe.applications.profile.folder import IMAGE_FILE, load_image
from sigpipe.applications.profile.picking import CURVES_FILE, load_mode_0, save_pick
from sigpipe.objects.dispersion.dispersion import DispersionCurve
from sigpipe.objects.dispersion.picking import Picking
from sigpipe.objects.measures.limits import CurveLimits
from sigpipe.objects.measures.report import CurveReport, ImageReport, report_path

from paco.assistant.checks.curves import REFUSING, check_window, judge_curve, percent_text
from paco.assistant.checks.retries import Judgement
from paco.assistant.profile import PICKING
from paco.assistant.record import NOTES, Retry
from paco.assistant.session import AssistantSession

# The window the checks start from, the profile's middle: its curve passes every check, its notes
# aside (points beyond the window's reach, a few in the aliasing zone).
MIDDLE = "xmid_24.00"
# The user's band, as a typed fix gives it.
BAND = frozenset({"min_frequency_hz", "max_frequency_hz"})


@pytest.fixture
def window(computed: tuple[Path, AssistantSession], tmp_path: Path) -> Path:
    """The computed profile's middle window, copied: its folder."""
    processing_folder, session = computed
    assert session.run is not None
    folder = tmp_path / session.run / MIDDLE
    shutil.copytree(processing_folder / "profile" / session.run / MIDDLE, folder)
    return folder


def test_a_clean_curve_passes(window: Path) -> None:
    saved_ns = (window / CURVES_FILE).stat().st_mtime_ns

    checked = check_window(window, PICKING, frozenset())

    assert checked.verdict == "passed" and checked.retries == ()
    assert {mark.check for mark in checked.marks} <= NOTES
    assert (window / CURVES_FILE).stat().st_mtime_ns == saved_ns  # not re-picked


def test_an_air_wave_is_refused_without_a_retry(window: Path) -> None:
    _failing(window, "air_wave_fraction", 0.62)

    checked = check_window(window, PICKING, frozenset())

    assert checked.verdict == "refused" and checked.retries == ()
    (air,) = [mark for mark in checked.marks if mark.check == "air_wave"]
    # A share of its wavelength range: each point weighs the metres it covers.
    assert air.refuses and air.said.startswith("62 % of its wavelength range")


def test_a_mode_jump_cuts_the_band_at_the_jump(window: Path) -> None:
    jumped, step_hz = _jumped(window)

    judgement = _judged(window, jumped)

    # The fast third goes, the side with fewer points: the band starts at the step's middle.
    assert "mode_jump" in [mark.check for mark in judgement.marks]
    assert judgement.retries == (
        Retry(checks=("mode_jump",), settings={"min_frequency_hz": round(step_hz, 1)}),
    )


def test_a_cut_band_halves_the_corridor_next(window: Path) -> None:
    jumped, step_hz = _jumped(window)
    cut = PICKING.replace(min_frequency_hz=round(step_hz, 1))

    judgement = _judged(window, jumped, cut)

    assert judgement.retries == (
        Retry(checks=("mode_jump",), settings={"corridor": PICKING.corridor / 2}),
    )


def test_too_few_points_are_re_picked_with_a_looser_rule(window: Path) -> None:
    curve = load_mode_0(window)
    # 6 to 10 m holds 6 wavelengths 10 % apart, under 8: sigpipe's picker already resamples as
    # finely as its grids allow (the picking's fewest points), never a step off them.
    short = _report(window).replace(wavelengths_m=np.linspace(6.0, 10.0, 6))
    few = _with_failing(short, "curve_points", 6, threshold=8)

    (retry,) = _judged(window, curve, PICKING, few).retries

    assert retry.settings == {"min_mode_ratio": 1.2}
    # Over the profile's whole span, a looser mode rule; with it already, more of the ridge.
    wide = _with_failing(_report(window), "curve_points", 3)
    (retry,) = _judged(window, curve, PICKING, wide).retries
    assert retry.settings == {"min_mode_ratio": 1.2}
    looser = PICKING.replace(min_mode_ratio=1.2)
    (retry,) = _judged(window, curve, looser, wide).retries
    assert retry.settings == {"min_relative_coherence": 0.3}
    # Refusing once no re-pick comes.
    marks = _judged(window, curve, PICKING, wide).marks
    assert [mark.check for mark in marks if mark.refuses] == ["too_few_points"]


def test_more_of_the_ridge_never_goes_under_the_floor(window: Path) -> None:
    narrow = _with_failing(_report(window), "wavelength_ratio", 1.2)
    picking = PICKING.replace(min_relative_coherence=0.12)

    judgement = _judged(window, load_mode_0(window), picking, narrow)

    # 0.12 times 0.6 is under 0.1.
    assert judgement.retries == (
        Retry(checks=("narrow_span",), settings={"min_relative_coherence": 0.1}),
    )


def test_a_pick_off_its_data_is_re_picked_where_it_stands_out(window: Path) -> None:
    off = _with_failing(_report(window), "on_data_fraction", 0.4)
    curve = load_mode_0(window)

    (retry,) = _judged(window, curve, PICKING, off).retries

    # The band where it stands out on its data: within the curve's, to a tenth of a Hz.
    assert retry.checks == ("off_the_data",) and set(retry.settings) == BAND
    low_hz, high_hz = retry.settings["min_frequency_hz"], retry.settings["max_frequency_hz"]
    assert curve.frequencies_hz.min() - 0.1 <= low_hz < high_hz <= curve.frequencies_hz.max() + 0.1


def test_sharpness_marks_and_prominence_refuses(window: Path) -> None:
    faint = _with_failing(_with_failing(_report(window), "sharpness", 0.5), "prominence", 0.3)
    # Its ridge standing out nowhere: no band of it as prominent as a limit this high.
    nowhere = faint.replace(
        measures=tuple(
            one.replace(threshold=1e6) if one.name == "prominence" else one
            for one in faint.measures
        )
    )
    curve = load_mode_0(window)

    marks = _judged(window, curve, PICKING, faint).marks
    refused = _judged(window, curve, PICKING, nowhere).marks

    # Sharpness only marks; a faint ridge standing out somewhere is re-picked there, one standing
    # out nowhere refused.
    assert {"not_a_wave", "faint_ridge"} <= {mark.check for mark in marks}
    assert not any(mark.refuses for mark in marks)
    assert [mark.check for mark in refused if mark.refuses] == ["faint_ridge"]


def test_a_given_band_holds_the_retry_back(window: Path) -> None:
    jumped, _ = _jumped(window)
    save_pick(window, load_image(window), jumped)

    checked = check_window(window, PICKING, BAND)

    assert checked.verdict == "marked" and checked.retries == ()
    (held,) = [mark for mark in checked.marks if mark.check == "held_back"]
    assert "min_frequency_hz" in held.said and not held.refuses
    assert load_mode_0(window) == jumped  # not re-picked


def test_the_retries_done_before_count(window: Path) -> None:
    jumped, _ = _jumped(window)
    save_pick(window, load_image(window), jumped)
    guided = Retry(checks=("off_its_neighbours",), settings={}, guide_points=((10.0, 200.0),))

    checked = check_window(window, PICKING, frozenset(), done=(guided, guided))

    # The window's retries spent: its jump stays, marked.
    assert checked.retries == (guided, guided) and checked.verdict == "marked"
    assert "mode_jump" in [mark.check for mark in checked.marks]


def test_a_repick_that_finds_nothing_is_refused(window: Path) -> None:
    jumped, _ = _jumped(window)
    save_pick(window, load_image(window), jumped)
    # A picking no ridge of the image satisfies.
    nowhere = PICKING.replace(min_point_count=1_000)

    checked = check_window(window, nowhere, frozenset())

    # The band cut at the jump, then a looser mode rule: both find nothing.
    assert checked.verdict == "refused"
    assert [retry.checks for retry in checked.retries] == [("mode_jump",), ("no_curve",)]
    assert [mark.check for mark in checked.marks] == ["no_curve"]
    assert not (window / CURVES_FILE).exists()


def _report(folder: Path) -> CurveReport:
    return CurveReport.load(report_path(folder / CURVES_FILE))


def _with_failing(
    report: CurveReport, name: str, value: float, threshold: float | None = None
) -> CurveReport:
    """`report` with its measure `name` failing at `value`, its limit `threshold` where given."""
    limit = {} if threshold is None else {"threshold": threshold}
    measures = tuple(
        one.replace(value=value, passed=False, **limit) if one.name == name else one
        for one in report.measures
    )
    return report.replace(measures=measures)


def _failing(folder: Path, name: str, value: float) -> None:
    """The report of the curve in window folder `folder` saved with its measure `name` failing at
    `value`."""
    _with_failing(_report(folder), name, value).save(report_path(folder / CURVES_FILE))


def _jumped(folder: Path) -> tuple[DispersionCurve, float]:
    """The curve of window folder `folder` 1.5 times as fast over its lowest third of
    frequencies, its picks too, as if it jumped there onto a faster mode, and the step's middle
    (Hz)."""
    curve = load_mode_0(folder)
    frequencies_hz = np.sort(curve.frequencies_hz)
    third = frequencies_hz.size // 3
    step_hz = float(frequencies_hz[third - 1] + frequencies_hz[third]) / 2

    def faster(at_hz: np.ndarray, velocities_m_per_s: np.ndarray) -> np.ndarray:
        return np.where(at_hz < step_hz, 1.5 * velocities_m_per_s, velocities_m_per_s)

    picked_hz, picked_m_per_s = curve.picked_frequencies_hz, curve.picked_velocities_m_per_s
    jumped = curve.replace(
        velocities_m_per_s=faster(curve.frequencies_hz, curve.velocities_m_per_s),
        picked_velocities_m_per_s=None
        if picked_hz is None or picked_m_per_s is None
        else faster(picked_hz, picked_m_per_s),
    )
    return jumped, step_hz


def _judged(
    folder: Path,
    curve: DispersionCurve,
    picking: Picking = PICKING,
    report: CurveReport | None = None,
    refusing: frozenset[str] = REFUSING,
) -> Judgement:
    """`curve` judged on window folder `folder`'s image, picked with `picking`, measured as the
    profile measures it unless its `report` is given."""
    image = load_image(folder)
    report = report or measure_curve(image, curve, CurveLimits())
    image_report = ImageReport.load(report_path(folder / IMAGE_FILE))
    window_length_m = max_resolvable_wavelength(image.acquisition)
    return judge_curve(image, curve, report, image_report, picking, window_length_m, refusing)


def test_a_fraction_said_in_whole_percents_is_never_none_or_all_when_it_is_not() -> None:
    # 0.005 and 0.995 on the edge, a half rounded to even.
    fractions = (0.0, 0.004, 0.005, 0.025, 0.25, 0.995, 0.996, 1.0)
    assert [percent_text(fraction) for fraction in fractions] == [
        "0 %",
        "under 1 %",
        "under 1 %",
        "2 %",
        "25 %",
        "over 99 %",
        "over 99 %",
        "100 %",
    ]

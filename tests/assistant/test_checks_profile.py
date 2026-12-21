"""The curves compared along the profile as the original's G4 (paco.assistant.checks.profile), on
the computed profile: a curve off both sides of neighbours that agree is picked again along their
median curve, a hand curve is never judged but stands as a neighbour, and a window with no
neighbours near is marked so."""

import shutil
from pathlib import Path

import numpy as np
import pytest
from assistant_profiles import WORKERS
from sigpipe.algorithms.measures.profile import Series
from sigpipe.applications.profile.folder import XMID_MARGIN_M, load_image
from sigpipe.applications.profile.manifest import MANIFEST_FILE, RunManifest
from sigpipe.applications.profile.picking import load_mode_0, save_pick

from paco.assistant.checks.profile import (
    GAP_STEPS,
    GUIDE_POINT_COUNT,
    check_profile_curves,
    median_guide,
)
from paco.assistant.record import NOTES, Mark, WindowCheck
from paco.assistant.session import AssistantSession

# The window judged, the profile's middle, and the profile's step between windows (m).
MIDDLE, MIDDLE_M = "xmid_24.00", 24.0
PROFILE_STEP_M = 2.0


@pytest.fixture
def run(computed: tuple[Path, AssistantSession], tmp_path: Path) -> Path:
    """The computed profile's run, copied: its folder."""
    processing_folder, session = computed
    assert session.run is not None
    shutil.copytree(processing_folder / "profile" / session.run, tmp_path / session.run)
    return tmp_path / session.run


def test_a_curve_off_both_sides_is_picked_again_with_its_neighbours_guide(run: Path) -> None:
    _scaled(run / MIDDLE, 1.4)
    checks = _passed(run)

    checked = check_profile_curves(run, checks, WORKERS)

    (guided,) = checked[MIDDLE].retries
    assert guided.checks == ("off_its_neighbours",)
    assert guided.guide_points is not None and len(guided.guide_points) == GUIDE_POINT_COUNT
    # Picked again along its neighbours' curve, it fits them (its notes aside); the others are
    # as they were.
    assert {mark.check for mark in checked[MIDDLE].marks} <= NOTES
    assert checked[MIDDLE].verdict == "passed"
    assert {folder: one for folder, one in checked.items() if folder != MIDDLE} == {
        folder: one for folder, one in checks.items() if folder != MIDDLE
    }


def test_a_change_in_the_ground_along_the_profile_is_kept(run: Path) -> None:
    # The ground faster from xmid 18 m on: each window beside the step shares the change with one
    # side, none is off both.
    faster = [folder for folder, xmid_m in _xmids(run).items() if xmid_m > 18 - XMID_MARGIN_M]
    for folder in faster:
        _scaled(run / folder, 1.4)
    curves = {folder: load_mode_0(run / folder) for folder in _xmids(run)}
    checks = _passed(run)

    checked = check_profile_curves(run, checks, WORKERS)

    # Nothing picked again, nothing refused; the step's windows say the change.
    assert {folder: load_mode_0(run / folder) for folder in _xmids(run)} == curves
    assert all(one.retries == () and one.verdict == "passed" for one in checked.values())
    assert "a_change" in {mark.check for mark in checked["xmid_18.00"].marks}


def test_a_lone_window_is_marked_without_neighbours(run: Path) -> None:
    # Every window within GAP_STEPS profile steps of it refused: none near to judge it by.
    refused = WindowCheck(
        verdict="refused", marks=(Mark(check="air_wave", said="The air wave.", refuses=True),)
    )
    near = [
        folder
        for folder, xmid_m in _xmids(run).items()
        if XMID_MARGIN_M < abs(xmid_m - MIDDLE_M) <= GAP_STEPS * PROFILE_STEP_M + XMID_MARGIN_M
    ]
    checks = {folder: refused if folder in near else one for folder, one in _passed(run).items()}

    checked = check_profile_curves(run, checks, WORKERS)

    lone = checked[MIDDLE]
    assert [mark.check for mark in lone.marks] == ["no_neighbours"]
    assert lone.retries == () and lone.verdict == "passed"
    assert [checked[folder] for folder in near] == [refused] * len(near)


def _xmids(run: Path) -> dict[str, float]:
    """The run's windows' middles by folder (m)."""
    manifest = RunManifest.load(run / MANIFEST_FILE)
    return {window.folder: window.xmid_m for window in manifest.windows}


def _passed(run: Path) -> dict[str, WindowCheck]:
    """Every window of the run as its curve's checks passed it."""
    return dict.fromkeys(_xmids(run), WindowCheck(verdict="passed"))


def _scaled(folder: Path, factor: float) -> None:
    """The curve of window folder `folder` saved `factor` times as fast."""
    curve = load_mode_0(folder)
    faster = curve.replace(velocities_m_per_s=factor * curve.velocities_m_per_s)
    save_pick(folder, load_image(folder), faster)


def test_the_guide_follows_a_steep_median_in_its_wavelengths_order() -> None:
    # Velocity rising faster than wavelength from 15 to 20 m: there the median's frequency rises
    # with its wavelength, a fold no curve of one velocity per frequency holds.
    wavelengths_m = np.linspace(5.0, 40.0, 36)
    velocities_m_per_s = np.interp(wavelengths_m, [5.0, 15.0, 20.0, 40.0], [200, 300, 450, 600])
    series = [
        Series(unit="xmid_1.00", xmid_m=1.0, coordinates=wavelengths_m, values=velocities_m_per_s)
    ]

    guide = median_guide(series)

    # Each point's wavelength longer than the one at a higher frequency: no zigzag.
    guide_wavelengths_m = [velocity / frequency for frequency, velocity in guide]
    assert guide_wavelengths_m == sorted(guide_wavelengths_m, reverse=True)
    assert len(guide) > 2

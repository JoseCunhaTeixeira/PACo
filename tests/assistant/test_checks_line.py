"""The curves compared along the line as the original's G4 (paco.assistant.checks.line), on the
computed line: a curve off both sides of neighbours that agree is picked again along their
median curve, a hand curve is never judged but stands as a neighbour, and a window with no
neighbours near is marked so."""

import shutil
from pathlib import Path

import pytest
from assistant_lines import WORKERS
from sigpipe.applications.line.folder import XMID_MARGIN_M, load_image
from sigpipe.applications.line.manifest import MANIFEST_FILE, RunManifest
from sigpipe.applications.line.picking import load_mode_0, save_pick

from paco.assistant.checks.curves import NOTES
from paco.assistant.checks.line import GAP_STEPS, GUIDE_POINT_COUNT, check_line_curves
from paco.assistant.record import Mark, WindowCheck
from paco.assistant.session import AssistantSession

# The window judged, the line's middle, and the line's step between windows (m).
MIDDLE, MIDDLE_M = "xmid_24.00", 24.0
LINE_STEP_M = 2.0


@pytest.fixture
def run(computed: tuple[Path, AssistantSession], tmp_path: Path) -> Path:
    """The computed line's run, copied: its folder."""
    processing_folder, session = computed
    assert session.run is not None
    shutil.copytree(processing_folder / "line" / session.run, tmp_path / session.run)
    return tmp_path / session.run


def test_a_curve_off_both_sides_is_picked_again_with_its_neighbours_guide(run: Path) -> None:
    _scaled(run / MIDDLE, 1.4)
    checks = _passed(run)

    checked = check_line_curves(run, checks, (), frozenset(), WORKERS)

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


def test_a_trusted_curve_is_never_judged_but_is_a_neighbour(run: Path) -> None:
    # A change picked by hand on two windows, the Auto-pick finding it on the next.
    hand = ("xmid_18.00", "xmid_20.00")
    for folder in (*hand, "xmid_22.00"):
        _scaled(run / folder, 1.4)
    hand_curves = [load_mode_0(run / folder) for folder in hand]
    checks = _passed(run)

    checked = check_line_curves(run, checks, hand, frozenset(), WORKERS)

    # The hand curves neither judged nor picked again, though off their other side.
    assert [checked[folder] for folder in hand] == [checks[folder] for folder in hand]
    assert [load_mode_0(run / folder) for folder in hand] == hand_curves
    # Beside them, the next window's change is shared with one side: kept, not picked again.
    beside = checked["xmid_22.00"]
    assert [mark.check for mark in beside.marks] == ["a_change"]
    assert beside.retries == () and beside.verdict == "passed"


def test_a_lone_window_is_marked_without_neighbours(run: Path) -> None:
    # Every window within GAP_STEPS line steps of it refused: none near to judge it by.
    refused = WindowCheck(
        verdict="refused", marks=(Mark(check="air_wave", said="The air wave.", refuses=True),)
    )
    near = [
        folder
        for folder, xmid_m in _xmids(run).items()
        if XMID_MARGIN_M < abs(xmid_m - MIDDLE_M) <= GAP_STEPS * LINE_STEP_M + XMID_MARGIN_M
    ]
    checks = {folder: refused if folder in near else one for folder, one in _passed(run).items()}

    checked = check_line_curves(run, checks, (), frozenset(), WORKERS)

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

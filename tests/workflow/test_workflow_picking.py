"""Each window's mode 0, as PAC's Auto-pick picks it: the line's windows labelled together, a
window without mode 0 left without a curve, with its reason."""

from pathlib import Path

import numpy as np
import pytest
from sigpipe.base.workspace import Folders
from sigpipe.dataio.dispersion.picks import load_curves
from sigpipe.dataio.run import load_image
from sigpipe.objects.profile import ProcessingMode, Profile
from sigpipe.objects.window import Window
from sigpipe.pipelines.line.folder import IMAGE_FILE, window_folder
from sigpipe.pipelines.line.processing import preset
from sigpipe.pipelines.line.runner import preprocess_records
from synthlines.lines import Line
from workflow_lines import WORKERS, run_folder

from paco.synthetic.scoring import Mode0Score, mode_0_score, windows_within_5
from paco.workflow.picking import pick_mode_0
from paco.workflow.windows import TRIALS_FOLDER, line_length

Lines = dict[str, tuple[Line, Profile, Folders]]


def _imaged(lines: Lines, tmp_path: Path) -> tuple[Line, Profile, Path, list[Window]]:
    """The active line, its profile, and its windows of the line's length imaged in their run's
    folder (the length's trial)."""
    line, profile, folders = lines["active"]
    folder = run_folder(tmp_path)
    processing = preset(ProcessingMode.ACTIVE)
    profile_folder = folders.input_dir / profile.name
    records = preprocess_records(processing, profile, profile_folder, folder, WORKERS)
    chosen, _ = line_length(profile, profile_folder, processing, records, folder, WORKERS)
    return line, profile, folder / TRIALS_FOLDER / f"{chosen.length}", list(chosen.windows)


@pytest.mark.xfail(
    strict=True,
    reason="75 % within 5 % on the records whose modes are excited as a force at the surface"
    " excites them (sigpipe plan 2b): step 1's picking is retuned when PACo's scores are"
    " remade at the synthetic-data stage, never before (the user's order)",
)
def test_mode_0_is_picked_within_5_percent_on_a_clean_line(lines: Lines, tmp_path: Path) -> None:
    line, profile, folder, windows = _imaged(lines, tmp_path)
    choices = pick_mode_0(folder, windows)
    scores: list[Mode0Score] = []
    for window in windows:
        (made,) = choices[window_folder(window.xmid)]
        assert made.setting == "rayleigh_0" and made.value != "none"
        # Mode 0 alone: the skeleton stops at mode 0.
        (mode_0,) = load_curves(folder / window_folder(window.xmid))
        assert mode_0.mode == 0
        order = np.argsort(mode_0.frequencies)
        frequencies, velocities = mode_0.frequencies[order], mode_0.velocities[order]
        x = [profile.receivers[i].x for i in window.receiver_indices]
        scores.append(
            mode_0_score(
                frequencies, velocities, line.truth.mode_0_under(min(x), max(x), frequencies)
            )
        )
    assert windows_within_5(scores) >= 0.8


def test_a_window_without_a_ridge_has_no_curve_and_a_reason(lines: Lines, tmp_path: Path) -> None:
    _, _, folder, windows = _imaged(lines, tmp_path)
    flat, missing = (folder / window_folder(window.xmid) for window in windows[1:3])
    image = load_image(flat)
    image.replace(energies=np.zeros_like(image.energies)).save(flat / IMAGE_FILE)
    (missing / IMAGE_FILE).unlink()
    choices = pick_mode_0(folder, windows)
    for where, reason in ((flat, "holds no ridge"), (missing, "no image")):
        (made,) = choices[where.name]
        assert made.value == "none" and reason in made.why
        assert load_curves(where) == ()
    assert sum(made.value != "none" for (made,) in choices.values()) == len(windows) - 2

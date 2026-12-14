"""Each window's mode 0, as PAC's Auto-pick picks it: the line's windows labelled together, a
window without mode 0 left without a curve, with its reason."""

from pathlib import Path

import numpy as np
from sigpipe.applications.line.folder import IMAGE_FILE, load_image, window_folder
from sigpipe.applications.line.picking import load_curves
from sigpipe.applications.line.processing import ProcessingMode
from sigpipe.applications.line.runner import preprocess_records
from sigpipe.objects.acquisition.profile import Profile
from sigpipe.objects.acquisition.window import Window
from workflow_lines import WORKERS, Lines, run_folder

from paco.presets import preset
from paco.synthetic.scoring import Mode0Score, mode_0_score, windows_within_stds
from paco.synthetic.truth import LineTruth
from paco.workflow.picking import pick_mode_0
from paco.workflow.record import TRIALS_FOLDER
from paco.workflow.windows import line_length


def _imaged(
    lines: Lines, tmp_path: Path, name: str = "active"
) -> tuple[LineTruth, Profile, Path, list[Window]]:
    """The stored line `name`, its profile, and its windows of the line's length imaged in their
    run's folder (the length's trial)."""
    truth, profile, profile_folder = lines[name]
    folder = run_folder(tmp_path)
    processing = preset(ProcessingMode.ACTIVE)
    records = preprocess_records(processing, profile, profile_folder, folder, WORKERS)
    chosen, _ = line_length(profile, processing, records, folder, WORKERS)
    trial = folder / TRIALS_FOLDER / f"{chosen.window_receiver_count}"
    return truth, profile, trial, list(chosen.windows)


def test_mode_0_is_picked_within_its_error_bars_on_a_clean_line(
    lines: Lines, tmp_path: Path
) -> None:
    truth, profile, folder, windows = _imaged(lines, tmp_path, "active_clean")
    choices = pick_mode_0(folder, windows)
    scores: list[Mode0Score] = []
    for window in windows:
        (made,) = choices[window_folder(window.xmid_m)]
        assert made.setting == "rayleigh_0" and made.value != "none"
        # Mode 0 alone: the skeleton stops at mode 0.
        (mode_0,) = load_curves(folder / window_folder(window.xmid_m))
        assert mode_0.mode == 0
        order = np.argsort(mode_0.frequencies_hz)
        frequencies_hz = mode_0.frequencies_hz[order]
        assert mode_0.velocity_stds_m_per_s is not None  # phase velocities: their Lorentzian
        x_m = [profile.receivers[i].x_m for i in window.receiver_indices]
        scores.append(
            mode_0_score(
                frequencies_hz,
                mode_0.velocities_m_per_s[order],
                mode_0.velocity_stds_m_per_s[order],
                truth.mode_under(0, min(x_m), max(x_m), frequencies_hz),
            )
        )
    assert windows_within_stds(scores) >= 0.8


def test_a_window_without_a_ridge_has_no_curve_and_a_reason(lines: Lines, tmp_path: Path) -> None:
    _, _, folder, windows = _imaged(lines, tmp_path)
    flat, missing = (folder / window_folder(window.xmid_m) for window in windows[1:3])
    image = load_image(flat)
    image.replace(energies=np.zeros_like(image.energies)).save(flat / IMAGE_FILE)
    (missing / IMAGE_FILE).unlink()
    choices = pick_mode_0(folder, windows)
    for where, reason in ((flat, "no ridge in its image"), (missing, "no image")):
        (made,) = choices[where.name]
        assert (made.value, made.why) == ("none", reason)
        assert load_curves(where) == ()
    assert sum(made.value != "none" for (made,) in choices.values()) == len(windows) - 2

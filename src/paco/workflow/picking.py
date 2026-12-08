"""Each window's mode 0, as PAC's Auto-pick picks it (step 6 sets its own rule): the line's windows
labelled together, mode 0 where the images hold it, read beside the neighbouring images."""

from collections.abc import Sequence
from pathlib import Path

from sigpipe.algorithms.dispersion.picking.line import WindowLabels, mode_curves
from sigpipe.applications.line.folder import IMAGE_FILE, load_image, window_folder
from sigpipe.applications.line.picking import label_run, labels_said, save_modes
from sigpipe.objects.acquisition.window import Window
from sigpipe.objects.dispersion.dispersion import DispersionCurve, mode_name
from sigpipe.objects.dispersion.picking import LineRules, Picking

from paco.workflow.record import Choice
from paco.workflow.windows import WAVE_TYPE

# The setting each window's choice is of: the fundamental mode of the line's waves (rayleigh_0).
FUNDAMENTAL = mode_name(WAVE_TYPE, 0)


def pick_mode_0(run_folder: Path, windows: Sequence[Window]) -> dict[str, tuple[Choice, ...]]:
    """Each window's mode 0 picked as PAC's Auto-pick picks it (sigpipe's label_run, LineRules'
    defaults: the windows imaged in `run_folder` labelled together) and saved as its picks (the
    files PAC's picking page reads); a window without an image or without mode 0 gets no curve.
    Each window's choice, by folder (xmid_<x>), with its reason."""
    folders = [run_folder / window_folder(window.xmid_m) for window in windows]
    imaged = [folder for folder in folders if (folder / IMAGE_FILE).exists()]
    labels = label_run(imaged, LineRules()) if imaged else {}
    wavelength_step_m = Picking().wavelength_step_m
    choices: dict[str, tuple[Choice, ...]] = {}
    for folder in folders:
        found = labels.get(folder.name)
        curves = (
            [
                curve
                for curve in mode_curves(load_image(folder), found, wavelength_step_m)
                if curve.mode == 0
            ]
            if found is not None
            else []
        )
        if curves:
            save_modes(folder, curves, ())
        choices[folder.name] = (_choice(found, curves),)
    return choices


def _choice(labels: WindowLabels | None, curves: Sequence[DispersionCurve]) -> Choice:
    """A window's mode 0 choice: its band and the labels' margin, or why it has none."""
    if labels is None:
        why = "no image: no curve"
    elif not labels.segments:
        why = "its image holds no ridge: no curve"
    elif 0 not in labels.labels:
        why = f"none of its ridges reads as {FUNDAMENTAL} beside its neighbours': no curve"
    elif not curves:
        why = f"its {FUNDAMENTAL} holds too few points for a curve: no curve"
    else:
        (mode_0,) = curves
        margin = labels_said(labels, wave_type=WAVE_TYPE)["modes"][FUNDAMENTAL].get("margin")
        low_hz, high_hz = float(min(mode_0.frequencies_hz)), float(max(mode_0.frequencies_hz))
        band = f"{low_hz:.3g} to {high_hz:.3g} Hz"
        why = f"read as {FUNDAMENTAL} with the line's windows (PAC's Auto-pick), " + (
            f"by a margin of {margin:g} over the next labelling"
            if margin is not None
            else "no other labelling kept"
        )
        return Choice(setting=FUNDAMENTAL, value=band, why=why)
    return Choice(setting=FUNDAMENTAL, value="none", why=why)

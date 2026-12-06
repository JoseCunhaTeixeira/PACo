"""Each window's mode 0, as PAC's Auto-pick picks it (step 6 sets its own rule): the line's windows
labelled together, mode 0 where the images hold it, read beside the neighbouring images."""

from collections.abc import Sequence
from pathlib import Path

from sigpipe.algorithms.picking.dispersion.lines import LineRules, WindowLabels
from sigpipe.algorithms.picking.dispersion.tracking import PickingParameters
from sigpipe.base.window import MASWWindow
from sigpipe.dataio.dispersion.modes import label_run, labels_said, mode_curves, save_modes
from sigpipe.dataio.run.finding import IMAGE_FILE
from sigpipe.objects.dispersion import DispersionCurve, mode_name
from sigpipe.runs.processing import window_folder

from paco.workflow.record import Choice
from paco.workflow.windows import WAVE_TYPE

# The setting each window's choice is of: the fundamental mode of the line's waves (rayleigh_0).
FUNDAMENTAL = mode_name(WAVE_TYPE, 0)


def pick_mode_0(run_folder: Path, windows: Sequence[MASWWindow]) -> dict[str, tuple[Choice, ...]]:
    """Each window's mode 0 picked as PAC's Auto-pick picks it (sigpipe's label_run, LineRules'
    defaults: the windows imaged in `run_folder` labelled together) and saved as its picks (the
    files PAC's picking page reads, marked picked automatically); a window without an image or
    without mode 0 gets no curve. Each window's choice, by folder (xmid_<x>), with its reason."""
    folders = [run_folder / window_folder(window.xmid) for window in windows]
    imaged = [folder for folder in folders if (folder / IMAGE_FILE).exists()]
    labels = label_run(imaged, LineRules()) if imaged else {}
    step = PickingParameters().wavelength_step
    choices: dict[str, tuple[Choice, ...]] = {}
    for folder in folders:
        found = labels.get(folder.name)
        curves = (
            [curve for curve in mode_curves(folder, found, step) if curve.mode == 0]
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
        band = f"{float(min(mode_0.frequencies)):.3g} to {float(max(mode_0.frequencies)):.3g} Hz"
        why = f"read as {FUNDAMENTAL} with the line's windows (PAC's Auto-pick), " + (
            f"by a margin of {margin:g} over the next labelling"
            if margin is not None
            else "no other labelling kept"
        )
        return Choice(setting=FUNDAMENTAL, value=band, why=why)
    return Choice(setting=FUNDAMENTAL, value="none", why=why)

"""Each window's M0, as PAC's Auto-pick picks it (step 6 sets its own rule): the line's windows
labelled together, M0 where the images hold it, read beside the neighbouring images."""

from collections.abc import Sequence
from pathlib import Path

from sigpipe.algorithms.picking.dispersion.lines import LineRules, WindowLabels
from sigpipe.algorithms.picking.dispersion.tracking import PickingParameters
from sigpipe.base.window import MASWWindow
from sigpipe.dataio.dispersion.modes import label_run, labels_said, mode_curves, save_modes
from sigpipe.dataio.run.finding import IMAGE_FILE
from sigpipe.objects.dispersion import DispersionCurve
from sigpipe.runs.processing import window_folder

from paco.workflow.record import Choice


def pick_m0(run_folder: Path, windows: Sequence[MASWWindow]) -> dict[str, tuple[Choice, ...]]:
    """Each window's M0 picked as PAC's Auto-pick picks it (sigpipe's label_run, LineRules'
    defaults: the windows imaged in `run_folder` labelled together) and saved as its picks (the
    files PAC's picking page reads, marked picked automatically); a window without an image or
    without M0 gets no curve. Each window's choice, by folder (xmid_<x>), with its reason."""
    folders = [run_folder / window_folder(window.xmid) for window in windows]
    imaged = [folder for folder in folders if (folder / IMAGE_FILE).exists()]
    labels = label_run(imaged, LineRules()) if imaged else {}
    step = PickingParameters().wavelength_step
    choices: dict[str, tuple[Choice, ...]] = {}
    for folder in folders:
        found = labels.get(folder.name)
        curves = (
            [curve for curve in mode_curves(folder, found, step) if curve.mode.number == 0]
            if found is not None
            else []
        )
        if curves:
            save_modes(folder, curves, ())
        choices[folder.name] = (_choice(found, curves),)
    return choices


def _choice(labels: WindowLabels | None, curves: Sequence[DispersionCurve]) -> Choice:
    """A window's M0 choice: its band and the labels' margin, or why it has none."""
    if labels is None:
        why = "no image: no curve"
    elif not labels.segments:
        why = "its image holds no ridge: no curve"
    elif 0 not in labels.labels:
        why = "none of its ridges reads as M0 beside its neighbours': no curve"
    elif not curves:
        why = "its M0 holds too few points for a curve: no curve"
    else:
        (m0,) = curves
        margin = labels_said(labels)["modes"]["M0"].get("margin")
        band = f"{float(min(m0.frequencies)):.3g} to {float(max(m0.frequencies)):.3g} Hz"
        why = "read as M0 with the line's windows (PAC's Auto-pick), " + (
            f"by a margin of {margin:g} over the next labelling"
            if margin is not None
            else "no other labelling kept"
        )
        return Choice(setting="M0", value=band, why=why)
    return Choice(setting="M0", value="none", why=why)

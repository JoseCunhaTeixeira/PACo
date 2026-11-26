"""A window's pick and its lasso, for the model to see and edit. Every pick is made in a lasso:
the tracker's is its corridor over its kept points (each kept point its column's brightest peak
within it, as PAC's lasso picks), a drawn one's its polygon. Given back to pick (how=lasso), edited
where the pick went wrong, a lasso is picked inside as PAC's lasso picks it."""

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from pydantic import ValidationError
from sigpipe.algorithms.picking.dispersion.tracking import (
    PickedMode,
    PickingParameters,
    pick_modes,
)
from sigpipe.base.dispersion_image import DispersionImage

from paco.qc.log import latest, read_attempts

# How far the vertices given as text may stray from a corridor's edges, in velocity.
TOLERANCE = 0.05
# Ways of picking with no picker's lasso: the curve deleted, or picked in PAC and checked as is.
UNLASSOED = ("delete", "judge")


@dataclass(frozen=True)
class WindowPick:
    """A window's latest pick, made again from its attempt's parameters: how it was made, its
    parameters and its M0; none when it has no pick of the picker's."""

    how: str
    parameters: PickingParameters | None = None
    mode: PickedMode | None = None

    @property
    def lasso(self) -> list[tuple[float, float]] | None:
        """Its lasso as vertices [f Hz, v m/s], closed as drawn: a drawn lasso's own, the
        tracker's corridor over its kept points thinned to the vertices that hold it within 5 %;
        None without a pick."""
        if self.parameters is not None and self.parameters.lasso is not None:
            return [(float(f), float(v)) for f, v in self.parameters.lasso]
        polygon = self.mode.lasso if self.mode is not None else None
        if polygon is None:
            return None
        half = len(polygon) // 2
        return [*_thinned(polygon[:half]), *_thinned(polygon[half:])]


def window_pick(run_folder: Path, folder: str, image: DispersionImage) -> WindowPick:
    """The window's latest pick made again, as its attempt logged it (the picker is
    deterministic, and a lasso is in its parameters)."""
    attempt = latest(read_attempts(run_folder), folder, "picking")
    if attempt is None or attempt.status != "succeeded":
        return WindowPick(how="none")
    how = attempt.how or "tracker"
    if how in UNLASSOED:
        return WindowPick(how=how)
    try:
        parameters = PickingParameters.model_validate(attempt.parameters)
    except ValidationError:
        return WindowPick(how=how)
    modes = pick_modes(image, parameters)
    return WindowPick(how=how, parameters=parameters, mode=modes[0] if modes else None)


def describe_pick(picked: WindowPick) -> str:
    """A window's pick as the model reads it, to see what it holds and edit its lasso: how it
    was made, its kept points, its lasso's vertices, and where a drawn lasso's edge cuts the
    ridge or its peaks are noise."""
    mode = picked.mode
    if mode is None or not mode.kept.any():
        match picked.how:
            case "delete":
                return "Its curve was deleted."
            case "judge":
                return "Its curve was picked in PAC: no lasso of the picker's."
            case "none":
                return "It has no pick."
            case _:
                return f"Its pick ({picked.how}) keeps no point."
    kept = mode.kept
    fs, vs = mode.frequencies[kept], mode.velocities[kept]
    wavelengths = vs / fs
    drawn = picked.parameters is not None and picked.parameters.lasso is not None
    vertices = picked.lasso or []
    whose = "drawn" if drawn else "the tracker's corridor over them"
    said = (
        f"Its pick ({picked.how}): {int(kept.sum())} points kept, {fs.min():.1f}-{fs.max():.1f} Hz, "
        f"λ {wavelengths.min():.3g}-{wavelengths.max():.3g} m; its lasso ({whose}, "
        f"{len(vertices)} vertices [f Hz, v m/s]): {_vertices(vertices)}."
    )
    if drawn:
        cut = mode.frequencies[mode.pinned]
        if cut.size:
            said += (
                f" Its edge cuts the ridge at {_bands(cut, mode.frequencies)}, no peak inside "
                "there: widen it, or leave the gap where the image holds no ridge (a streak, a "
                "smear)."
            )
        faint = mode.frequencies[~mode.pinned & ~mode.kept]
        if faint.size:
            said += (
                f" Its peaks stand under the noise floor at {_bands(faint, mode.frequencies)}: "
                "noise, no pick there."
            )
    return said


def _bands(cut: np.ndarray, frequencies: np.ndarray) -> str:
    """The columns `cut` as bands of neighbouring columns of `frequencies`, in Hz."""
    column = float(np.min(np.diff(frequencies))) if frequencies.size > 1 else 1.0
    breaks = np.flatnonzero(np.diff(cut) > 1.5 * column) + 1
    bands = [
        f"{band[0]:.1f} Hz" if band.size == 1 else f"{band[0]:.1f}-{band[-1]:.1f} Hz"
        for band in np.split(cut, breaks)
    ]
    return ", ".join(bands)


def _thinned(edge: Sequence[tuple[float, float]]) -> list[tuple[float, float]]:
    """The vertices of `edge` that keep it within TOLERANCE in velocity (Douglas-Peucker, on
    ln v against f): its ends, and each vertex the line between those kept strays most from."""
    fs = np.array([f for f, _ in edge], dtype=float)
    logs = np.log(np.array([v for _, v in edge], dtype=float))
    keep = {0, len(edge) - 1}
    pending = [(0, len(edge) - 1)]
    while pending:
        first, last = pending.pop()
        if last - first < 2:
            continue
        within = np.arange(first + 1, last)
        span = fs[last] - fs[first]
        share = (fs[within] - fs[first]) / span if span else np.zeros(within.size)
        line = logs[first] + share * (logs[last] - logs[first])
        errors = np.abs(logs[within] - line)
        worst = int(np.argmax(errors))
        if errors[worst] > TOLERANCE:
            middle = int(within[worst])
            keep.add(middle)
            pending += [(first, middle), (middle, last)]
    return [edge[index] for index in sorted(keep)]


def _vertices(vertices: Sequence[tuple[float, float]]) -> str:
    return "[" + ", ".join(f"[{f:.1f}, {v:.0f}]" for f, v in vertices) + "]"

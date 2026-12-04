"""A window's pick and its lasso, as look gives them to the model: the tracker's corridor over its
kept points, thinned to a few vertices that still hold them; a drawn lasso as it was drawn, with
where its edge cuts the ridge."""

import math

import numpy as np
from matplotlib.path import Path
from sigpipe.algorithms.picking.dispersion.tracking import PickingParameters, pick_modes
from sigpipe.base import Coordinate, DispersionImage, LinearAcquisition, VelocityType

from paco.autonomous.sensors.lassos import WindowPick, describe_pick

# 24 receivers 1 m apart, a ridge from 400 m/s at low frequencies down to 150, 15 % wide.
ACQUISITION = LinearAcquisition(
    source=Coordinate(x=0.0, y=0.0, z=0.0),
    receivers=tuple(Coordinate(x=2.0 + k, y=0.0, z=0.0) for k in range(24)),
)
FS = np.arange(5.0, 60.25, 0.25)
VS = np.arange(1.0, 801.0)


def m0(frequencies: np.ndarray) -> np.ndarray:
    return 150 + 250 * np.exp(-frequencies / 15)


def _image() -> DispersionImage:
    centre = m0(FS)[:, None]
    floor = 1 / math.sqrt(len(ACQUISITION.receivers))
    fv_map = floor / 2 + 0.8 * np.exp(-0.5 * ((VS - centre) / (0.15 * centre)) ** 2)
    return DispersionImage(
        fv_map=fv_map, fs=FS, vs=VS, type=VelocityType.PHASE, acquisition=ACQUISITION
    )


def test_the_trackers_lasso_is_its_corridor_in_a_few_vertices() -> None:
    image = _image()
    parameters = PickingParameters()
    (mode,) = pick_modes(image, parameters)
    picked = WindowPick(how="tracker", parameters=parameters, mode=mode)

    vertices = picked.lasso
    assert vertices is not None
    # Thinned: a smooth corridor in a handful of vertices, still holding every kept point.
    assert len(vertices) <= 16
    inside = Path(np.array(vertices)).contains_points(
        np.column_stack([mode.frequencies[mode.kept], mode.velocities[mode.kept]])
    )
    assert inside.all()
    said = describe_pick(picked)
    assert said.startswith(f"Its pick (tracker): {int(mode.kept.sum())} points kept, 5.0-60.0 Hz")
    assert f"its lasso (the tracker's corridor over them, {len(vertices)} vertices" in said


def test_a_drawn_lasso_is_given_back_with_where_its_edge_cuts_the_ridge() -> None:
    image = _image()
    # Its top 10 % under the ridge from 20 to 25 Hz: there the columns only rise to its edge.
    top = [(float(f), float(m0(f)) * (0.9 if 20 <= f <= 25 else 1.3)) for f in FS[::4]]
    lasso = [*top, *((f, 0.75 * float(m0(np.asarray(f)))) for f, _ in top[::-1])]
    parameters = PickingParameters(lasso=tuple(lasso))
    (mode,) = pick_modes(image, parameters)
    picked = WindowPick(how="lasso", parameters=parameters, mode=mode)

    assert picked.lasso == lasso
    said = describe_pick(picked)
    assert "its lasso (drawn," in said
    assert "Its edge cuts the ridge at 20.0-25.0 Hz, no peak inside there" in said


def test_a_drawn_lasso_says_where_its_peaks_are_noise() -> None:
    image = _image()
    # Above 45 Hz the ridge fades under the noise floor (1/sqrt(24)).
    faded = image.fv_map.copy()
    faded[FS > 45] = 0.15 * np.exp(-0.5 * ((VS - m0(FS[FS > 45])[:, None]) / 30) ** 2)
    image = DispersionImage(
        fv_map=faded, fs=FS, vs=VS, type=VelocityType.PHASE, acquisition=ACQUISITION
    )
    top = [(float(f), 1.3 * float(m0(f))) for f in FS[::4]]
    lasso = [*top, *((f, 0.75 * float(m0(np.asarray(f)))) for f, _ in top[::-1])]
    parameters = PickingParameters(lasso=tuple(lasso))
    (mode,) = pick_modes(image, parameters)

    assert not mode.kept[mode.frequencies > 45].any()
    said = describe_pick(WindowPick(how="lasso", parameters=parameters, mode=mode))
    assert "Its peaks stand under the noise floor at 45.2-59.8 Hz: noise, no pick there." in said


def test_no_lasso_without_a_pick_of_the_pickers() -> None:
    assert WindowPick(how="delete").lasso is None
    assert describe_pick(WindowPick(how="delete")) == "Its curve was deleted."
    assert describe_pick(WindowPick(how="judge")).startswith("Its curve was picked in PAC")

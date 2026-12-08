"""The tests' grounds: a column of elastic layers written as tuples at a position along a line
(layered), and a column's layers back as tuples (layers_of)."""

import numpy as np
from sigpipe.objects.coordinate import Coordinate
from sigpipe.objects.grounds.velocity_model import VelocityModel

# A column's thicknesses, shear and compressional velocities and densities.
type Layers = tuple[tuple[float, ...], tuple[float, ...], tuple[float, ...], tuple[float, ...]]


def layered(
    thicknesses_m: tuple[float, ...] | np.ndarray,
    shear_velocities_m_per_s: tuple[float, ...] | np.ndarray,
    compressional_velocities_m_per_s: tuple[float, ...] | np.ndarray,
    densities_kg_per_m3: tuple[float, ...] | np.ndarray | None,
    position_m: float = 0.0,
) -> VelocityModel:
    """A column of these layers (the half-space last; densities None when not known) at
    `position_m` (m along a line), at elevation 0, with no spread."""
    return VelocityModel(
        thicknesses_m=np.array(thicknesses_m, dtype=float),
        shear_velocities_m_per_s=np.array(shear_velocities_m_per_s, dtype=float),
        compressional_velocities_m_per_s=np.array(compressional_velocities_m_per_s, dtype=float),
        densities_kg_per_m3=None
        if densities_kg_per_m3 is None
        else np.array(densities_kg_per_m3, dtype=float),
        shear_velocity_stds_m_per_s=np.zeros(len(thicknesses_m)),
        position=Coordinate(x_m=position_m, y_m=0.0, z_m=0.0),
    )


def layers_of(column: VelocityModel) -> Layers:
    """`column`'s thicknesses, shear and compressional velocities and densities, as tuples."""
    assert column.densities_kg_per_m3 is not None  # the tests' columns hold theirs
    return (
        tuple(column.thicknesses_m.tolist()),
        tuple(column.shear_velocities_m_per_s.tolist()),
        tuple(column.compressional_velocities_m_per_s.tolist()),
        tuple(column.densities_kg_per_m3.tolist()),
    )

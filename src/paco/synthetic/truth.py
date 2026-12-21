"""A synthetic profile's truth, which only PACo uses (it tunes PACo's workflow; sigpipe holds none):
what the profile's ground makes true of its records. It is made from the profile's description once,
when PACo models the profile (profiles.model_synthetic_profile), written beside it (TRUTH_FILE) and
read back by the scores (load_truth).

It holds the ground's column (`columns`) under each receiver and halfway between neighbours (the
lattice: the middle of every window of whatever length) and, at those positions, each mode's true
curve (`curves`, by mode name: rayleigh_0, rayleigh_1, rayleigh_2): the phase velocities of the
Rayleigh mode at GRID_FREQUENCIES_HZ where it exists (a mode missing at every frequency of a
position has no curve there, and none at all where no position has it). What the profile drew and
applied (each shot's position and time, the bad traces) is sigpipe's, read with its own function.

Q's effect: SPECFEM2D's attenuation is one quality factor Q in every layer, which gives every
velocity of the ground the factor (f / Q_REFERENCE_FREQUENCY_HZ)^gamma, gamma = arctan(1 / Q) / pi
(Kjartansson's constant Q), so that a mode at f travels as its elastic curve does at the shifted
frequency f_s = f (f / Q_REFERENCE_FREQUENCY_HZ)^-gamma, times that factor: at
Q_REFERENCE_FREQUENCY_HZ it is the elastic one, faster above it and slower below. This is an
approximation (one Q in every layer, to first order in 1/Q): SPECFEM2D's standard
linear solids make the attenuation over their band, and the curves are not SPECFEM2D's own
dispersion. A profile with no quality factor (elastic) keeps its elastic curves. A mode whose root
lies at or above the half-space's Vs is no wave trapped near the surface: missing."""

import math
from functools import cached_property
from pathlib import Path

import numpy as np
from sigpipe.algorithms.forward.dispersion.seismic import mode_velocities
from sigpipe.algorithms.forward.waveform.fullwave.runs import Q_REFERENCE_FREQUENCY_HZ
from sigpipe.applications.profile.modeling import (
    ProfileDescription,
    described_ground,
    receiver_positions_m,
)
from sigpipe.objects.dispersion.dispersion import DispersionCurve, mode_name
from sigpipe.objects.dispersion.sections import DispersionSection
from sigpipe.objects.grounds.velocity_model import VelocityModel, VelocitySection
from sigpipe.objects.model import Model

from paco.synthetic.families import GRID_FREQUENCIES_HZ

# The file of a profile's truth, beside the profile's own (its folder).
TRUTH_FILE = "truth.json"
# The Rayleigh modes the truth holds a curve of.
MODES = (0, 1, 2)
# A span (m) this short is read at its point: far over the float noise of positions along a profile
# (1e-12 m and less), far under the lattice's step (half a receiver spacing), along which 1/c is
# linear.
POINT_MARGIN_M = 1e-6


class ProfileTruth(Model):
    """What is true of a profile: the ground's `columns` at the lattice (the receivers and the
    middle of each pair of neighbours) and each mode's true `curves` there (a DispersionSection
    by mode name, one curve a position of the lattice where the mode exists at any frequency of
    GRID_FREQUENCIES_HZ)."""

    columns: VelocitySection
    curves: dict[str, DispersionSection]

    def column_at(self, position_m: float) -> VelocityModel:
        """The true ground under `position_m` (m along the profile): the nearest column of the
        lattice, beyond its ends the end's."""
        return self.columns.column(position_m)

    def curves_of(self, mode: int) -> DispersionSection | None:
        """The true curves of Rayleigh mode `mode` along the lattice, None where the mode exists
        under no position."""
        return self.curves.get(mode_name("rayleigh", mode))

    def mode_under(
        self, mode: int, start_m: float, end_m: float, frequencies_hz: np.ndarray
    ) -> np.ndarray:
        """The phase velocity (m/s) of Rayleigh mode `mode` (one of MODES) under the span from
        `start_m` to `end_m` (m along the profile, either way round) at `frequencies_hz` (Hz, one
        dimension): that of the span's slowness, the mean of 1/c along it, 1/c the lattice's
        curves' at each point of the lattice and linear between them (and between
        GRID_FREQUENCIES_HZ), the ground's end's beyond the lattice; a span POINT_MARGIN_M long or
        less, at its point. NaN where the mode is missing at a point the span reads, and at
        frequencies outside GRID_FREQUENCIES_HZ."""
        frequencies_hz = np.asarray(frequencies_hz, dtype=float)
        if frequencies_hz.ndim != 1:
            raise ValueError(
                f"frequencies_hz must be one-dimensional, got shape {frequencies_hz.shape}"
            )
        positions_m = self.columns.positions_m
        low_m, high_m = min(start_m, end_m), max(start_m, end_m)
        inside_m = positions_m[(positions_m > low_m) & (positions_m < high_m)]
        points_m = np.concatenate(([low_m], inside_m, [high_m]))
        # The slowness at each point of the span (points, GRID) by linear interpolation along the
        # profile, then at the frequencies asked by linear interpolation along the grid.
        along = _interpolated(points_m, positions_m, self._slownesses_s_per_m[mode])
        slownesses_s_per_m = np.array(
            [
                np.interp(frequencies_hz, GRID_FREQUENCIES_HZ, row, left=np.nan, right=np.nan)
                for row in along
            ]
        )
        if high_m - low_m <= POINT_MARGIN_M:
            return 1.0 / slownesses_s_per_m[0]
        widths_m = np.diff(points_m)[:, None]
        mean = np.sum(widths_m * (slownesses_s_per_m[:-1] + slownesses_s_per_m[1:]) / 2, axis=0) / (
            high_m - low_m
        )
        return 1.0 / mean

    @cached_property
    def _slownesses_s_per_m(self) -> dict[int, np.ndarray]:
        """The slowness (s/m) of each Rayleigh mode of MODES, by number, at each lattice position
        (rows) and each frequency of GRID_FREQUENCIES_HZ (columns), NaN where its curve does not
        hold it."""
        slownesses: dict[int, np.ndarray] = {}
        for mode in MODES:
            slownesses_s_per_m = np.full(
                (self.columns.positions_m.size, GRID_FREQUENCIES_HZ.size), np.nan
            )
            section = self.curves_of(mode)
            if section is not None:
                rows = np.searchsorted(self.columns.positions_m, section.positions_m)
                for row, curve in zip(rows, section.curves, strict=True):
                    held = np.searchsorted(GRID_FREQUENCIES_HZ, curve.frequencies_hz)
                    slownesses_s_per_m[row, held] = 1.0 / curve.velocities_m_per_s
            slownesses[mode] = slownesses_s_per_m
        return slownesses


def profile_truth(description: ProfileDescription) -> ProfileTruth:
    """The truth of the profile `description` describes: its ground's columns at the lattice of its
    receivers and the curves of each mode of MODES there, with Q's effect (the module says how)
    where the description gives a quality factor."""
    ground = described_ground(description)
    lattice_m = _lattice_m(np.array(receiver_positions_m(description.receivers)))
    columns = [ground.column(float(position_m)) for position_m in lattice_m]
    velocities_m_per_s = np.array(
        [_true_velocities(column, description.quality_factor) for column in columns]
    )  # (positions, modes, GRID)
    curves: dict[str, DispersionSection] = {}
    for mode in MODES:
        made = [
            _curve(column, mode, row)
            for column, row in zip(columns, velocities_m_per_s[:, mode], strict=True)
            if np.isfinite(row).any()
        ]
        if made:
            curves[mode_name("rayleigh", mode)] = DispersionSection(curves=tuple(made))
    return ProfileTruth(columns=VelocitySection(models=tuple(columns)), curves=curves)


def load_truth(folder: Path) -> ProfileTruth:
    """The truth of the profile in `folder` (TRUTH_FILE, which model_synthetic_profile writes)."""
    return ProfileTruth.load(folder / TRUTH_FILE)


def _lattice_m(receivers_m: np.ndarray) -> np.ndarray:
    """The receivers' positions and the middle of each pair of neighbours, in order."""
    middles_m = (receivers_m[:-1] + receivers_m[1:]) / 2
    return np.sort(np.concatenate([receivers_m, middles_m]))


def _true_velocities(column: VelocityModel, quality_factor: float | None) -> np.ndarray:
    """The phase velocities (m/s) of Rayleigh modes MODES of `column` at GRID_FREQUENCIES_HZ
    (modes, frequencies) as a profile of `quality_factor` has them (None: elastic): the elastic
    curves at the shifted frequencies, times the factor (the module says why). NaN where a mode is
    missing."""
    if quality_factor is None:
        return _elastic_velocities(column, GRID_FREQUENCIES_HZ)
    gamma = math.atan(1 / quality_factor) / math.pi
    ratios = GRID_FREQUENCIES_HZ / Q_REFERENCE_FREQUENCY_HZ
    return _elastic_velocities(column, GRID_FREQUENCIES_HZ * ratios**-gamma) * ratios**gamma


def _elastic_velocities(column: VelocityModel, frequencies_hz: np.ndarray) -> np.ndarray:
    """The elastic phase velocities (m/s) of Rayleigh modes MODES of `column` at `frequencies_hz`
    (modes, frequencies): NaN where a mode does not exist, and at or above the half-space's Vs."""
    velocities_m_per_s = mode_velocities(
        column,
        frequencies_hz,
        wave_type="rayleigh",
        velocity_type="phase",
        mode_count=len(MODES),
    )
    velocities_m_per_s[velocities_m_per_s >= column.shear_velocities_m_per_s[-1]] = np.nan
    return velocities_m_per_s


def _curve(column: VelocityModel, mode: int, velocities_m_per_s: np.ndarray) -> DispersionCurve:
    """The curve of `mode` under `column`: `velocities_m_per_s` (on GRID_FREQUENCIES_HZ) where
    they are known, at the column's position under no receivers, as sigpipe models a curve."""
    known = np.isfinite(velocities_m_per_s)
    return DispersionCurve(
        frequencies_hz=GRID_FREQUENCIES_HZ[known],
        velocities_m_per_s=velocities_m_per_s[known],
        wave_type="rayleigh",
        velocity_type="phase",
        mode=mode,
        acquisition=None,
        position=column.position,
    )


def _interpolated(points_m: np.ndarray, positions_m: np.ndarray, rows: np.ndarray) -> np.ndarray:
    """`rows` (one for each of `positions_m`, increasing) read at `points_m` by linear
    interpolation along the positions, the end rows beyond them: (points, columns of rows)."""
    return np.array(
        [np.interp(points_m, positions_m, rows[:, column]) for column in range(rows.shape[1])]
    ).T

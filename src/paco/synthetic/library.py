"""The synthetic library: the fixed set of 180 active lines every step of the adaptive workflow is
scored on (`library`), and 12 of them to look at first (`smoke`). A line of the library is a
LineSpec, what its description draws (`describe`: its ground, drawn when the line is made, which
takes seconds). Every value is drawn from one numpy Generator seeded 2026, spec after spec in a
fixed order, and kept as a plain Python value, so `library() == library()` and a spec can key a
set or a cache.

The set: the lines take the families in turn, seven lines a lateral change, the changes in the
cycle _CHANGES (varying, fault, channel, unchanged, varying, fault, channel, varying): the 28
(family, change) cases are in its first 28 lines, and 21 of the 180 lines (about one in nine) are
unchanged. A spec's other values are drawn in the order below, in realistic ranges:

- Geometry: receivers 24, 48, 72 or 96; spacing 0.5, 1, 1.5, 2, 3 or 5 m; sampling 500, 1000 or
  2000 Hz; duration 1 to 4 s, at least the time waves of 100 m/s take to cross the receivers' span
  where 4 s allows.
- Shots: interior shots every 1, 2, 3, 4, 6 or 8 receivers (`Shots.every`, besides the two end
  shots), between receivers on half the lines (half a spacing off them) and at them on the
  others; a wavelet of min frequency 2 to 10 Hz and max frequency 40 to 66.6 Hz, so that its
  top edge ends inside GRID_FREQUENCIES_HZ (BandWavelet.highest_frequency_hz: the truth holds the
  modes up to 120 Hz); the ground's quality factor log-uniform from 10 to 60 (rounded to 0.1), one
  in every layer; a trigger error on one line in three, half of them constant (1 to 20 ms) and
  half varying (the least 1 to 10 ms, the most 5 ms or more above it, up to 20 ms).
- Noise: SNR 10, 20 or 40 dB; 0 to 3 bursts and 0 to 3 spikes; 0 to 3 bad traces, each of a random
  kind at a receiver of its own; white noise on two lines in three and, on one in three, noise
  limited to a band like machinery's or wind's (a low edge of 1 to 20 Hz, 5 to 40 Hz wide). The
  bands are drawn last of all, after the 180 specs, so that adding them moved no other value.
- The spec's own seed, which draws its ground and its line's shots, trigger errors and noise.

A line is SPECFEM2D's shots in plane strain, a vertical force each: one geometry for all, the only
one that runs a ground that changes along the line. SPECFEM2D takes minutes a line: the library is
modeled at the synthetic-data step. `smoke` takes the 12 lightest lines (by `_work`, a proxy: the
shots times the width of the section round them times the record's duration, not a fitted cost)
that cover every family, lateral change and shot placement, among the lines at least 40 m long (an
array of 11.5 m, the shortest, resolves no ridge below about 20 Hz)."""

import math

import numpy as np
from sigpipe.algorithms.acquisition.shots import END_SHOT_SPACING_COUNTS, interior_shot_positions_m
from sigpipe.applications.line.modeling import (
    ChangingGround,
    LineDescription,
    LineNoise,
    Receivers,
    Recording,
    Shots,
    ShotSource,
    receiver_positions_m,
)
from sigpipe.objects.forward.modeling import Specfem2D
from sigpipe.objects.forward.noises import BAD_KINDS, BadKind
from sigpipe.objects.forward.wavelet import BandWavelet
from sigpipe.objects.grounds.ground import LateralChange
from sigpipe.objects.model import Model

from paco.synthetic.families import Family, draw_line_ground

_SEED = 2_026
# How many lines the library holds.
_COUNT = 180
# The lines take the families in turn, seven lines a change, the changes in this cycle: the 28
# (family, change) cases in the first 28 lines, then the varying changes again, a line in nine
# unchanged.
_CHANGES = (
    LateralChange.VARYING,
    LateralChange.FAULT,
    LateralChange.CHANNEL,
    LateralChange.NONE,
    LateralChange.VARYING,
    LateralChange.FAULT,
    LateralChange.CHANNEL,
    LateralChange.VARYING,
)
_SMOKE = 12
# smoke() takes its lines from those at least this long (m): an array of 11.5 m, the shortest of
# the library, resolves no ridge below about 20 Hz, so it could not show the physics.
_SMOKE_MIN_SPAN_M = 40.0

# Every line's SPECFEM2D settings: plane strain, a vertical force, meshed in rows (the library's
# boundaries each run across its grounds; 3.6 times cheaper to run than free-form over the library).
_SPECFEM2D = Specfem2D(geometry="plane_strain", source_type="vertical", meshing="rows")

# Geometry: the receivers' counts and spacings (m), the sampling frequencies (Hz), the duration (s,
# least and most) of a record, and the slowest surface waves (m/s) a record is long enough for the
# span to cross.
_RECEIVER_COUNTS = (24, 48, 72, 96)
_SPACINGS_M = (0.5, 1.0, 1.5, 2.0, 3.0, 5.0)
_SAMPLING_FREQUENCIES_HZ = (500.0, 1_000.0, 2_000.0)
_DURATION_S = (1.0, 4.0)
_SLOWEST_VELOCITY_M_PER_S = 100.0

# Shots: every so many spacings (Shots.every), between receivers on _BETWEEN of the lines, the
# wavelet's band (Hz) and the ground's quality factor (log-uniform).
_SHOTS_EVERY = (1, 2, 3, 4, 6, 8)
_BETWEEN = 0.5
_MIN_FREQUENCY_HZ = (2.0, 10.0)
_MAX_FREQUENCY_HZ = (40.0, 66.6)  # its top edge ends by 1.8 times its max: inside 120 Hz
_QUALITY_FACTOR = (10.0, 60.0)
# The trigger errors (s): the fraction of the lines having one, the fraction of those constant, the
# range a constant one and the first of a varying one are drawn in, and the least a varying one
# adds.
_TRIGGER = 1 / 3
_CONSTANT = 0.5
_TRIGGER_ERROR_S = (0.001, 0.020)
_VARYING_FIRST_S = (0.001, 0.010)
_VARYING_MORE_S = 0.005

# Noise: the SNRs (dB), the most bursts, spikes and bad traces, the fraction of the lines with
# band-limited noise, its low edge (Hz) and its width (Hz).
_SNRS_DB = (10.0, 20.0, 40.0)
_MOST = 3
_BANDED = 1 / 3
_BAND_LOW_HZ = (1.0, 20.0)
_BAND_WIDTH_HZ = (5.0, 40.0)


class LineSpec(Model):
    """A line of the library before its ground is drawn: its `family` and lateral `change`, its
    receivers (`receiver_count`, `spacing_m` apart from x = 0), `shots`, `record`, the `wavelet`
    of its source, the ground's `quality_factor`, its `noise` and its `seed`, which draws the
    ground and everything the line draws (`describe` makes the line's description of it)."""

    family: Family
    change: LateralChange
    receiver_count: int
    spacing_m: float
    shots: Shots
    record: Recording
    wavelet: BandWavelet
    quality_factor: float
    noise: LineNoise
    seed: int


def library() -> tuple[LineSpec, ...]:
    """The 180 lines of the library, the same every time: the module says how each is drawn."""
    rng = np.random.default_rng(_SEED)
    families = tuple(Family)
    specs: list[LineSpec] = []
    for i in range(_COUNT):
        family = families[i % len(families)]
        change = _CHANGES[i // len(families) % len(_CHANGES)]
        specs.append(_draw(family, change, rng))
    return tuple(_banded(spec, _noise_band(rng)) for spec in specs)


def smoke() -> tuple[LineSpec, ...]:
    """12 lines of `library()`, in its order: the lightest to make (by `_work`) that together
    cover every family, lateral change and shot placement, between receivers or at them, among the
    lines at least _SMOKE_MIN_SPAN_M (40 m) long: an array of 11.5 m, the shortest, resolves no
    ridge below about 20 Hz. From the lightest on, each line that adds one not yet covered is
    taken, and the lightest of the rest fill up the 12 (the pinned set's own take 12 or fewer;
    more would all be kept)."""
    specs = library()
    long_enough = [spec for spec in specs if line_span_m(spec) >= _SMOKE_MIN_SPAN_M]
    lightest = sorted(long_enough, key=_work)
    covered: set[tuple[str, str]] = set()
    chosen: list[LineSpec] = []
    for spec in lightest:
        traits = {
            ("family", spec.family.value),
            ("change", spec.change.value),
            ("shots", "between" if spec.shots.between else "at receivers"),
        }
        if not traits <= covered:
            chosen.append(spec)
            covered |= traits
    rest = [spec for spec in lightest if spec not in chosen]
    chosen += rest[: max(0, _SMOKE - len(chosen))]
    return tuple(spec for spec in specs if spec in chosen)


def describe(spec: LineSpec) -> LineDescription:
    """The description of the line `spec` says: its ground drawn along it from the first draws of
    its seed (paco.synthetic.families.draw_line_ground) for its wavelet's waves, mode 0 guaranteed
    at the lattice of its receivers and the middle of each pair of neighbours, where the truth
    holds its curves (half the spacing, cut into the fewest equal steps of a metre or less, so that
    the lattice stands on its points whatever the floats' rounding), the rest as the spec has it.
    Taking seconds, it is made where it is needed, not by `library`."""
    unit_m = spec.spacing_m / 2
    ground = draw_line_ground(
        spec.family,
        spec.change,
        line_span_m(spec),
        np.random.default_rng(spec.seed),
        lattice_step_m=unit_m / math.ceil(unit_m),
        highest_frequency_hz=spec.wavelet.highest_frequency_hz,
    )
    return LineDescription(
        ground=ChangingGround(ground=ground),
        quality_factor=spec.quality_factor,
        receivers=Receivers(count=spec.receiver_count, spacing_m=spec.spacing_m),
        shots=spec.shots,
        record=spec.record,
        source=ShotSource(wavelet=spec.wavelet),
        noise=spec.noise,
        specfem2d=_SPECFEM2D,
        seed=spec.seed,
    )


def line_span_m(spec: LineSpec) -> float:
    """The length (m) of a line's receivers."""
    return (spec.receiver_count - 1) * spec.spacing_m


def sheet_window_receiver_count(receiver_count: int) -> int:
    """The receivers of the windows a line's sheet shows (scripts/synthetic_sheet.py), and its
    change along the line is read under (scripts/library_change.py): a quarter of the line's
    `receiver_count`, from 5 to 12."""
    return max(5, min(12, receiver_count // 4))


def _pick[T](rng: np.random.Generator, values: tuple[T, ...]) -> T:
    return values[int(rng.integers(len(values)))]


def _uniform(rng: np.random.Generator, bounds: tuple[float, float], digits: int) -> float:
    """A draw in `bounds`, rounded to `digits` decimals (a negative number: to tens, hundreds)."""
    return round(float(rng.uniform(*bounds)), digits)


def _log_uniform(rng: np.random.Generator, bounds: tuple[float, float]) -> float:
    """A draw log-uniform in `bounds`, rounded to 0.1."""
    return round(math.exp(float(rng.uniform(math.log(bounds[0]), math.log(bounds[1])))), 1)


def _draw(family: Family, change: LateralChange, rng: np.random.Generator) -> LineSpec:
    receiver_count = _pick(rng, _RECEIVER_COUNTS)
    spacing_m = _pick(rng, _SPACINGS_M)
    sampling_frequency_hz = _pick(rng, _SAMPLING_FREQUENCIES_HZ)
    span_m = (receiver_count - 1) * spacing_m
    crossing_s = math.ceil(span_m / _SLOWEST_VELOCITY_M_PER_S * 10) / 10
    duration_s = min(_DURATION_S[1], max(_uniform(rng, _DURATION_S, 1), crossing_s))
    every = _pick(rng, _SHOTS_EVERY)
    between = bool(rng.random() < _BETWEEN)
    wavelet = BandWavelet(
        min_frequency_hz=_uniform(rng, _MIN_FREQUENCY_HZ, 1),
        max_frequency_hz=_uniform(rng, _MAX_FREQUENCY_HZ, 1),
    )
    quality_factor = _log_uniform(rng, _QUALITY_FACTOR)
    min_trigger_error_s, max_trigger_error_s = _trigger(rng)
    snr_db = _pick(rng, _SNRS_DB)
    burst_count = int(rng.integers(_MOST + 1))
    spike_count = int(rng.integers(_MOST + 1))
    where = rng.choice(receiver_count, int(rng.integers(_MOST + 1)), replace=False).tolist()
    bad_traces: tuple[tuple[BadKind, int], ...] = tuple(
        (_pick(rng, BAD_KINDS), int(receiver)) for receiver in where
    )
    return LineSpec(
        family=family,
        change=change,
        receiver_count=receiver_count,
        spacing_m=spacing_m,
        shots=Shots(every=every, between=between),
        record=Recording(
            duration_s=duration_s,
            sampling_frequency_hz=sampling_frequency_hz,
            quantity="displacement",
        ),
        wavelet=wavelet,
        quality_factor=quality_factor,
        noise=LineNoise(
            snr_db=snr_db,
            burst_count=burst_count,
            spike_count=spike_count,
            bad_traces=bad_traces,
            min_trigger_error_s=min_trigger_error_s,
            max_trigger_error_s=max_trigger_error_s,
        ),
        seed=int(rng.integers(2**31)),
    )


def _noise_band(rng: np.random.Generator) -> tuple[float, float] | None:
    """None (white noise), or on _BANDED of the lines the band (Hz) of noise like machinery's or
    wind's."""
    if rng.random() >= _BANDED:
        return None
    low_hz = _uniform(rng, _BAND_LOW_HZ, 1)
    return (low_hz, round(low_hz + _uniform(rng, _BAND_WIDTH_HZ, 1), 1))


def _banded(spec: LineSpec, band_hz: tuple[float, float] | None) -> LineSpec:
    """`spec` with its noise limited to `band_hz` (its low and high edges), white where None."""
    low_hz, high_hz = band_hz or (None, None)
    return spec.replace(noise=spec.noise.replace(min_frequency_hz=low_hz, max_frequency_hz=high_hz))


def _trigger(rng: np.random.Generator) -> tuple[float, float]:
    """A line's trigger errors (s): none, constant or varying from shot to shot."""
    if rng.random() >= _TRIGGER:
        return (0.0, 0.0)
    if rng.random() < _CONSTANT:
        error_s = _uniform(rng, _TRIGGER_ERROR_S, 4)
        return (error_s, error_s)
    first_s = _uniform(rng, _VARYING_FIRST_S, 4)
    return (first_s, _uniform(rng, (first_s + _VARYING_MORE_S, _TRIGGER_ERROR_S[1]), 4))


def _work(spec: LineSpec) -> float:
    """About how much SPECFEM2D has to do for `spec`'s line, a proxy to order lines by, not their
    cost in seconds: each shot is a run over the section round it, so the shots times the width of
    the section (the span and the reach of the farthest end shot, the most spacings out
    END_SHOT_SPACING_COUNTS says) times the record's duration."""
    receivers = Receivers(count=spec.receiver_count, spacing_m=spec.spacing_m)
    every = spec.shots.every
    interior_m = (
        ()
        if every is None
        else interior_shot_positions_m(receiver_positions_m(receivers), every, spec.shots.between)
    )
    width_m = line_span_m(spec) + END_SHOT_SPACING_COUNTS[1] * spec.spacing_m
    return (2 + len(interior_m)) * width_m * spec.record.duration_s

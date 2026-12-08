"""The synthetic library: the fixed set of 260 lines every step of the adaptive workflow is scored
on (`library`), and 12 of them light enough for fast tests (`smoke`). Every value is drawn from one
numpy Generator seeded 2026, spec after spec in a fixed order, and kept as a plain Python value, so
`library() == library()` and a spec can key a set or a cache.

The set: 180 active lines, then 40 passive-active ones (the same shots, processed otherwise), then
40 passive ones. Each mode's lines take the families in turn, seven lines a lateral change, the
changes in the cycle _CHANGES (varying, fault, channel, unchanged, varying, fault, channel,
varying): every mode holds the 28 (family, change) cases in its first 28 lines, and 35 lines of
the 260 (about one in eight) are unchanged. A spec's other values are drawn in the order below, in
the plan's ranges and, where the plan gives none, in realistic ones within the modules' limits:

- Geometry: receivers 24, 48, 72 or 96; spacing 0.5, 1, 1.5, 2, 3 or 5 m (the spacings synthlines'
  lattice is exact for); sampling 500, 1000 or 2000 Hz, a passive line's 500 or 1000 (its band ends
  by 60 Hz, and a 2 kHz record holds twice the samples for nothing); duration 1 to 4 s for shots,
  at least the time waves of 100 m/s take to cross the receivers' span where 4 s allows, and 60 to
  300 s, in tens, for a passive line.
- Shots (not on a passive line): interior shots every 1, 2, 3, 4, 6 or 8 receivers (`Shots.every`,
  besides the two end shots), between receivers on half the lines (half a spacing off them, as P2's)
  and at them on the others; a wavelet of min frequency 2 to 10 Hz and max frequency 40 to 66.6 Hz,
  so that its top edge ends inside GRID (BandWavelet.highest_frequency: the modes are known up to
  120 Hz, and a wavelet reaching past it loses its top in the surface waves, which then start before
  their arrival, by a sixth of their peak on the nearest traces at 120 Hz: see
  sigpipe.algorithms.forward.waveform.modal.shots); each mode's strength a factor over what the
  shot's force excites of it (1: the physics alone): mode 0 at 1 over all of GRID (1 to 120 Hz), so
  that the wavelet and the physics alone shape its spectrum (over the wavelet's band its edges would
  apply twice); mode 1 and mode 2, each absent on one line in four and else 0 to 1.2 times what the
  force excites of them, over a high band of the wavelet's (mode 1 from 15 to 50 % of its max
  frequency up to 60 to 100 %, mode 2 from 30 to 60 % up to 70 to 100 %; no mode above mode 2, the
  most the modes' cache holds for the longest line); direct P wave 0.05 to 0.8; head waves 0 to 0.6,
  reflections 0 to 0.2 and the air wave 0 to 0.5, each absent on one line in four; quality factor
  log-uniform from 10 to 60 (rounded to 0.1); a trigger error on one line in three, half of them
  constant (1 to 20 ms) and half varying (the least 1 to 10 ms, the most 5 ms or more above it, up
  to 20 ms). A passive line's content is mode 0 alone, its quality factor log-uniform from 30 to 60,
  and its wavelet a nominal one: it holds no shot, and its field's sources excite mode 0 and mode 1
  as a vertical force excites them (sigpipe's algorithms.forward.waveform.modal.passive) whatever
  its content says, which gives the field its quality factor only.
- Noise: SNR 10, 20 or 40 dB; 0 to 3 bursts and 0 to 3 spikes; traffic on one line in four, 0.5
  to 3 levels; 0 to 3 bad traces, each of a random kind at a receiver of its own; white noise on
  two lines in three and, on one in three, noise limited to a band like machinery's or wind's (a
  low edge of 1 to 20 Hz, 5 to 40 Hz wide). The bands are drawn last of all, after the 260 specs,
  so that adding them moved no other value of a set whose draws had been timed.
- A passive line's field: 50 to 400 sources spread over 30° to 360°, around a direction that
  covers the line's axis (a spread under 180° is centred within 0.4 of its spread of 0° or 180°,
  a wider one covers one of them whichever way it points: otherwise its correlations show
  c / cos θ, not mode 0); the nearest 1 to 2 times the line's length out (at least 100 m), the
  farthest 2 to 4 times as far as that; a band from 1 to 5 Hz up to 20 to 60 Hz.
- The spec's own seed.

Cost: a line takes from a fraction of a second to about three minutes to make, four lines at a
time on 12 cores, each scanning its curves on all of them (sigpipe's THREAD_COUNT): the heaviest
196 s (line 50, the one past three minutes), the median line 8.1 s, the 260 lines 18 minutes; at
most 2.5 GB. `_estimated_time_s` models it, to keep lines near three minutes and to pick `smoke`'s:
the lightest that cover every family, lateral change, mode, traffic and shot placement, among the
lines at least 40 m long (an array of 11.5 m, the shortest, resolves no ridge below about 20 Hz)."""

import math

import numpy as np
from sigpipe.algorithms.forward.families import Family
from sigpipe.algorithms.forward.waveform.modal.paths import GRID_FREQUENCIES_HZ
from sigpipe.objects.forward.modeling import ModeExcitation, PassiveField, ShotContent
from sigpipe.objects.forward.wavelet import BandWavelet, Wavelet
from sigpipe.objects.grounds.ground import LateralChange
from sigpipe.pipelines.steps.forward import BAD_KINDS, BadKind
from synthlines.config import (
    DrawnGround,
    LineFile,
    LineMode,
    Noise,
    Receivers,
    Record,
    Shots,
    Source,
)
from synthlines.lines import lattice_step

_SEED = 2_026
# The modes of the lines in the order they are drawn, and how many lines of each.
_MODES: tuple[tuple[LineMode, int], ...] = (
    ("active", 180),
    ("passive-active", 40),
    ("passive", 40),
)
# Each mode's lines take the families in turn, seven lines a change, the changes in this cycle: the
# 28 (family, change) cases in its first 28 lines, then the varying changes again, a line in eight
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

# Geometry: the receivers' counts and spacings (m), the sampling frequencies (Hz) of a shot line's
# records and a passive line's, the duration (s, least and most) of a shot's and of a passive
# line's, and the slowest surface waves (m/s) a shot's record is long enough for the span to cross.
_RECEIVER_COUNTS = (24, 48, 72, 96)
_SPACINGS_M = (0.5, 1.0, 1.5, 2.0, 3.0, 5.0)
_SAMPLING_FREQUENCIES_HZ = (500.0, 1_000.0, 2_000.0)
_PASSIVE_SAMPLING_FREQUENCIES_HZ = (500.0, 1_000.0)
_SHOT_DURATION_S = (1.0, 4.0)
_PASSIVE_DURATION_S = (60.0, 300.0)
_SLOWEST_VELOCITY_M_PER_S = 100.0

# Shots: every so many spacings (Shots.every), between receivers on _BETWEEN of the lines, the
# quality factor's range on shot lines and on passive lines (log-uniform), the wavelet's band (Hz),
# the share of the lines each of mode 1, mode 2, the head waves, the reflections and the air wave is
# absent from, and the strengths of mode 1 and mode 2 (the most, relative to mode 0's) and of the
# arrivals (relative to mode 0's peak). Mode 1's and mode 2's bands are drawn as shares of the
# wavelet's max frequency: their low edge, then their high.
_SHOTS_EVERY = (1, 2, 3, 4, 6, 8)
_BETWEEN = 0.5
_QUALITY_FACTOR = (10.0, 60.0)
_PASSIVE_QUALITY_FACTOR = (30.0, 60.0)
_MIN_FREQUENCY_HZ = (2.0, 10.0)
_MAX_FREQUENCY_HZ = (40.0, 66.6)  # its top edge ends by 1.8 times its max: inside GRID
_ABSENT = 0.25
_HIGHER_MAX = 1.2
_HIGHER_BANDS = (((0.15, 0.5), (0.6, 1.0)), ((0.3, 0.6), (0.7, 1.0)))
_DIRECT_P_WAVE = (0.05, 0.8)
_HEAD_WAVES = (0.0, 0.6)
_REFLECTIONS = (0.0, 0.2)
_AIR_WAVE = (0.0, 0.5)
# The trigger errors (s): the share of the shot lines having one, the share of those constant, the
# range a constant one and the first of a varying one are drawn in, and the least a varying one
# adds.
_TRIGGER = 1 / 3
_CONSTANT = 0.5
_TRIGGER_ERROR_S = (0.001, 0.020)
_VARYING_FIRST_S = (0.001, 0.010)
_VARYING_MORE_S = 0.005

# Noise: the SNRs (dB), the most bursts, spikes and bad traces, the share of the lines with
# traffic and its strength (levels), the share with band-limited noise, its low edge (Hz) and its
# width (Hz).
_SNRS_DB = (10.0, 20.0, 40.0)
_MOST = 3
_MOVING = 0.25
_TRAFFIC = (0.5, 3.0)
_BANDED = 1 / 3
_BAND_LOW_HZ = (1.0, 20.0)
_BAND_WIDTH_HZ = (5.0, 40.0)

# A passive line's field: the sources, the azimuth spread (degrees), the share of it (0.4) that its
# direction may lie off the axis, where its nearest source lies (times the line's length, and at
# least _NEAREST_MIN_M, m) and its farthest (times the nearest), and its band's edges (Hz).
_SOURCE_COUNTS = (50, 400)
_AZIMUTH_SPREAD_DEGREES = (30.0, 360.0)
_OFF_AXIS = 0.4
_NEAREST = (1.0, 2.0)
_NEAREST_MIN_M = 100.0
_FARTHEST = (2.0, 4.0)
_LOW_FREQUENCY_HZ = (1.0, 5.0)
_HIGH_FREQUENCY_HZ = (20.0, 60.0)
# Mode 0's excitation: strength 1 over every frequency of GRID, so the wavelet alone shapes its
# spectrum (a band as wide as the wavelet's would make its edges apply twice).
_MODE_0 = ModeExcitation(
    mode=0,
    strength=1.0,
    min_frequency_hz=float(GRID_FREQUENCIES_HZ[0]),
    max_frequency_hz=float(GRID_FREQUENCIES_HZ[-1]),
)
# A passive line's content is mode 0 alone, and its wavelet a nominal one that no shot uses (a
# line's file has one): its field's sources excite mode 0 and mode 1 whatever its content says.
_PASSIVE_WAVELET = BandWavelet(min_frequency_hz=5.0, max_frequency_hz=80.0)

# What a line costs to make, in seconds (about): a fit, on the logarithm of the times, to the times
# synthlines' `make_line` took on the library's 260 lines, on one core, four lines at a time, before
# the core scanned every period (see _estimated_time_s); kept, so that the smoke set and the
# library's guard stay as pinned.
_HANKEL_TIME_S = 4.8e-7  # a shot's mode at one receiver and one frequency of its record
_CURVE_TIME_S = 3.5e-6  # a mode's curve of one ground at one frequency of a shot's record
_VEHICLE_TIME_S = 7.3e-3  # a vehicle, per receiver and second of the record it is made over
_FIELD_TIME_S = 1.2e-7  # a field's source at one receiver and one frequency bin of its band
# A shot's record is padded (sigpipe's modal_shot) for waves a tenth as slow as the line's slowest
# Vs, about 100 m/s (_PADDED_VELOCITY_M_PER_S), to cross the farthest shot's distance, and holds
# the wavelet's tail (_TAIL_DURATION_S, about 2 s) too; its frequencies fill GRID's span
# (_GRID_SPAN_HZ, 1 to 120 Hz) as finely as its length says.
_PADDED_VELOCITY_M_PER_S = 10.0
_TAIL_DURATION_S = 2.0
_GRID_SPAN_HZ = 119
# A vehicle is made over at most 20 s (sigpipe's pipelines.steps.forward), and passes during at most
# 3 of a line's shots (synthlines').
_VEHICLE_WINDOW_S = 20.0
_TRAFFIC_RECORDS = 3


def library() -> tuple[LineFile, ...]:
    """The 260 lines of the library (180 active, 40 passive-active, 40 passive), the same every
    time: the module says how each is drawn."""
    rng = np.random.default_rng(_SEED)
    families = tuple(Family)
    files: list[LineFile] = []
    for mode, count in _MODES:
        for i in range(count):
            family = families[i % len(families)]
            change = _CHANGES[i // len(families) % len(_CHANGES)]
            files.append(_draw(mode, family, change, rng))
    return tuple(_banded(file, _noise_band(rng)) for file in files)


def smoke() -> tuple[LineFile, ...]:
    """12 lines of `library()`, in its order: the lightest to make (by `_estimated_time_s`) that
    together cover every family, lateral change and mode, traffic, and shots at and between
    receivers, among the lines at least _SMOKE_MIN_SPAN_M (40 m) long: an array of 11.5 m, the
    shortest, resolves no ridge below about 20 Hz. From the lightest on, each line that adds one
    not yet covered is taken, and the lightest of the rest fill up the 12 (the pinned set's own
    take 12 or fewer; more would all be kept)."""
    files = library()
    long_enough = [f for f in files if line_span_m(f) >= _SMOKE_MIN_SPAN_M]
    lightest = sorted(long_enough, key=_estimated_time_s)
    covered: set[tuple[str, str]] = set()
    chosen: list[LineFile] = []
    for file in lightest:
        ground = drawn(file)
        traits = {
            ("family", ground.family.value),
            ("change", ground.change.value),
            ("mode", file.mode),
        }
        if file.noise.traffic_strength > 0:
            traits.add(("traffic", "heard"))
        if file.mode != "passive":
            traits.add(("shots", "between" if file.shots.between else "at receivers"))
        if not traits <= covered:
            chosen.append(file)
            covered |= traits
    rest = [file for file in lightest if file not in chosen]
    chosen += rest[: max(0, _SMOKE - len(chosen))]
    return tuple(file for file in files if file in chosen)


def drawn(file: LineFile) -> DrawnGround:
    """The drawn ground of a library line: every one of theirs is drawn (TypeError otherwise)."""
    if not isinstance(file.ground, DrawnGround):
        raise TypeError(
            f"A library line's ground is drawn, got a ground of kind {file.ground.kind}"
        )
    return file.ground


def line_span_m(file: LineFile) -> float:
    """The length (m) of a line's receivers."""
    return (file.receivers.count - 1) * file.receivers.spacing


def _pick[T](rng: np.random.Generator, values: tuple[T, ...]) -> T:
    return values[int(rng.integers(len(values)))]


def _uniform(rng: np.random.Generator, bounds: tuple[float, float], digits: int) -> float:
    """A draw in `bounds`, rounded to `digits` decimals (a negative number: to tens, hundreds)."""
    return round(float(rng.uniform(*bounds)), digits)


def _log_uniform(rng: np.random.Generator, bounds: tuple[float, float]) -> float:
    """A draw log-uniform in `bounds`, rounded to 0.1."""
    return round(math.exp(float(rng.uniform(math.log(bounds[0]), math.log(bounds[1])))), 1)


def _sometimes(rng: np.random.Generator, bounds: tuple[float, float]) -> float:
    """A strength drawn in `bounds`, or 0 (absent) on _ABSENT of the lines."""
    return 0.0 if rng.random() < _ABSENT else _uniform(rng, bounds, 2)


def _draw(
    mode: LineMode, family: Family, change: LateralChange, rng: np.random.Generator
) -> LineFile:
    passive = mode == "passive"
    receiver_count = _pick(rng, _RECEIVER_COUNTS)
    spacing_m = _pick(rng, _SPACINGS_M)
    sampling_frequency_hz = _pick(
        rng, _PASSIVE_SAMPLING_FREQUENCIES_HZ if passive else _SAMPLING_FREQUENCIES_HZ
    )
    span_m = (receiver_count - 1) * spacing_m
    if passive:
        duration_s = _uniform(rng, _PASSIVE_DURATION_S, -1)
        shots, wavelet, trigger_error_s = Shots(), _PASSIVE_WAVELET, (0.0, 0.0)
        content = ShotContent(
            mode_excitations=(_MODE_0,),
            quality_factor=_log_uniform(rng, _PASSIVE_QUALITY_FACTOR),
        )
    else:
        crossing_s = math.ceil(span_m / _SLOWEST_VELOCITY_M_PER_S * 10) / 10
        duration_s = min(_SHOT_DURATION_S[1], max(_uniform(rng, _SHOT_DURATION_S, 1), crossing_s))
        every = _pick(rng, _SHOTS_EVERY)
        between = bool(rng.random() < _BETWEEN)
        shots = Shots(every=every, between=between)
        wavelet = BandWavelet(
            min_frequency_hz=_uniform(rng, _MIN_FREQUENCY_HZ, 1),
            max_frequency_hz=_uniform(rng, _MAX_FREQUENCY_HZ, 1),
        )
        content = _content(rng, wavelet)
        trigger_error_s = _trigger(rng)
    snr_db = _pick(rng, _SNRS_DB)
    burst_count = int(rng.integers(_MOST + 1))
    spike_count = int(rng.integers(_MOST + 1))
    traffic_strength = _uniform(rng, _TRAFFIC, 1) if rng.random() < _MOVING else 0.0
    where = rng.choice(receiver_count, int(rng.integers(_MOST + 1)), replace=False).tolist()
    bad: tuple[tuple[BadKind, int], ...] = tuple(
        (_pick(rng, BAD_KINDS), int(receiver)) for receiver in where
    )
    field = _field(rng, span_m) if passive else None
    return LineFile(
        ground=DrawnGround(family=family, change=change),
        mode=mode,
        receivers=Receivers(count=receiver_count, spacing=spacing_m),
        shots=shots,
        record=Record(duration=duration_s, sampling_frequency=sampling_frequency_hz),
        source=Source(wavelet=wavelet, content=content),
        field=field,
        noise=Noise(
            snr_db=snr_db,
            burst_count=burst_count,
            spike_count=spike_count,
            traffic_strength=traffic_strength,
            bad_traces=bad,
            min_trigger_error=trigger_error_s[0],
            max_trigger_error=trigger_error_s[1],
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


def _banded(file: LineFile, band_hz: tuple[float, float] | None) -> LineFile:
    """`file` with its noise limited to `band_hz` (its low and high edges), white where None."""
    low_hz, high_hz = band_hz or (None, None)
    return file.replace(noise=file.noise.replace(min_frequency=low_hz, max_frequency=high_hz))


def _content(rng: np.random.Generator, wavelet: Wavelet) -> ShotContent:
    """Mode 0 over all of GRID, mode 1 and mode 2 over high bands of the wavelet's, the body waves
    and the air wave, and the quality factor. Mode 1's and mode 2's strengths and bands are drawn
    for every line, absent or not (a strength of 0 leaves the mode out); mode 0's is not drawn."""
    mode_excitations = [_MODE_0]
    for mode, (low, high) in enumerate(_HIGHER_BANDS, start=1):
        strength = _sometimes(rng, (0.0, _HIGHER_MAX))
        band_hz = (
            _uniform(
                rng, (low[0] * wavelet.max_frequency_hz, low[1] * wavelet.max_frequency_hz), 1
            ),
            _uniform(
                rng, (high[0] * wavelet.max_frequency_hz, high[1] * wavelet.max_frequency_hz), 1
            ),
        )
        if strength > 0:
            mode_excitations.append(
                ModeExcitation(
                    mode=mode,
                    strength=strength,
                    min_frequency_hz=band_hz[0],
                    max_frequency_hz=band_hz[1],
                )
            )
    return ShotContent(
        mode_excitations=tuple(mode_excitations),
        direct_p_wave=_uniform(rng, _DIRECT_P_WAVE, 2),
        head_waves=_sometimes(rng, _HEAD_WAVES),
        reflections=_sometimes(rng, _REFLECTIONS),
        air_wave=_sometimes(rng, _AIR_WAVE),
        quality_factor=_log_uniform(rng, _QUALITY_FACTOR),
    )


def _trigger(rng: np.random.Generator) -> tuple[float, float]:
    """A shot line's trigger errors (s): none, constant or varying from shot to shot."""
    if rng.random() >= _TRIGGER:
        return (0.0, 0.0)
    if rng.random() < _CONSTANT:
        error_s = _uniform(rng, _TRIGGER_ERROR_S, 4)
        return (error_s, error_s)
    first_s = _uniform(rng, _VARYING_FIRST_S, 4)
    return (first_s, _uniform(rng, (first_s + _VARYING_MORE_S, _TRIGGER_ERROR_S[1]), 4))


def _field(rng: np.random.Generator, span_m: float) -> PassiveField:
    """A passive line's noise field, covering the line's axis (the module says how)."""
    low_hz = _uniform(rng, _LOW_FREQUENCY_HZ, 1)
    high_hz = _uniform(rng, _HIGH_FREQUENCY_HZ, 1)
    spread_degrees = _uniform(rng, _AZIMUTH_SPREAD_DEGREES, 0)
    axis_degrees = _pick(rng, (0.0, 180.0))
    if spread_degrees < 180.0:
        azimuth_degrees = axis_degrees + _uniform(
            rng, (-_OFF_AXIS * spread_degrees, _OFF_AXIS * spread_degrees), 0
        )
    else:
        azimuth_degrees = _uniform(rng, (0.0, 360.0), 0)
    nearest_m = max(_NEAREST_MIN_M, float(math.ceil(float(rng.uniform(*_NEAREST)) * span_m)))
    farthest_m = float(math.ceil(nearest_m * float(rng.uniform(*_FARTHEST))))
    source_count = int(rng.integers(_SOURCE_COUNTS[0], _SOURCE_COUNTS[1] + 1))
    return PassiveField(
        source_count=source_count,
        min_distance_m=nearest_m,
        max_distance_m=farthest_m,
        azimuth_spread_degrees=spread_degrees,
        azimuth_degrees=azimuth_degrees % 360.0,
        min_frequency_hz=low_hz,
        max_frequency_hz=high_hz,
    )


def _estimated_time_s(file: LineFile) -> float:
    """About how many seconds `make_line(file)` takes, four lines at a time. Fitted before the core
    scanned every period, it now runs short: by 1.5 times on the median shot line and 1.2 on the
    median passive one, 77 % of the lines within a factor 2, by up to 2.1 times on the heaviest
    lines (it leaves out the FFTs of their long records, and the curves their traffic pushes out
    of the modes' cache), and by up to 9 times on lines whose ground is drawn again many times
    (thin layers with a fault or a channel).

    A passive line costs its sources at each receiver and frequency bin of its band. A shot line
    costs each shot's modes at each receiver and frequency of its padded record, and the curves
    of the grounds along it at those frequencies (every point of a varying line's lattice is
    another ground, an unchanged line has one), and either costs its vehicles."""
    receiver_count, duration_s = file.receivers.count, file.record.duration
    vehicle_window_s = min(duration_s, _VEHICLE_WINDOW_S)
    heard = file.noise.traffic_strength > 0
    if file.mode == "passive":
        field = file.field or PassiveField()
        low_hz, high_hz = field.min_frequency_hz, field.max_frequency_hz
        sources_s = (
            _FIELD_TIME_S * (high_hz - low_hz) * duration_s * field.source_count * receiver_count
        )
        return sources_s + (_VEHICLE_TIME_S * receiver_count * vehicle_window_s if heard else 0.0)
    shot_count = file.shot_count()
    vehicle_count = min(shot_count, _TRAFFIC_RECORDS) if heard else 0
    spacing_m = file.receivers.spacing
    span_m = line_span_m(file)
    path_step_m = lattice_step(spacing_m, file.shots.between)  # synthlines' lattice
    grounds = 1 if drawn(file).change is LateralChange.NONE else span_m / path_step_m + 3
    reach_m = span_m + 7 * spacing_m  # the end shots stand 1 to 10 spacings out: 7 for the farther
    frequency_count = _GRID_SPAN_HZ * (
        duration_s + reach_m / _PADDED_VELOCITY_M_PER_S + _TAIL_DURATION_S
    )
    mode_count = len({excited.mode for excited in file.source.content.mode_excitations})
    curves_s = _CURVE_TIME_S * grounds * mode_count * frequency_count
    shots_s = _HANKEL_TIME_S * shot_count * receiver_count * mode_count * frequency_count
    return shots_s + curves_s + _VEHICLE_TIME_S * vehicle_count * receiver_count * vehicle_window_s

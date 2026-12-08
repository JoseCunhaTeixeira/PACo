"""A window's dispersion image at given settings, made in memory from a line's records: the
phase shift (sigpipe.algorithms.dispersion.imaging.phase_shift) of each shot over the window's traces off
the source, the shots' images stacked as PAC stacks an active window's (linearly) or by their
square root (the yardstick's other stacking); a passive window's from its virtual shot, the
correlations of its receivers with its first, stacked over the record's segments as PAC stacks
correlations (phase-weighted) or linearly; a passive-active window's as PAC's processing makes it
(sigpipe's passive-active preset: ApodizeHanning, CorrelateActiveShot and a stack), each shot's
gather correlated with the receiver nearest its shot and the correlations stacked, phase-weighted
or linearly."""

import math
from collections.abc import Mapping
from typing import Literal

import numpy as np
from sigpipe.algorithms.dispersion.imaging.phase_shift import phase_shift
from sigpipe.algorithms.records.processing.stacking.phase_weighted import phase_weighted_stack
from sigpipe.objects.acquisition.window import Window
from sigpipe.objects.dispersion.dispersion import DispersionImage
from sigpipe.objects.model import Array, Float32Array, Model
from sigpipe.objects.records.stream import Stream
from sigpipe.pipelines.steps.records import (
    ApodizeHanning,
    CorrelateActiveShot,
    StackLinear,
    StackPhaseWeighted,
)

type Stacking = Literal["linear", "root", "phase_weighted"]
# The stackings each kind of window takes, PAC's first.
ACTIVE_STACKINGS: tuple[Stacking, ...] = ("linear", "root")
PASSIVE_STACKINGS: tuple[Stacking, ...] = ("phase_weighted", "linear")
# A passive record's segments, s, as the sheets cut them.
SEGMENT_S = 2.0


class WindowImage(Model):
    """A window's image: its `energies` by frequency (Hz, `frequencies`) and phase velocity
    (m/s, `velocities`), made of `trace_count` traces a shot (the fewest of its shots); the
    window's receiver spacing `spacing_m` and span `span_m` (m, its first receiver to its
    last), which bound the wavelengths it resolves (0: not known)."""

    frequencies: Array
    velocities: Array
    energies: Float32Array
    trace_count: int
    spacing_m: float = 0.0
    span_m: float = 0.0

    @property
    def noise_floor(self) -> float:
        """The level noise alone reaches in an image of `trace_count` traces: 2/√trace_count."""
        return 2.0 / math.sqrt(self.trace_count)


def from_dispersion_image(
    image: DispersionImage, trace_count: int, spacing_m: float = 0.0, span_m: float = 0.0
) -> WindowImage:
    """A window's image as PAC's pipeline saved it (`image`, its energies by frequency and
    velocity, the phase shift's scale: each shot's image over its traces, stacked as their mean),
    made of `trace_count` traces a shot, over receivers `spacing_m` apart spanning `span_m` (m)."""
    return WindowImage(
        frequencies=image.frequencies,
        velocities=image.velocities,
        energies=image.energies,
        trace_count=trace_count,
        spacing_m=spacing_m,
        span_m=span_m,
    )


def virtual_shot(
    xt: np.ndarray,
    sampling_hz: float,
    band: tuple[float, float],
    segment_s: float = SEGMENT_S,
    stacking: Stacking = "phase_weighted",
) -> np.ndarray:
    """The correlations of each receiver of `xt` (receivers, samples) with the first (receivers,
    lags), as a passive pipeline makes them: the record cut into segments of `segment_s`, each
    whitened inside `band` and correlated without wrapping, the segments stacked phase-weighted
    (PAC's) or linearly; their causal and acausal sides added, as noise from either direction has
    them."""
    n = round(segment_s * sampling_hz)
    segments = xt[:, : xt.shape[1] // n * n].reshape(xt.shape[0], -1, n)
    spectra = np.fft.rfft(segments, axis=2)
    f = np.fft.rfftfreq(n, 1 / sampling_hz)
    inside = (f >= band[0]) & (f <= band[1])
    whitened = np.fft.irfft(np.where(inside, spectra / (np.abs(spectra) + 1e-300), 0.0), n, axis=2)
    padded = np.fft.rfft(whitened, n=2 * n, axis=2)
    each = np.fft.irfft(padded * np.conj(padded[:1]), 2 * n, axis=2)  # receivers, segments, lags
    if stacking == "linear":
        full = each.sum(axis=1)
    elif stacking == "phase_weighted":
        full = np.stack(
            [phase_weighted_stack(each[r], coherence_power=2) for r in range(each.shape[0])]
        )
    else:
        raise ValueError(f"a virtual shot is stacked phase-weighted or linearly, not {stacking!r}")
    return full[:, :n] + np.concatenate((full[:, :1], full[:, :-n:-1]), axis=1)


def _correlated_image(
    records: Mapping[str, np.ndarray],
    x: np.ndarray,
    window: Window,
    sampling_hz: float,
    band: tuple[float, float],
    velocities: tuple[float, float, int],
    method: Stacking,
) -> WindowImage | None:
    """A passive-active window's image as PAC's pipeline makes it: its shots' gathers tapered,
    each correlated with the receiver nearest its shot (seen from the window's first receiver),
    the correlations stacked by `method` (phase-weighted as PAC's preset, coherence power 2, or
    linearly), then phase-shifted from the first receiver. None where no shot is off the window."""
    receivers = np.array(window.receiver_indices)
    first = records[window.records[0]]
    ts = np.arange(first.shape[1]) / sampling_hz
    streams = [
        Stream(
            amplitudes=records[name][receivers],
            times=ts,
            sampling_frequency=sampling_hz,
            acquisition=acq,
        )
        for name, acq in zip(window.records, window.acquisitions, strict=True)
    ]
    taper = ApodizeHanning(taper_fraction=0.1)
    correlated = CorrelateActiveShot().run([taper(stream) for stream in streams])
    if not correlated:
        return None
    stack = StackPhaseWeighted(coherence_power=2) if method == "phase_weighted" else StackLinear()
    stacked = stack(correlated)
    offsets = np.abs(x - x[0])
    keep = offsets > 0  # the virtual source's own trace holds no wave to shift
    low, high, count = velocities
    fs, vs, values = phase_shift(
        stacked.amplitudes[keep],
        sampling_hz,
        offsets[keep],
        min_frequency=band[0],
        max_frequency=band[1],
        min_velocity=low,
        max_velocity=high,
        velocity_count=count,
    )
    spacing = float(np.median(np.abs(np.diff(x)))) if x.size > 1 else 0.0
    return WindowImage(
        frequencies=np.asarray(fs),
        velocities=np.asarray(vs),
        energies=values,
        trace_count=int(keep.sum()),
        spacing_m=spacing,
        span_m=float(abs(x[-1] - x[0])),
    )


def window_image(
    records: Mapping[str, np.ndarray],
    receiver_x: np.ndarray,
    window: Window,
    sampling_hz: float,
    band: tuple[float, float],
    velocities: tuple[float, float, int],
    stacking: Stacking | None = None,
    *,
    passive: bool = False,
    passive_active: bool = False,
) -> WindowImage | None:
    """The image of `window` over `band` (Hz) and `velocities` (least, most m/s, and how many),
    from `records` (receivers, samples, by file name) at `receiver_x` (m): each shot's phase shift
    over the window's traces off its source, the images stacked by `stacking` (None: PAC's,
    linear; or root); a `passive` window's from each record's virtual shot (None: phase-weighted;
    or linear), the images of its records averaged; a `passive_active` window's from its shots'
    correlations, stacked (None: phase-weighted; or linear). None where the window keeps no
    shot."""
    if not window.records:
        return None
    receivers = np.array(window.receiver_indices)
    x = receiver_x[receivers]
    allowed = PASSIVE_STACKINGS if passive or passive_active else ACTIVE_STACKINGS
    method = stacking or allowed[0]
    if method not in allowed:
        kind = "passive" if passive or passive_active else "active"
        raise ValueError(f"an {kind} window is stacked by one of {allowed}, not {method!r}")
    if passive_active:
        return _correlated_image(records, x, window, sampling_hz, band, velocities, method)
    low, high, count = velocities
    images: list[np.ndarray] = []
    traces = receivers.size
    fs = vs = np.empty(0)
    for name, acquisition in zip(window.records, window.acquisitions, strict=True):
        xt = records[name][receivers]
        if passive:
            xt, offsets = virtual_shot(xt, sampling_hz, band, SEGMENT_S, method), x - x[0]
        else:
            offsets = np.abs(x - acquisition.source.x)
        keep = offsets > 0  # a trace at the source holds no wave to shift
        traces = min(traces, int(keep.sum()))
        fs, vs, image = phase_shift(
            xt[keep],
            sampling_hz,
            offsets[keep],
            min_frequency=band[0],
            max_frequency=band[1],
            min_velocity=low,
            max_velocity=high,
            velocity_count=count,
        )
        images.append(image)
    cube = np.stack(images)
    values = np.mean(np.sqrt(cube), axis=0) ** 2 if method == "root" else cube.mean(axis=0)
    spacing = float(np.median(np.abs(np.diff(x)))) if x.size > 1 else 0.0
    return WindowImage(
        frequencies=np.asarray(fs),
        velocities=np.asarray(vs),
        energies=values,
        trace_count=traces,
        spacing_m=spacing,
        span_m=float(abs(x[-1] - x[0])),
    )

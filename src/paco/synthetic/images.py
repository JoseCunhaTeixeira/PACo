"""A window's dispersion image at given settings, made in memory from a profile's records: the phase
shift (sigpipe.algorithms.dispersion.imaging.phase_shift) of each shot over the window's traces
off the source, the shots' images stacked as PAC stacks an active window's (linearly) or by their
square root (the yardstick's other stacking); a passive window's from its virtual shot, the
correlations of its receivers with its first, stacked over the record's segments as PAC stacks
correlations (phase-weighted) or linearly; a passive-active window's as PACo's passive-active
preset makes it (paco.presets: ApodizeHanning, CorrelateActiveShot and a stack), each shot's
gather correlated with the receiver nearest its shot and the correlations stacked, phase-weighted
or linearly."""

import math
from collections.abc import Mapping
from typing import Literal

import numpy as np
from sigpipe.algorithms.dispersion.imaging.phase_shift import phase_shift
from sigpipe.algorithms.records.processing.stacking.phase_weighted import phase_weighted_stack
from sigpipe.applications.profile.processing import ProcessingMode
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

from paco.presets import preset

type Stacking = Literal["linear", "root", "phase_weighted"]
# The stackings each kind of window takes, PAC's first.
ACTIVE_STACKINGS: tuple[Stacking, ...] = ("linear", "root")
PASSIVE_STACKINGS: tuple[Stacking, ...] = ("phase_weighted", "linear")
# A passive record's segments, s, as the sheets cut them.
SEGMENT_S = 2.0


class WindowImage(Model):
    """A window's image: its `energies` by frequency (`frequencies_hz`) and phase velocity
    (`velocities_m_per_s`), made of `trace_count` traces a shot (the fewest of its shots); the
    window's receiver spacing `spacing_m` and span `span_m` (its first receiver to its last),
    which bound the wavelengths it resolves (None: not known)."""

    frequencies_hz: Array
    velocities_m_per_s: Array
    energies: Float32Array
    trace_count: int
    spacing_m: float | None = None
    span_m: float | None = None

    @property
    def noise_floor(self) -> float:
        """The level noise alone reaches in an image of `trace_count` traces: 2/√trace_count."""
        return 2.0 / math.sqrt(self.trace_count)


def from_dispersion_image(
    image: DispersionImage,
    trace_count: int,
    spacing_m: float | None = None,
    span_m: float | None = None,
) -> WindowImage:
    """A window's image as PAC's pipeline saved it (`image`, its energies by frequency and
    velocity, the phase shift's scale: each shot's image over its traces, stacked as their mean),
    made of `trace_count` traces a shot, over receivers `spacing_m` apart spanning `span_m` (m)."""
    return WindowImage(
        frequencies_hz=image.frequencies_hz,
        velocities_m_per_s=image.velocities_m_per_s,
        energies=image.energies,
        trace_count=trace_count,
        spacing_m=spacing_m,
        span_m=span_m,
    )


def virtual_shot(
    xt: np.ndarray,
    sampling_frequency_hz: float,
    band_hz: tuple[float, float],
    segment_s: float = SEGMENT_S,
    stacking: Stacking = "phase_weighted",
) -> np.ndarray:
    """The correlations of each receiver of `xt` (receivers, samples) with the first (receivers,
    lags), as a passive pipeline makes them: the record cut into segments of `segment_s`, each
    whitened inside `band_hz` and correlated without wrapping, the segments stacked phase-weighted
    (PAC's) or linearly; their causal and acausal sides added, as noise from either direction has
    them."""
    n = round(segment_s * sampling_frequency_hz)
    segments = xt[:, : xt.shape[1] // n * n].reshape(xt.shape[0], -1, n)
    spectra = np.fft.rfft(segments, axis=2)
    frequencies_hz = np.fft.rfftfreq(n, 1 / sampling_frequency_hz)
    inside = (frequencies_hz >= band_hz[0]) & (frequencies_hz <= band_hz[1])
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
    x_m: np.ndarray,
    window: Window,
    sampling_frequency_hz: float,
    band_hz: tuple[float, float],
    velocity_grid: tuple[float, float, int],
    method: Stacking,
) -> WindowImage | None:
    """A passive-active window's image as PAC's pipeline makes it: its shots' gathers tapered as
    PACo's preset tapers them, each correlated with the receiver nearest its shot (seen from the
    window's first receiver), the correlations stacked by `method` (phase-weighted as PAC's
    preset, coherence power 2, or linearly), then phase-shifted from the first receiver. None
    where no shot is off the window."""
    receivers = np.array(window.receiver_indices)
    first = records[window.records[0]]
    times_s = np.arange(first.shape[1]) / sampling_frequency_hz
    streams = [
        Stream(
            amplitudes=records[name][receivers],
            times_s=times_s,
            sampling_frequency_hz=sampling_frequency_hz,
            acquisition=acq,
        )
        for name, acq in zip(window.records, window.acquisitions, strict=True)
    ]
    taper = preset(ProcessingMode.PASSIVE_ACTIVE).windows.first(ApodizeHanning)
    tapered = streams if taper is None else [taper(stream) for stream in streams]
    correlated = CorrelateActiveShot().run(tapered)
    if not correlated:
        return None
    stack = StackPhaseWeighted(coherence_power=2) if method == "phase_weighted" else StackLinear()
    stacked = stack(correlated)
    offsets_m = np.abs(x_m - x_m[0])
    keep = offsets_m > 0  # the virtual source's own trace holds no wave to shift
    min_velocity_m_per_s, max_velocity_m_per_s, velocity_count = velocity_grid
    frequencies_hz, velocities_m_per_s, values = phase_shift(
        stacked.amplitudes[keep],
        sampling_frequency_hz,
        offsets_m[keep],
        min_frequency_hz=band_hz[0],
        max_frequency_hz=band_hz[1],
        min_velocity_m_per_s=min_velocity_m_per_s,
        max_velocity_m_per_s=max_velocity_m_per_s,
        velocity_count=velocity_count,
    )
    spacing_m = float(np.median(np.abs(np.diff(x_m)))) if x_m.size > 1 else None
    return WindowImage(
        frequencies_hz=np.asarray(frequencies_hz),
        velocities_m_per_s=np.asarray(velocities_m_per_s),
        energies=values,
        trace_count=int(keep.sum()),
        spacing_m=spacing_m,
        span_m=float(abs(x_m[-1] - x_m[0])),
    )


def window_image(
    records: Mapping[str, np.ndarray],
    receiver_x_m: np.ndarray,
    window: Window,
    sampling_frequency_hz: float,
    band_hz: tuple[float, float],
    velocity_grid: tuple[float, float, int],
    stacking: Stacking | None = None,
    *,
    passive: bool = False,
    passive_active: bool = False,
) -> WindowImage | None:
    """The image of `window` over `band_hz` and `velocity_grid` (least, most m/s, and how many),
    from `records` (receivers, samples, by file name) at `receiver_x_m`: each shot's phase shift
    over the window's traces off its source, the images stacked by `stacking` (None: PAC's,
    linear; or root); a `passive` window's from each record's virtual shot (None: phase-weighted;
    or linear), the images of its records averaged; a `passive_active` window's from its shots'
    correlations, stacked (None: phase-weighted; or linear). None where the window keeps no
    shot."""
    if not window.records:
        return None
    receivers = np.array(window.receiver_indices)
    x_m = receiver_x_m[receivers]
    allowed = PASSIVE_STACKINGS if passive or passive_active else ACTIVE_STACKINGS
    method = stacking or allowed[0]
    if method not in allowed:
        kind = "passive" if passive or passive_active else "active"
        raise ValueError(f"an {kind} window is stacked by one of {allowed}, not {method!r}")
    if passive_active:
        return _correlated_image(
            records, x_m, window, sampling_frequency_hz, band_hz, velocity_grid, method
        )
    min_velocity_m_per_s, max_velocity_m_per_s, velocity_count = velocity_grid
    images: list[np.ndarray] = []
    traces = receivers.size
    frequencies_hz = velocities_m_per_s = np.empty(0)
    for name, acquisition in zip(window.records, window.acquisitions, strict=True):
        xt = records[name][receivers]
        if passive:
            xt = virtual_shot(xt, sampling_frequency_hz, band_hz, SEGMENT_S, method)
            offsets_m = x_m - x_m[0]
        else:
            offsets_m = np.abs(x_m - acquisition.source.x_m)
        keep = offsets_m > 0  # a trace at the source holds no wave to shift
        traces = min(traces, int(keep.sum()))
        frequencies_hz, velocities_m_per_s, image = phase_shift(
            xt[keep],
            sampling_frequency_hz,
            offsets_m[keep],
            min_frequency_hz=band_hz[0],
            max_frequency_hz=band_hz[1],
            min_velocity_m_per_s=min_velocity_m_per_s,
            max_velocity_m_per_s=max_velocity_m_per_s,
            velocity_count=velocity_count,
        )
        images.append(image)
    cube = np.stack(images)
    values = np.mean(np.sqrt(cube), axis=0) ** 2 if method == "root" else cube.mean(axis=0)
    spacing_m = float(np.median(np.abs(np.diff(x_m)))) if x_m.size > 1 else None
    return WindowImage(
        frequencies_hz=np.asarray(frequencies_hz),
        velocities_m_per_s=np.asarray(velocities_m_per_s),
        energies=values,
        trace_count=traces,
        spacing_m=spacing_m,
        span_m=float(abs(x_m[-1] - x_m[0])),
    )

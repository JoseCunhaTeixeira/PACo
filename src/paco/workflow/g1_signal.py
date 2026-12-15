"""G1, the signal check of a preprocessed record: its dead, clipped and NaN traces; its usable band,
and the SNR and the lateral coherence in it, from a surface-wave window against a noise window; its
trigger. On a passive record, only the checks that need no shot. The measures are sigpipe's (the
report each record's run saves, PAC's alike); G1 judges them. A trace off the decay with offset in
one record is reported, not left out: G1 over the line (judge_receivers) leaves out the receivers
off it in most of the records that reach them, a bad geophone.

A record under its limits is left out at once: its SNR and coherence are measured in its usable
band, which a filter cannot change (nor can a filter change the dispersion image: the phase shift
divides each trace's spectrum by its own amplitude), its noise before its muting, which a mute
cannot; a retry would measure them again. Its trigger alone is corrected: a muted record's, the
trigger being the muting's."""

import math
from collections.abc import Collection, Mapping, Sequence

import numpy as np
from pydantic import Field
from sigpipe.algorithms.measures.traces import dead_clipped_nan
from sigpipe.algorithms.records.cone import fast_fraction
from sigpipe.objects.acquisition.acquisition import known_acquisition
from sigpipe.objects.measures.limits import SignalLimits
from sigpipe.objects.measures.report import Measure, SignalReport
from sigpipe.objects.records.stream import Stream
from sigpipe.pipelines.steps.records import Mute

from paco.workflow.gates import (
    LINE,
    ExcludeRecord,
    ExcludeTraces,
    Flag,
    GateResult,
    Keep,
    Kept,
    Override,
    acting,
)

GATE = "G1"


class SignalThresholds(SignalLimits):
    """G1's limits: sigpipe's SignalLimits (how a signal is measured, the same for PAC), and G1's
    own over the line."""

    spectra_line_fraction: float = Field(
        default=0.5,
        gt=0,
        le=1,
        description="Fraction of the records reaching it in which a receiver is off its "
        "neighbours' spectra, for the line to flag it",
    )
    rms_outlier_fraction: float = Field(
        default=0.5,
        gt=0,
        le=1,
        description="A receiver off the decay in at least this fraction of the records that "
        "reach it is left out of every window: a bad geophone. Off in fewer, the records' own.",
    )
    rms_outlier_min_record_count: int = Field(
        default=3, ge=1, description="...over at least this many records."
    )
    max_fast_fraction: float = Field(
        default=0.15,
        gt=0,
        le=1,
        description="Fraction of a record's surface-wave energy that may arrive faster than the "
        "gathers' cone (the mute trial's): more, body waves or refractions the image would take "
        "for surface waves, and the record is muted around the cone",
    )
    mute_pulse_duration_s: float = Field(
        default=0.05,
        ge=0,
        description="s, kept after the slowest arrival by a mute when no record's pulse could "
        "be measured",
    )


def judge_signal(
    record: str,
    stream: Stream,
    report: SignalReport,
    thresholds: SignalThresholds,
    *,
    active: bool = True,
    excluded: Collection[int] = (),
    applied_shift_s: float | None = None,
    image_band_hz: tuple[float, float] | None = None,
) -> GateResult:
    """G1's verdict on one record, preprocessed (`stream`) and measured by sigpipe (`report`,
    the traces `excluded` already left out of it): its flags with their actions, and what it
    keeps. `applied_shift_s`: the shift its muting applied, None with no muting (the trigger is
    part of the muting, so a record not muted has no trigger to correct); `image_band_hz`: the
    band the dispersion images use, which its usable band must reach. Under its limits (no usable
    band there, its SNR or its coherence in it), the record is left out at once: nothing a retry
    could change would change them."""
    trace_count = stream.amplitudes.shape[0]
    left_out = np.zeros(trace_count, dtype=bool)
    left_out[[index for index in excluded if 0 <= index < trace_count]] = True
    flags: list[Flag] = []
    masks = dead_clipped_nan(stream.amplitudes, thresholds.dead_ratio, thresholds.clip_fraction)
    for name, mask, what in zip(
        ("dead_traces", "clipped_traces", "nan_traces"),
        (one & ~left_out for one in masks),
        ("dead", "clipped", "holding NaN samples"),
        strict=True,
    ):
        if mask.any():
            traces = tuple(int(index) for index in np.flatnonzero(mask))
            flags.append(
                Flag(
                    name=name,
                    message=f"{_traces_at(stream, traces)} {what}: no setting improves "
                    f"{'it' if len(traces) == 1 else 'them'}.",
                    stage="preprocessing",
                    action=ExcludeTraces(record=record, traces=traces),
                    fixable=False,
                )
            )
    bad = left_out | masks[0] | masks[1] | masks[2]
    kept = Kept(trace_count=int((~bad).sum()))
    if not active:
        return _result(record, report.measures, flags, kept)
    if report.noise_window is None:
        flags.append(
            Flag(
                name="record_too_short",
                message="The record is too short for a noise window after its surface waves: no "
                "SNR, no usable band.",
                stage="preprocessing",
                action=ExcludeRecord(record=record),
                fixable=False,
            )
        )
        return _result(record, report.measures, flags, kept)

    band, imaged = report.usable_band_hz, report.imaged_band_hz
    median_snr_db = report.median_snr_db
    noise = f"noise {report.noise_window}"
    if imaged is None:
        found = (
            f"its usable band, {band[0]:.1f} to {band[1]:.1f} Hz, misses the dispersion images' "
            "band"
            if band is not None and image_band_hz is not None
            else f"its surface waves stand {thresholds.band_db:g} dB over the {noise} across "
            f"less than {thresholds.min_bandwidth_hz:g} Hz"
        )
        flags.append(
            Flag(
                name="no_usable_band",
                message=f"No usable band: {found}, nothing to image. Left out: a filter or a "
                "mute would measure the same.",
                stage="preprocessing",
                action=ExcludeRecord(record=record),
                fixable=False,
            )
        )
    elif median_snr_db is None or median_snr_db < thresholds.min_snr_db:
        said = float("nan") if median_snr_db is None else median_snr_db
        flags.append(
            Flag(
                name="low_snr",
                message=f"Median SNR {said:.1f} dB, under {thresholds.min_snr_db:g} dB: in its "
                f"usable band, {imaged[0]:.1f} to {imaged[1]:.1f} Hz, the {noise}. Left out: a "
                "filter or a mute would measure the same.",
                stage="preprocessing",
                action=ExcludeRecord(record=record),
                fixable=False,
            )
        )
    coherence = report.median_coherence
    if coherence is None or coherence < thresholds.min_coherence:
        said = float("nan") if coherence is None else coherence
        flags.append(
            Flag(
                name="low_coherence",
                message=f"Neighbouring traces correlate at {said:.2f}, under "
                f"{thresholds.min_coherence:g}: noisy or scattered, where the surface waves arrive"
                + (" and in its usable band" if imaged is not None else "")
                + ". Left out: a filter or a mute would measure the same.",
                stage="preprocessing",
                action=ExcludeRecord(record=record),
                fixable=False,
            )
        )
    # Without enough first breaks, or on a noisy record whose breaks come late, the trigger is not
    # measured, not wrong: no fit then. Fitted on the breaks nearest the shot (the direct wave's),
    # on the record before its muting.
    error_s = None if report.direct_wave is None else report.direct_wave.trigger_error_s
    scatter_s = report.first_break_scatter_s
    if scatter_s is not None and scatter_s > thresholds.max_trigger_scatter_s:
        flags.append(
            Flag(
                name="inconsistent_trigger",
                message=f"The first breaks stray by {scatter_s * 1_000:.0f} ms from a straight "
                "line: the delay differs from trace to trace, which no correction fixes.",
                stage="preprocessing",
                action=ExcludeRecord(record=record),
                fixable=False,
            )
        )
    elif (
        error_s is not None
        and applied_shift_s is not None
        and abs(error_s) > thresholds.max_trigger_error_s
    ):
        # The trigger never below 0: a shot before the record's start, the recording started
        # late; the trigger at 0 and what is left said, or, at 0 already, said alone.
        trigger_s = round(applied_shift_s + error_s, 4)
        off = f"Trigger off by {error_s * 1_000:+.0f} ms"
        early = f"the shot came {-trigger_s * 1_000:.0f} ms before the record started"
        flags.append(
            Flag(
                name="shifted_trigger",
                message=f"{off}, the same on every trace: correct it by the first breaks nearest "
                "the shot."
                if trigger_s >= 0
                else f"{off}: {early}. Its trigger set to 0."
                if applied_shift_s > 0
                else f"{off}: {early}. No trigger corrects it.",
                stage="preprocessing",
                action=Override(
                    stage="preprocessing",
                    settings={"Shift.trigger_time_s": max(trigger_s, 0.0)},
                )
                if trigger_s >= 0 or applied_shift_s > 0
                else Keep(note="the shot before the record's start"),
            )
        )
    return _result(record, report.measures, flags, Kept(band_hz=band, trace_count=kept.trace_count))


def judge_spectra(
    off: Mapping[int, int],
    reached: Mapping[int, int],
    positions_m: Sequence[float],
    thresholds: SignalThresholds,
) -> tuple[Measure, Flag | None]:
    """G1 over the line: the receivers off their neighbours' spectra (`off`: in how many records)
    in at least `spectra_line_fraction` of the records judging them (`reached`). Flagged, kept:
    the workflow unchanged."""
    bad = [
        receiver
        for receiver, count in sorted(reached.items())
        if count and off.get(receiver, 0) >= math.ceil(thresholds.spectra_line_fraction * count)
    ]
    measure = Measure(
        name="spectral_receivers",
        kind="number",
        value=len(bad),
        threshold=0,
        bound="max",
        passed=not bad,
        unit="",
        of="line",
        over=f"the line's {len(reached)} receivers: off their neighbours' spectra in "
        f"{thresholds.spectra_line_fraction:.0%} of the records reaching them",
    )
    if not bad:
        return measure, None
    which, its = _receivers(bad, off, reached, positions_m)
    return measure, Flag(
        name="spectral_receivers",
        message=f"{which} a spectrum unlike {its} neighbours': a dead band, a gain or a "
        f"response of {its} own. Kept, to look at.",
        stage="preprocessing",
        action=Keep(note="a geophone of its own"),
        fixable=False,
    )


def judge_receivers(
    off: Mapping[int, int],
    reached: Mapping[int, int],
    positions_m: Sequence[float],
    thresholds: SignalThresholds,
) -> GateResult:
    """G1 over the line: the receivers off the decay with offset (`off`: in how many records) in
    at least `rms_outlier_fraction` of the records that reach them (`reached`), and in
    `rms_outlier_min_record_count` at least, left out of every window: a noisy or badly coupled
    geophone. `positions_m`: each receiver's x."""
    bad = [
        receiver
        for receiver, count in sorted(reached.items())
        if count >= thresholds.rms_outlier_min_record_count
        and off.get(receiver, 0) >= math.ceil(thresholds.rms_outlier_fraction * count)
    ]
    measure = Measure(
        name="off_decay_receivers",
        kind="number",
        value=len(bad),
        threshold=0,
        bound="max",
        passed=not bad,
        unit="",
        of="line",
        over=f"the line's {len(reached)} receivers: off the amplitude decay in "
        f"{thresholds.rms_outlier_fraction:.0%} of the records reaching them, "
        f"{thresholds.rms_outlier_min_record_count} at least",
    )
    flags: list[Flag] = []
    if bad:
        which, its = _receivers(bad, off, reached, positions_m, has=False)
        flags.append(
            Flag(
                name="off_decay_receivers",
                message=f"{which} too weak or too loud for {its} distance from the shot: "
                + (
                    "a noisy or badly coupled geophone"
                    if len(bad) == 1
                    else "noisy or badly coupled geophones"
                )
                + ", left out of every window.",
                stage="preprocessing",
                action=ExcludeTraces(record=LINE, traces=tuple(bad)),
                fixable=False,
            )
        )
    # The receivers left out, the line's records stand.
    return GateResult(gate=GATE, unit=LINE, verdict="pass", measures=(measure,), flags=tuple(flags))


def judge_fast_arrivals(
    result: GateResult,
    stream: Stream,
    shot_time_s: float,
    mute: Mute,
    thresholds: SignalThresholds,
    nearest_m: float,
) -> GateResult:
    """G1's check of the energy arriving faster than the surface waves' cone (sigpipe's
    fast_fraction, on the record before its muting): over `max_fast_fraction`, body waves or
    refractions the image would take for surface waves, and the record is muted around the cone
    (`mute`, the mute trial's cone). Traces nearer the shot than `nearest_m` left out, as the
    cone's are. `result`, G1's on the record, with the measure and the flag added."""
    fastest_m_per_s = mute.max_velocity_m_per_s
    if fastest_m_per_s is None:
        return result
    fraction = fast_fraction(
        stream,
        shot_time_s,
        max_velocity_m_per_s=fastest_m_per_s,
        slowest_velocity_m_per_s=thresholds.min_group_velocity_m_per_s,
        padding_s=thresholds.window_padding_s,
        min_offset_m=nearest_m,
    )
    if fraction is None:
        return result
    limit = thresholds.max_fast_fraction
    measure = Measure(
        name="fast_arrivals",
        kind="fraction",
        value=fraction,
        threshold=limit,
        bound="max",
        passed=fraction <= limit,
        unit="",
        of="signal",
        over=f"before {fastest_m_per_s:g} m/s, the gathers' cone",
    )
    flags, verdict = result.flags, result.verdict
    if not measure.passed:
        flags = (
            *flags,
            Flag(
                name="fast_arrivals",
                message=f"{100 * fraction:.0f} % of the record's surface-wave energy arrives "
                f"faster than {fastest_m_per_s:g} m/s: body waves or refractions. Muted around "
                f"the gathers' cone, {mute.min_velocity_m_per_s:g} to {fastest_m_per_s:g} m/s.",
                stage="preprocessing",
                action=Override(stage="preprocessing", settings=mute_settings(mute)),
            ),
        )
        verdict = "retry" if verdict == "pass" else verdict
    return result.replace(measures=(*result.measures, measure), flags=flags, verdict=verdict)


def mute_settings(mute: Mute) -> dict[str, float | None]:
    """A mute's velocities, pulse and taper as flat settings (Mute.<field>)."""
    return {
        f"Mute.{name}": getattr(mute, name)
        for name in (
            "min_velocity_m_per_s",
            "max_velocity_m_per_s",
            "pulse_duration_s",
            "taper_sample_count",
        )
    }


def _traces_at(stream: Stream, traces: Sequence[int]) -> str:
    """Traces by their receivers' positions: "The trace at 3 m is", "The traces at 3 and 4.5 m
    are"."""
    receivers = known_acquisition(stream.acquisition).receivers
    at = [f"{receivers[i].x_m:g}" if i < len(receivers) else f"#{i}" for i in traces]
    if len(at) == 1:
        return f"The trace at {at[0]} m is"
    return f"The traces at {', '.join(at[:-1])} and {at[-1]} m are"


def _receivers(
    bad: Sequence[int],
    off: Mapping[int, int],
    reached: Mapping[int, int],
    positions_m: Sequence[float],
    has: bool = True,
) -> tuple[str, str]:
    """The receivers a line check found, each in how many of the records reaching it: "The
    receiver at 12 m (in 3 of the 5 records reaching it) has"; and their pronoun. `has`: the
    sentence goes on with what they have, else with what they are."""
    each = [
        f"{positions_m[r]:g} m (in {off[r]} of the {reached[r]} records reaching it)" for r in bad
    ]
    if len(bad) == 1:
        return f"The receiver at {each[0]} {'has' if has else 'is'}", "its"
    listed = f"{', '.join(each[:-1])} and {each[-1]}"
    return f"The receivers at {listed} {'have' if has else 'are'}", "their"


def _result(
    record: str, measures: Sequence[Measure], flags: Sequence[Flag], kept: Kept
) -> GateResult:
    """G1's result: a reject when a flag leaves the record out, no change fixing it; a retry when
    another flag acts; else a pass (a kept flag is information)."""
    acted = acting(flags)
    if any(not flag.fixable and isinstance(flag.action, ExcludeRecord) for flag in acted):
        verdict = "reject"
    elif acted:
        verdict = "retry"
    else:
        verdict = "pass"
    return GateResult(
        gate=GATE,
        unit=record,
        verdict=verdict,
        measures=tuple(measures),
        flags=tuple(flags),
        kept=kept,
    )

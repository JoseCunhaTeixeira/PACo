"""The records' cleaning, before any image: G1's rule, the signal check of each preprocessed
record (its dead, clipped and NaN traces; its usable band, and the SNR and the lateral coherence
in it, from a surface-wave window against a noise window; its trigger), then over the profile (the
receivers off the amplitude decay in most records left out of every window, those off their
neighbours' spectra flagged). A record under its limits is left out, a trace with no signal too:
data cleaning, like the trigger, not a choice; on a passive record, only the checks that need no
shot. The measures are sigpipe's (the report each record's run saves, PAC's alike); G1 judges
them, in one language: a result per unit (a record, the profile), its measures, the flags raised and
what each asks (traces or a record left out, a setting changed, a note kept).

A record under its limits is left out at once: its SNR and coherence are measured in its usable
band, which a filter cannot change (nor can a filter change the dispersion image: the phase shift
divides each trace's spectrum by its own amplitude), its noise before its muting, which a mute
cannot. A trace off the decay with offset in one record is reported, not left out: G1 over the
profile (judge_receivers) leaves out the receivers off it in most of the records that reach them, a
bad geophone."""

import math
import shutil
import threading
from collections.abc import Collection, Mapping, Sequence
from pathlib import Path
from typing import Annotated, Literal

import numpy as np
from pydantic import Field
from sigpipe.algorithms.measures.signal import decay_outliers, measure_signal, spectral_outliers
from sigpipe.algorithms.measures.traces import dead_clipped_nan
from sigpipe.applications.profile.folder import RECORDS_FOLDER, STREAM_FILE
from sigpipe.applications.profile.manifest import RecordOutcome
from sigpipe.applications.profile.measuring import (
    image_band,
    measured_reach_m,
    record_before_muting,
    record_reports,
    shot_context,
)
from sigpipe.applications.profile.processing import ProfileProcessing
from sigpipe.applications.profile.runner import preprocess_records
from sigpipe.objects.acquisition.acquisition import known_acquisition
from sigpipe.objects.acquisition.profile import Profile, ProfileKind
from sigpipe.objects.acquisition.window import Exclusions
from sigpipe.objects.coordinate import POSITION_MARGIN_M
from sigpipe.objects.measures.limits import SignalLimits
from sigpipe.objects.measures.report import Measure, SignalReport
from sigpipe.objects.model import Model
from sigpipe.objects.records.stream import Stream

GATE = "G1"
# The unit of a result on the whole profile.
PROFILE = "profile"
type GateVerdict = Literal["pass", "retry", "reject"]


class Override(Model):
    """Change settings: `settings`, flat ("<holder>.<field>": value, paco.assistant.settings)."""

    kind: Literal["override"] = "override"
    settings: dict[str, float | None]


class ExcludeTraces(Model):
    """Leave traces out of the windows: a record's, or every record's (`record` PROFILE)."""

    kind: Literal["exclude_traces"] = "exclude_traces"
    record: str  # the record's file name
    traces: tuple[int, ...]  # receiver indices, from 0


class ExcludeRecord(Model):
    """Leave the record out of the windows that use it."""

    kind: Literal["exclude_record"] = "exclude_record"
    record: str


class Keep(Model):
    """Nothing to change: the flag is information."""

    kind: Literal["keep"] = "keep"
    note: str


# What G1 can advise.
type Action = Annotated[
    Override | ExcludeTraces | ExcludeRecord | Keep, Field(discriminator="kind")
]


class Flag(Model):
    """A problem G1 found, with what to do."""

    name: str  # low_snr
    message: str  # one sentence
    action: Action
    fixable: bool = True  # False: no setting improves it (a dead geophone, a stray trigger)


class Kept(Model):
    """What a result keeps of the data."""

    band_hz: tuple[float, float] | None = None
    trace_count: int | None = None


class GateResult(Model):
    """G1's verdict on one unit: a record, or the profile."""

    gate: str  # G1
    unit: str  # the record's file name, or PROFILE
    verdict: GateVerdict
    measures: tuple[Measure, ...] = ()
    flags: tuple[Flag, ...] = ()
    kept: Kept = Kept()


class SignalThresholds(SignalLimits):
    """G1's limits: sigpipe's SignalLimits (how a signal is measured, the same for PAC), and G1's
    own over the profile."""

    spectra_profile_fraction: float = Field(
        default=0.5,
        gt=0,
        le=1,
        description="Fraction of the records reaching it in which a receiver is off its "
        "neighbours' spectra, for the profile to flag it",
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
                action=Override(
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
    """G1 over the profile: the receivers off their neighbours' spectra (`off`: in how many records)
    in at least `spectra_profile_fraction` of the records judging them (`reached`). Flagged, kept:
    the profile's processing unchanged."""
    bad = [
        receiver
        for receiver, count in sorted(reached.items())
        if count and off.get(receiver, 0) >= math.ceil(thresholds.spectra_profile_fraction * count)
    ]
    measure = Measure(
        name="spectral_receivers",
        kind="number",
        value=len(bad),
        threshold=0,
        bound="max",
        passed=not bad,
        unit="",
        of="profile",
        over=f"the profile's {len(reached)} receivers: off their neighbours' spectra in "
        f"{thresholds.spectra_profile_fraction:.0%} of the records reaching them",
    )
    if not bad:
        return measure, None
    which, its = _receivers(bad, off, reached, positions_m)
    return measure, Flag(
        name="spectral_receivers",
        message=f"{which} a spectrum unlike {its} neighbours': a dead band, a gain or a "
        f"response of {its} own. Kept, to look at.",
        action=Keep(note="a geophone of its own"),
        fixable=False,
    )


def judge_receivers(
    off: Mapping[int, int],
    reached: Mapping[int, int],
    positions_m: Sequence[float],
    thresholds: SignalThresholds,
) -> GateResult:
    """G1 over the profile: the receivers off the decay with offset (`off`: in how many records) in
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
        of="profile",
        over=f"the profile's {len(reached)} receivers: off the amplitude decay in "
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
                action=ExcludeTraces(record=PROFILE, traces=tuple(bad)),
                fixable=False,
            )
        )
    # The receivers left out, the profile's records stand.
    return GateResult(
        gate=GATE, unit=PROFILE, verdict="pass", measures=(measure,), flags=tuple(flags)
    )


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
    """The receivers a profile check found, each in how many of the records reaching it: "The
    receiver at 12 m (in 3 of the 5 records reaching it) has"; and their pronoun. `has`: the
    sentence goes on with what they have, else with what they are."""
    each = [
        f"{positions_m[r]:g} m (in {off[r]} of the {reached[r]} records reaching it)" for r in bad
    ]
    if len(bad) == 1:
        return f"The receiver at {each[0]} {'has' if has else 'is'}", "its"
    listed = f"{', '.join(each[:-1])} and {each[-1]}"
    return f"The receivers at {listed} {'have' if has else 'are'}", "their"


def acting(flags: Sequence[Flag]) -> list[Flag]:
    """The flags that ask something: a kept flag is information, which never changes a verdict."""
    return [flag for flag in flags if not isinstance(flag.action, Keep)]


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


# G1's limits, the same for every profile.
SIGNAL = SignalThresholds()


class Settled(Model):
    """The profile's records once G1 settled them: what the windows leave out (`exclusions`), G1's
    latest result on each record it judged and on the profile (`results`: by file name, PROFILE's
    last), the traces its judgements of each record left out (`traces_by_flag`: by file name, by
    the flag that left them out, which a record judged again without them raises no more), and
    the usable band of each record it kept (`usable_bands_hz`, by file name: None where it has
    none)."""

    exclusions: Exclusions
    results: dict[str, GateResult]
    traces_by_flag: dict[str, dict[str, tuple[int, ...]]] = Field(default_factory=dict)
    usable_bands_hz: dict[str, tuple[float, float] | None]


def kept_results(settled: Settled) -> dict[str, GateResult]:
    """G1's latest result on each record it kept, by file name: the profile's own (PROFILE) and
    those of the records it left out not among them."""
    return {
        name: result
        for name, result in settled.results.items()
        if name != PROFILE and name not in settled.exclusions.records
    }


class Cleaned(Model):
    """A profile's records as preprocessed (`records`, their outcomes) and cleaned by G1
    (`settled`), measured within the profile's reach (`reach_m`: None where none was measured, a
    passive profile's)."""

    records: tuple[RecordOutcome, ...]
    settled: Settled
    reach_m: float | None


class LeftOut(Model):
    """What a profile's records' cleaning leaves out of its windows, by the name of the flag that
    left it out (why): records (`records`, by file name: why; those that failed to read not among
    them), traces (`traces`, by file name: how many, by why) and the receivers left out of every
    record (`receivers_m`, their positions along the profile, m)."""

    records: dict[str, str] = Field(default_factory=dict)
    traces: dict[str, dict[str, int]] = Field(default_factory=dict)
    receivers_m: tuple[float, ...] = ()


def left_out_of(cleaned: Cleaned, profile: Profile) -> LeftOut:
    """What `cleaned`'s cleaning of `profile`'s records leaves out of the windows."""
    failed = {record.name for record in cleaned.records if record.status == "failed"}
    left_out = cleaned.settled.exclusions.records
    results = cleaned.settled.results
    records = {
        name: next(
            flag.name for flag in results[name].flags if isinstance(flag.action, ExcludeRecord)
        )
        for name in left_out
        if name not in failed
    }
    traces = {
        name: {flag: len(left) for flag, left in by_flag.items()}
        for name, by_flag in cleaned.settled.traces_by_flag.items()
        if name not in left_out
    }
    receivers = sorted(
        {
            receiver
            for flag in results[PROFILE].flags
            if isinstance(flag.action, ExcludeTraces)
            for receiver in flag.action.traces
        }
    )
    positions_m = [receiver.x_m for receiver in profile.receivers]
    return LeftOut(
        records=records,
        traces=traces,
        receivers_m=tuple(positions_m[receiver] for receiver in receivers),
    )


def clean_records(
    processing: ProfileProcessing,
    profile: Profile,
    profile_folder: Path,
    folder: Path,
    workers: int,
    *,
    reach_m: float | None = None,
    stop: threading.Event | None = None,
) -> Cleaned:
    """`profile`'s records (their files in `profile_folder`) preprocessed with `processing` into
    `folder` (<folder>/records/, in place of any before) and cleaned by G1 (settle_records): the
    failed ones left out with what G1 leaves out. Measured within the profile's `reach_m`, as the
    records were first measured (None: as sigpipe measured them now, the profile's reach)."""
    shutil.rmtree(folder / RECORDS_FOLDER, ignore_errors=True)
    records = preprocess_records(processing, profile, profile_folder, folder, workers, stop=stop)
    failed = Exclusions(
        records=tuple(sorted(one.name for one in records if one.status == "failed"))
    )
    reach_m = reach_m if reach_m is not None else measured_reach_m(record_reports(folder, records))
    settled = settle_records(
        folder, processing, profile, records, reach_m=reach_m, exclusions=failed
    )
    return Cleaned(records=records, settled=settled, reach_m=reach_m)


def settle_records(
    run_folder: Path,
    processing: ProfileProcessing,
    profile: Profile,
    records: Sequence[RecordOutcome],
    *,
    reach_m: float | None,
    exclusions: Exclusions | None = None,
) -> Settled:
    """G1 on every record of `records` that run `run_folder` processed with `processing`, the
    traces and records it leaves out added to `exclusions` (those the run leaves out already: its
    failed records) until it leaves out nothing more, each record judged again without its traces
    left out (measured again so, within the profile's `reach_m`, as sigpipe measured it first). Then
    G1 over the profile on the records it kept: on an active profile, the receivers off the
    amplitude decay in most of them left out of every record, and on every profile, those off their
    neighbours' spectra flagged."""
    active = profile.kind == ProfileKind.ACTIVE
    by_name = {record.name: record for record in profile.records}
    reports = record_reports(run_folder, records)
    band_hz = image_band(processing.windows)
    measured = [one for one in records if one.status == "succeeded" and one.name in reports]
    streams = {one.name: Stream.load(run_folder / one.folder / STREAM_FILE) for one in measured}
    left_out = exclusions or Exclusions()
    # Each record's latest result: a record G1 left out keeps the one that left it out.
    results: dict[str, GateResult] = {}
    traces_by_flag: dict[str, dict[str, tuple[int, ...]]] = {}
    while True:
        judged: dict[str, GateResult] = {}
        for outcome in measured:
            name = outcome.name
            if name in left_out.records:
                continue
            record, stream = by_name[name], streams[name]
            shot_s, applied_shift_s = shot_context(processing, record)
            unmuted = record_before_muting(processing, record, run_folder / outcome.folder)
            excluded = left_out.traces.get(name, ())
            report = (
                measure_signal(
                    stream,
                    SIGNAL,
                    source="shot" if active else "none",
                    shot_time_s=shot_s,
                    applied_shift_s=applied_shift_s,
                    excluded=excluded,
                    reach_m=reach_m,
                    before_muting=unmuted,
                    spectra=True,
                    image_band_hz=band_hz,
                )
                if excluded or not _within(reports[name].reach_m, reach_m)
                else reports[name]
            )
            result = judge_signal(
                name,
                stream,
                report,
                SIGNAL,
                active=active,
                excluded=excluded,
                applied_shift_s=applied_shift_s,
                image_band_hz=band_hz,
            )
            judged[name] = result
        results |= judged
        before = left_out
        for name, result in judged.items():
            for flag in result.flags:
                if isinstance(flag.action, ExcludeTraces):
                    left_out = left_out.with_traces(name, flag.action.traces)
                    by_flag = traces_by_flag.setdefault(name, {})
                    by_flag[flag.name] = (*by_flag.get(flag.name, ()), *flag.action.traces)
                elif isinstance(flag.action, ExcludeRecord):
                    left_out = left_out.with_record(name)
        if left_out == before:
            break
    kept = {name: streams[name] for name in results if name not in left_out.records}
    over_profile = _over_profile(kept, left_out, profile, reach_m, active)
    for flag in over_profile.flags if active else ():
        if isinstance(flag.action, ExcludeTraces):
            for name in kept:
                left_out = left_out.with_traces(name, flag.action.traces)
    return Settled(
        exclusions=left_out,
        results={**results, PROFILE: over_profile},
        traces_by_flag=traces_by_flag,
        usable_bands_hz={name: results[name].kept.band_hz for name in kept},
    )


def _within(measured_m: float | None, reach_m: float | None) -> bool:
    """Whether a record's report was measured within the profile's `reach_m`: a record processed
    again with a mute was measured within the reach of those processed with it."""
    if measured_m is None or reach_m is None:
        return measured_m is reach_m
    return abs(measured_m - reach_m) <= POSITION_MARGIN_M


def _over_profile(
    streams: Mapping[str, Stream],
    exclusions: Exclusions,
    profile: Profile,
    reach_m: float | None,
    active: bool,
) -> GateResult:
    """G1 over the profile, on the records it kept (`streams`, by file name): on an active profile,
    the receivers off the amplitude decay in most of them (judge_receivers); on every profile, those
    off their neighbours' spectra (judge_spectra), flagged."""
    positions_m = [receiver.x_m for receiver in profile.receivers]
    decay_off: dict[int, int] = {}
    decay_reached: dict[int, int] = {}
    spectra_off: dict[int, int] = {}
    spectra_reached: dict[int, int] = {}
    for name, stream in streams.items():
        excluded = exclusions.traces.get(name, ())
        found = [spectral_outliers(stream, SIGNAL, excluded, shots=active)]
        counts = [(spectra_off, spectra_reached)]
        if active:
            found.append(decay_outliers(stream, SIGNAL, excluded, reach_m))
            counts.append((decay_off, decay_reached))
        for (off, judged), (off_counts, reached_counts) in zip(found, counts, strict=True):
            for receiver in np.flatnonzero(judged):
                reached_counts[int(receiver)] = reached_counts.get(int(receiver), 0) + 1
            for receiver in np.flatnonzero(off):
                off_counts[int(receiver)] = off_counts.get(int(receiver), 0) + 1
    measure, flag = judge_spectra(spectra_off, spectra_reached, positions_m, SIGNAL)
    spectra = () if flag is None else (flag,)
    if not active:
        return GateResult(
            gate=GATE, unit=PROFILE, verdict="pass", measures=(measure,), flags=spectra
        )
    result = judge_receivers(decay_off, decay_reached, positions_m, SIGNAL)
    return result.replace(measures=(*result.measures, measure), flags=(*result.flags, *spectra))

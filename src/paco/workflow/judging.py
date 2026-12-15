"""G1 on the line's records and G2 on its images, as the original workflow judges them, the line's
settings the same for every record and window. G1 on every record, the traces and records it
leaves out recorded until it leaves out nothing more (each record judged again without them);
then over the line: the receivers off the amplitude decay in most records left out of every
window (an active line's), those off their neighbours' spectra flagged. G2 on every window's
image. A change of the records or the images a gate asks is the line's to make (the line loop),
never one record's or one window's."""

from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
from sigpipe.algorithms.measures.signal import decay_outliers, measure_signal, spectral_outliers
from sigpipe.applications.line.folder import (
    IMAGE_FILE,
    STREAM_FILE,
    WINDOW_FILE,
    load_image,
    window_stacks,
)
from sigpipe.applications.line.manifest import RecordOutcome, WindowOutcome
from sigpipe.applications.line.measuring import (
    image_band,
    record_before_muting,
    record_reports,
    shot_context,
    window_muted,
)
from sigpipe.applications.line.processing import LineProcessing, muted
from sigpipe.objects.acquisition.profile import Profile, ProfileKind
from sigpipe.objects.acquisition.window import Exclusions, Window
from sigpipe.objects.coordinate import POSITION_MARGIN_M
from sigpipe.objects.measures.report import ImageReport, SignalReport, report_path
from sigpipe.objects.model import Model
from sigpipe.objects.records.stream import Stream
from sigpipe.pipelines.steps.records import Mute

from paco.workflow.g1_signal import (
    GATE,
    SignalThresholds,
    judge_fast_arrivals,
    judge_receivers,
    judge_signal,
    judge_spectra,
)
from paco.workflow.g2_image import judge_image, more_data
from paco.workflow.gates import LINE, ExcludeRecord, ExcludeTraces, GateResult
from paco.workflow.muting import CONE_MIN_OFFSET_SPACINGS
from paco.workflow.trials import IMAGE

# G1's limits, the same for every line.
SIGNAL = SignalThresholds()


class Settled(Model):
    """The line's records once G1 settled them: what the windows leave out (`exclusions`), G1's
    latest result on each record it judged and on the line (`results`: by file name, LINE's
    last), and the usable band of each record it kept (`usable_bands_hz`, by file name: None where
    it has none)."""

    exclusions: Exclusions
    results: dict[str, GateResult]
    usable_bands_hz: dict[str, tuple[float, float] | None]


def kept_results(settled: Settled) -> dict[str, GateResult]:
    """G1's latest result on each record it kept, by file name: the line's own (LINE) and those
    of the records it left out not among them."""
    return {
        name: result
        for name, result in settled.results.items()
        if name != LINE and name not in settled.exclusions.records
    }


def settle_records(
    run_folder: Path,
    processing: LineProcessing,
    profile: Profile,
    records: Sequence[RecordOutcome],
    *,
    reach_m: float | None,
    cone: Mute | None = None,
    exclusions: Exclusions | None = None,
) -> Settled:
    """G1 on every record of `records` that run `run_folder` processed with `processing`, the
    traces and records it leaves out added to `exclusions` (those the run leaves out already: its
    failed records) until it leaves out nothing more, each record judged again without its traces
    left out (measured again so, within the line's `reach_m`, as sigpipe measured it first); a
    record not muted, with the gathers' `cone` (the mute trial's), checked for arrivals faster
    than it. Then G1 over the line on the records it kept: on an active line, the receivers off
    the amplitude decay in most of them left out of every record, and on every line, those off
    their neighbours' spectra flagged."""
    active = profile.kind == ProfileKind.ACTIVE
    by_name = {record.name: record for record in profile.records}
    reports = record_reports(run_folder, records)
    band_hz = image_band(processing.windows)
    nearest_m = CONE_MIN_OFFSET_SPACINGS * profile.receiver_spacing_m
    measured = [one for one in records if one.status == "succeeded" and one.name in reports]
    streams = {one.name: Stream.load(run_folder / one.folder / STREAM_FILE) for one in measured}
    left_out = exclusions or Exclusions()
    # Each record's latest result: a record G1 left out keeps the one that left it out.
    results: dict[str, GateResult] = {}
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
            if cone is not None and not muted(processing.steps_of(name)):
                gather, shot = unmuted or (stream, shot_s)
                result = judge_fast_arrivals(result, gather, shot, cone, SIGNAL, nearest_m)
            judged[name] = result
        results |= judged
        before = left_out
        for name, result in judged.items():
            for flag in result.flags:
                if isinstance(flag.action, ExcludeTraces):
                    left_out = left_out.with_traces(name, flag.action.traces)
                elif isinstance(flag.action, ExcludeRecord):
                    left_out = left_out.with_record(name)
        if left_out == before:
            break
    kept = {name: streams[name] for name in results if name not in left_out.records}
    line = _line(kept, left_out, profile, reach_m, active)
    for flag in line.flags if active else ():
        if isinstance(flag.action, ExcludeTraces):
            for name in kept:
                left_out = left_out.with_traces(name, flag.action.traces)
    return Settled(
        exclusions=left_out,
        results={**results, LINE: line},
        usable_bands_hz={name: results[name].kept.band_hz for name in kept},
    )


def _within(measured_m: float | None, reach_m: float | None) -> bool:
    """Whether a record's report was measured within the line's `reach_m`: a record processed as
    a part of the line (a trial's, the line loop's) was measured within the reach of those
    processed with it."""
    if measured_m is None or reach_m is None:
        return measured_m is reach_m
    return abs(measured_m - reach_m) <= POSITION_MARGIN_M


def _line(
    streams: Mapping[str, Stream],
    exclusions: Exclusions,
    profile: Profile,
    reach_m: float | None,
    active: bool,
) -> GateResult:
    """G1 over the line, on the records it kept (`streams`, by file name): on an active line, the
    receivers off the amplitude decay in most of them (judge_receivers); on every line, those off
    their neighbours' spectra (judge_spectra), flagged."""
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
        return GateResult(gate=GATE, unit=LINE, verdict="pass", measures=(measure,), flags=spectra)
    result = judge_receivers(decay_off, decay_reached, positions_m, SIGNAL)
    return result.replace(measures=(*result.measures, measure), flags=(*result.flags, *spectra))


def judge_images(
    run_folder: Path, processing: LineProcessing, outcomes: Sequence[WindowOutcome]
) -> dict[str, GateResult]:
    """G2 on the image of every window of `outcomes` that run `run_folder` made with `processing`,
    by folder: from its report (sigpipe's), with a passive or passive-active window's stacked
    correlations, whether its records are muted, and the more of the data its phase shift could
    take (more_data)."""
    results: dict[str, GateResult] = {}
    for outcome in outcomes:
        if outcome.status != "succeeded":
            continue
        folder = run_folder / outcome.folder
        window = Window.load(folder / WINDOW_FILE)
        results[outcome.folder] = judge_image(
            outcome.folder,
            load_image(folder),
            ImageReport.load(report_path(folder / IMAGE_FILE)),
            IMAGE,
            mode=processing.mode,
            muted=window_muted(processing, window),
            correlations=tuple(
                SignalReport.load(report_path(path)) for path in window_stacks(folder)
            ),
            more=more_data(processing.mode, processing.steps_of_window(outcome.folder)),
        )
    return results

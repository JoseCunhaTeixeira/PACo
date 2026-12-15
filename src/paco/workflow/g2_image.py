"""G2, the check of a dispersion image before picking: coherent energy against the noise floor, the
energy's maximum on the grid's edges, competing ridges (a higher mode), and a coherent band much
narrower than the records' usable band. A passive or passive-active window's stacked
correlations, the signal its image is made of, measured as a record is (from the virtual source),
and a passive window's f-k segment selection: judged too, more of the data asked when they fall
short, then rejected. The changes G2 asks of the records or the images are the line's to make, for
every window alike (the line loop). The measures are sigpipe's, saved beside each image and stack
as its run measured them; G2 judges them."""

from collections.abc import Sequence

import numpy as np
from pydantic import Field
from sigpipe.applications.line.processing import ProcessingMode
from sigpipe.objects.acquisition.acquisition import known_acquisition
from sigpipe.objects.dispersion.dispersion import DispersionImage
from sigpipe.objects.measures.limits import ImageLimits
from sigpipe.objects.measures.report import ImageReport, Measure, SignalReport
from sigpipe.pipelines.pipeline import Pipeline
from sigpipe.pipelines.steps.records import SelectionFK

from paco.workflow.gates import Flag, GateResult, Keep, Kept, Override, Reject, verdict_of

GATE = "G2"
# The fewest of a passive window's segments an f-k selection keeps: a threshold at this, all.
MIN_SELECTION_THRESHOLD = 0.01


class ImageThresholds(ImageLimits):
    """G2's limits: sigpipe's ImageLimits (how an image is measured, PAC's alike), and the mute its
    retries ask."""

    mute_min_velocity_m_per_s: float = Field(
        default=80.0, gt=0, description="m/s, the slowest wave the mute a retry asks keeps"
    )
    mute_max_velocity_m_per_s: float = Field(
        default=1_500.0, gt=0, description="m/s, the fastest wave the mute a retry asks keeps"
    )


def judge_image(
    unit: str,
    image: DispersionImage,
    report: ImageReport,
    thresholds: ImageThresholds,
    *,
    mode: ProcessingMode = ProcessingMode.ACTIVE,
    muted: bool = False,
    correlations: Sequence[SignalReport] = (),
    more: Override | None = None,
) -> GateResult:
    """G2's verdict on one window's `image`, from its `report` (sigpipe's, with the band every
    record of the window keeps usable). A passive-active image (`mode`) peaking at the grid's top
    velocity, its records not `muted`, tries the surface-wave mute before a wider grid:
    correlated whole, a record's noise common to every trace peaks there. A passive or
    passive-active window's stacked `correlations` (a report per stack, its f-k selection's
    measures with it): falling short, more of the data asked (`more`: more_data), else rejected.
    An image mostly noise asks the surface-wave mute when its records are not muted yet; else (a
    passive line has no muting) it is flagged and kept, the later gates judging its pick. An alias
    is no fault of the image: the window's picking stops below it."""
    frequencies_hz = image.frequencies_hz
    velocities_m_per_s = image.velocities_m_per_s
    measures = list(report.measures)
    coherent = report.coherent_columns
    coherent_count = int(coherent.sum())
    fraction = coherent_count / max(coherent.size, 1)
    trace_count = len(known_acquisition(image.acquisition).receivers)
    flags: list[Flag] = []
    for index, stack in enumerate(correlations):
        # The window's selection measures go with every stack's: counted once.
        measures += [one for one in stack.measures if index == 0 or one.name not in _SELECTION]
        short = [one for one in stack.measures if one.name in _JUDGED and not one.passed]
        if short:
            flags.append(
                _short("noisy_correlations", "Its stacked correlations fall short", short, more)
            )
        bad = [one for one in stack.measures if one.name in _TRACES and not one.passed]
        if bad:
            flags.append(
                Flag(
                    name="bad_correlations",
                    message="Its stacked correlations hold "
                    + ", ".join(f"{one.value:g} {_WORDS[one.name]}" for one in bad)
                    + ": a receiver dead or clipped in its records, the line's to leave out.",
                    stage="phase_shift",
                    action=Keep(note="a receiver the records' checks leave to the line"),
                    fixable=False,
                )
            )
    if correlations:
        kept = [one for one in correlations[0].measures if one.name == "fk_kept" and not one.passed]
        if kept:
            flags.append(_short("few_segments_kept", "Its f-k selection falls short", kept, more))
    mute = Override(
        stage="preprocessing",
        settings={
            "Mute.min_velocity_m_per_s": thresholds.mute_min_velocity_m_per_s,
            "Mute.max_velocity_m_per_s": thresholds.mute_max_velocity_m_per_s,
        },
    )
    # A passive line has no muting, and muted records have theirs: an image mostly noise is
    # flagged and kept there, the later gates judging its pick.
    mutable = mode != ProcessingMode.PASSIVE and not muted
    if coherent_count == 0:
        said = "No frequency of the image has a coherent peak: nothing to pick."
        flags.append(
            Flag(
                name="no_coherent_energy",
                message=f"{said} Try a surface-wave mute." if mutable else said,
                stage="preprocessing",
                action=mute
                if mutable
                else Keep(note="no coherent energy, its records muted or no muting to try"),
                fixable=mutable,
            )
        )
        return _result(unit, measures, flags, Kept(trace_count=trace_count))

    band = report.coherent_band_hz
    assert band is not None  # coherent columns found
    if fraction < thresholds.min_coherent_column_fraction:
        said = (
            f"Only {100 * fraction:.0f} % of the image's frequencies are coherent, {band[0]:.1f} "
            f"to {band[1]:.1f} Hz: the image is mostly noise."
        )
        flags.append(
            Flag(
                name="weak_coherence",
                message=f"{said} Try a surface-wave mute." if mutable else said,
                stage="preprocessing",
                action=mute
                if mutable
                else Keep(note="mostly noise, its records muted or no muting to try"),
                fixable=mutable,
            )
        )

    # A peak at a lowest velocity under the floor is an artifact (a correlation's zero lag, a
    # mute's edge): start the range at the floor; at a real one, lower it, never under the floor
    # (where the artifacts are, and where it would be raised again). At the floor already, nothing
    # lower is left to try, and the flag is kept.
    floor_m_per_s = thresholds.min_velocity_floor_m_per_s
    lowest_m_per_s, highest_m_per_s = (
        float(velocities_m_per_s.min()),
        float(velocities_m_per_s.max()),
    )
    artifact = lowest_m_per_s < floor_m_per_s
    lower_m_per_s = (
        floor_m_per_s if artifact else max(floor_m_per_s, round(lowest_m_per_s / 1.5, 1))
    )
    at_floor = not artifact and lower_m_per_s >= round(lowest_m_per_s, 1)
    for name, count, edge_m_per_s, setting, value, side in (
        (
            "ridge_at_vmin",
            report.low_edge_column_count or 0,
            lowest_m_per_s,
            "DispersionPhaseShift.min_velocity_m_per_s",
            lower_m_per_s,
            "lowest",
        ),
        (
            "ridge_at_vmax",
            report.high_edge_column_count or 0,
            highest_m_per_s,
            "DispersionPhaseShift.max_velocity_m_per_s",
            round(highest_m_per_s * 1.5, 1),
            "highest",
        ),
    ):
        edge_fraction = count / coherent_count
        if edge_fraction <= thresholds.max_edge_column_fraction:
            continue
        common_noise = (
            name == "ridge_at_vmax" and mode == ProcessingMode.PASSIVE_ACTIVE and not muted
        )
        floor = name == "ridge_at_vmin" and at_floor
        flags.append(
            Flag(
                name=name,
                message=f"{100 * edge_fraction:.0f} % of the coherent frequencies peak at "
                f"{edge_m_per_s:g} m/s, the image's {side} velocity: "
                + (
                    "an artifact below any surface wave; start the range above it."
                    if name == "ridge_at_vmin" and artifact
                    else "correlated whole, a record's noise common to every trace peaks "
                    "there: try a surface-wave mute first."
                    if common_noise
                    else f"the range starts at {floor_m_per_s:g} m/s already, under which the "
                    "peaks are artifacts. Kept, to look at."
                    if floor
                    else "the velocity range is too narrow."
                ),
                stage="preprocessing" if common_noise else "phase_shift",
                action=mute
                if common_noise
                else Keep(note="the range at its floor")
                if floor
                else Override(stage="phase_shift", settings={setting: value}),
            )
        )

    rows = np.flatnonzero(coherent)
    # A band reaching the grid's top frequency is kept, not widened: a wider band lets a second
    # ridge compete, and fewer curves pass G3. The line caps the band at the records' usable band.
    for name, touches, action in (
        # Kept too: the picker stops where its ridge breaks or the window resolves no velocity.
        (
            "band_at_fmin",
            rows[0] == 0,
            Keep(note="the lowest frequency stays: the picker stops where the ridge breaks"),
        ),
        (
            "band_at_fmax",
            rows[-1] == frequencies_hz.size - 1,
            Keep(note="the highest frequency stays: a wider band let other ridges compete"),
        ),
    ):
        if touches:
            where = "lowest" if name == "band_at_fmin" else "highest"
            flags.append(
                Flag(
                    name=name,
                    message=f"The coherent band reaches the image's {where} frequency: the band "
                    "may go on beyond it.",
                    stage="phase_shift",
                    action=action,
                )
            )

    competing = report.competing_columns
    competing_fraction = (int(competing.sum()) if competing is not None else 0) / coherent_count
    # On a grid too narrow, a truncated ridge makes second ridges of its own: the velocity range
    # first. The ridges' aliases compete with nothing: the picker never searches there.
    grid_first = any(flag.name in ("ridge_at_vmin", "ridge_at_vmax") for flag in flags)
    if competing_fraction > thresholds.max_competing_column_fraction and not grid_first:
        # Kept: mode 0 is picked as the slowest ridge whatever the modes picked, and only it is
        # judged; picking two changes neither.
        flags.append(
            Flag(
                name="competing_ridges",
                message=f"A second ridge of similar strength at {100 * competing_fraction:.0f} % "
                "of the coherent frequencies: a higher mode may dominate. Kept, the pick's "
                "checks judging it.",
                stage="picking",
                action=Keep(note="mode 0 picked as the slowest ridge"),
            )
        )

    usable = report.usable_band_hz
    band_fraction = report.coherent_band_fraction
    if (
        band_fraction is not None
        and usable is not None
        and band_fraction < thresholds.min_band_fraction
    ):
        flags.append(
            Flag(
                name="narrower_than_usable",
                message=f"The coherent band, {band[0]:.1f} to {band[1]:.1f} Hz, covers "
                f"{100 * band_fraction:.0f} % of the records' usable band, {usable[0]:.1f} to "
                f"{usable[1]:.1f} Hz: the image does not use all the data offers.",
                stage="phase_shift",
                action=Keep(note="the band is capped, never widened: see band_at_fmax"),
            )
        )
    return _result(unit, measures, flags, Kept(band_hz=band, trace_count=trace_count))


def more_data(mode: ProcessingMode, windows: Pipeline) -> Override | None:
    """The phase shift of a passive window again with more of the data (`windows`: its steps as
    it last ran): its f-k selection keeping more segments (its threshold halved). None when it
    keeps them all already (no selection, or a threshold at MIN_SELECTION_THRESHOLD), and for a
    passive-active window, which stacks every shot within reach: nothing more to stack. Longer
    segments are no more data: the same record cut in fewer pieces."""
    if mode != ProcessingMode.PASSIVE:
        return None
    selection = windows.first(SelectionFK)
    if selection is None or selection.threshold <= MIN_SELECTION_THRESHOLD:
        return None
    return Override(
        stage="phase_shift", settings={"SelectionFK.threshold": round(selection.threshold / 2, 3)}
    )


# The correlations' measures judged, those of their traces (the records' checks' to fix), and the
# window's selection's (with every stack's).
_JUDGED = ("snr_db", "usable_band_hz", "lateral_coherence")
_TRACES = ("dead_traces", "clipped_traces", "nan_traces")
_SELECTION = ("fk_segments", "fk_kept", "fk_flipped", "stack_count")
_WORDS = {
    "dead_traces": "dead traces",
    "clipped_traces": "clipped traces",
    "nan_traces": "traces holding NaN samples",
    "snr_db": "median SNR",
    "usable_band_hz": "usable band",
    "lateral_coherence": "coherence",
    "fk_kept": "fraction of segments kept",
}


def _amount(measure: Measure, value: float | None) -> str:
    """A measure's value or limit as a flag says it: a fraction in percent, else with its unit."""
    if value is None:
        return "none"
    if measure.name == "fk_kept":
        return f"{value * 100:.2g} %"
    return f"{value:g}" + (f" {measure.unit}" if measure.unit else "")


def _short(name: str, said: str, short: Sequence[Measure], more: Override | None) -> Flag:
    """A flag of `short` measures (of the correlations, or the selection), `said` what falls short:
    the phase shift again with more of the data (`more`), else rejected."""
    found = ", ".join(
        f"{_WORDS[one.name]} {_amount(one, one.value)}"
        + ("" if one.threshold is None else f" (at least {_amount(one, one.threshold)})")
        for one in short
    )
    if more is not None:
        return Flag(
            name=name,
            message=f"{said}, {found}: the phase shift again with more of the data.",
            stage="phase_shift",
            action=more,
        )
    return Flag(
        name=name,
        message=f"{said}, {found}: all of its data is stacked already.",
        stage="phase_shift",
        action=Reject(reason="the window's correlations fall short, with all its data"),
        fixable=False,
    )


def _result(
    unit: str, measures: Sequence[Measure], flags: Sequence[Flag], kept: Kept
) -> GateResult:
    return GateResult(
        gate=GATE,
        unit=unit,
        verdict=verdict_of(flags),
        measures=tuple(measures),
        flags=tuple(flags),
        kept=kept,
    )

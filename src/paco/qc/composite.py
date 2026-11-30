"""A line processed with no window length given: one composite image at every receiver
(sigpipe.masw.composite), each frequency imaged by the windows that resolve its wavelength, up to
the longest the ground under them keeps consistent. Nothing is tried to choose a length: the
records judged by G1 as on any line, then muted to the surface waves' cone where the gathers show
one, a passive line's segments as long as each window asks, the band capped by the records, the
composite, G2 on every image. What run_processing runs; the curves are pick's (the line's modes)."""

from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from sigpipe.masw.composite import Composed, compose_line, ladder
from sigpipe.masw.presets import ActivePreset, PassivePreset, apply_overrides, resolve_preset
from sigpipe.masw.profiles import Profile
from sigpipe.masw.quality.cone import Cone
from sigpipe.masw.runs import RecordOutcome
from sigpipe.masw.runs.processing import RECORDS_FOLDER, ProgressCallback, write_manifest
from sigpipe.masw.windows import Exclusions

from paco import stopping
from paco.qc.coherence import cap_band, receiver_spacing
from paco.qc.config import QCConfig
from paco.qc.line import (
    first_g1,
    judge_images,
    keep_line_asks,
    line_settings,
    reprocess_records,
    settle_records,
)
from paco.qc.log import COMPOSITE_MUTE, append_attempt
from paco.qc.loops import deep_merge
from paco.qc.models import Attempt
from paco.qc.muting import line_trigger, mute_candidates
from paco.qc.report import QCReport, build_report, write_report
from paco.qc.segments import sized_slicing
from paco.qc.shots import file_triggers
from paco.runs import PACKAGES
from paco.settings import Settings

type Preset = ActivePreset | PassivePreset
type Bands = dict[str, tuple[float, float] | None]


def compose_run(
    run_id: str,
    run_folder: Path,
    overrides: Mapping[str, object] | None,
    settings: Settings,
    config: QCConfig,
    on_progress: ProgressCallback | None,
    loaded: Profile,
    preset: Preset,
    records: tuple[RecordOutcome, ...],
    exclusions: Exclusions,
    usable: Bands,
    kept: list[tuple[float, float] | None],
    reach: float | None,
    cone: Cone | None,
    started_at: datetime,
    far: dict[str, Any],
    far_notes: tuple[str, ...],
) -> QCReport:
    """process_line's work once its records are judged, with no window length given: the line's
    settings in the order of PAC's page (the shots up to the reach, the mute, a passive line's
    segments, the band), then the composite and G2, the line's notes saying why each is so."""
    given = overrides or {}
    changes: dict[str, Any] = dict(far)
    preset = resolve_preset(apply_overrides(preset, far), loaded)
    mute_notes: tuple[str, ...] = ()
    if cone is not None:
        trigger, trigger_notes = (
            line_trigger(
                first_g1(run_folder, records, exclusions),
                file_triggers(loaded),
                config.signal.max_trigger_error_s,
            )
            if "trigger" not in given
            else ({}, ())
        )
        muting = mute_candidates(cone, config.mute, loaded)["cone"]
        assert muting is not None  # the cone's candidate is a mute
        change = deep_merge(trigger, {"muting": muting})
        changes = deep_merge(changes, change)
        preset = resolve_preset(apply_overrides(preset, change), loaded)
        records = reprocess_records(
            run_folder,
            loaded,
            preset,
            records,
            exclusions,
            settings.workers,
            COMPOSITE_MUTE,
            change,
        )
        records, exclusions, usable = settle_records(
            run_folder, loaded, preset, records, config, reach
        )
        mute_notes = (
            *trigger_notes,
            f"muting mute {muting['vmin']:g} to {muting['vmax']:g} m/s: the surface waves' cone "
            f"the gathers show ({cone.vmin:g} to {cone.vmax:g} m/s), widened "
            f"{config.mute.widening:g} times each way: the surface waves kept, the faster arrivals "
            "and the slower noise left out",
        )
    rungs = ladder(len(loaded.receivers), config.composite.max_share)
    rung_presets: dict[int, Preset] | None = None
    segment_notes: tuple[str, ...] = ()
    if str(preset.mode) == "passive" and "slicing" not in given:
        rung_presets = {
            n: resolve_preset(
                apply_overrides(
                    preset,
                    deep_merge(
                        {"masw": {"length": n, "step": 1}},
                        sized_slicing(n, loaded, config.segments, config.signal.vg_min),
                    ),
                ),
                loaded,
            )
            for n in rungs
        }
        segment_notes = (
            "slicing segment_duration: as long as each window asks, "
            f"{config.segments.segment_crossings:g} crossings of it by the slowest wave "
            f"({config.signal.vg_min:g} m/s)",
        )
    dispersion = given.get("dispersion")
    band, band_notes = cap_band(
        preset, kept, loaded.nyquist_hz, dispersion if isinstance(dispersion, Mapping) else None
    )
    if band:
        changes = deep_merge(changes, band)
        preset = resolve_preset(apply_overrides(preset, band), loaded)
        if rung_presets is not None:
            rung_presets = {
                n: resolve_preset(apply_overrides(one, band), loaded)
                for n, one in rung_presets.items()
            }
    imaged_at = datetime.now(UTC)
    step = preset.masw.step  # the user's, else every receiver a position
    composed = compose_line(
        loaded,
        preset,
        run_folder / RECORDS_FOLDER,
        run_folder,
        config.composite,
        rung_presets=rung_presets,
        exclusions=exclusions,
        step=step,
        workers=settings.workers,
        on_progress=on_progress,
        stop=stopping.current(),
    )
    # The manifest says the longest window used, and on a passive line its segments.
    longest = max(composed.line.tops.values())
    changes = deep_merge(changes, {"masw": {"length": longest, "step": step}})
    if rung_presets is not None and longest in rung_presets:
        preset = rung_presets[longest]
    preset = resolve_preset(
        apply_overrides(preset, {"masw": {"length": longest, "step": step}}), loaded
    )
    manifest = write_manifest(
        run_id,
        run_folder,
        loaded,
        preset,
        started_at,
        records,
        composed.outcomes,
        exclusions,
        packages=PACKAGES,
    )
    for outcome in composed.outcomes:
        append_attempt(
            run_folder,
            Attempt(
                unit=outcome.folder,
                stage="phase_shift",
                attempt=1,
                parameters={},
                triggered_by="initial",
                started_at=imaged_at,
                finished_at=manifest.finished_at,
                status=outcome.status,
                error=outcome.error,
            ),
        )
    notes = (
        *far_notes,
        composite_note(composed, receiver_spacing(loaded), config, step),
        *mute_notes,
        *segment_notes,
        *band_notes,
    )
    line_settings(run_folder, changes, notes, started_at)
    judge_images(run_folder, manifest, config, settings, usable)
    keep_line_asks(run_folder)
    report = build_report(run_id, run_folder, config.budgets, len(manifest.windows))
    write_report(report, run_folder)
    return report


def composite_note(composed: Composed, spacing: float, config: QCConfig, step: int = 1) -> str:
    """The line's note on its windows, as processing_used reads a length's: their lengths and
    how each position takes them."""
    rungs = list(composed.line.ladder)
    every = "every receiver a position" if step == 1 else f"a position every {step} receivers"
    tops = list(composed.line.tops.values())
    counted = ", ".join(
        f"{n} receivers ({(n - 1) * spacing:g} m) at {tops.count(n)} positions"
        for n in sorted(set(tops), reverse=True)
    )
    named = (
        ", ".join(str(n) for n in rungs[:-1]) + (" and " if len(rungs) > 1 else "") + str(rungs[-1])
    )
    return (
        f"masw length {rungs[0]} to {max(tops)}: each position imaged with windows of {named} "
        f"receivers centred on it, {every}; each frequency takes the windows "
        f"about {config.composite.beta:g} wavelengths long at the line's "
        f"{composed.line.v_ref:g} m/s (a window resolves velocity to about one wavelength over "
        "its length), up to the longest whose two halves show the same image (a longer one would "
        f"average a ground that changes along it): {counted}"
    )

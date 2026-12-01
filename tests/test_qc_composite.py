"""A line processed with no window length given: one composite image at every receiver
(sigpipe.masw.composite), its windows' lengths matched to each wavelength, nothing tried to
choose one length."""

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml
from obspy import Stream as ObspyStream
from obspy import Trace, UTCDateTime
from openai.types.chat import ChatCompletionFunctionToolParam, ChatCompletionMessageParam
from sigpipe.base import Coordinate, LinearAcquisition
from sigpipe.base.dispersion_curve import DispersionCurve, DispersionCurvesImage, Mode
from sigpipe.dataio.dispersion.saving import save_dispersion_curves
from sigpipe.masw.composite import COMPOSITE_FILE
from sigpipe.masw.picks import load_curves, save_curves
from sigpipe.masw.pipelines.common import stage_kwargs
from sigpipe.masw.runs import load_image, load_manifest, window_folders
from sigpipe.masw.runs.origin import curve_origin, mark_auto, mark_edited

from paco.llm.protocol import Filled, Reply
from paco.qc import curves as curves_module
from paco.qc.coherence import COHERENCE_FILE
from paco.qc.config import QCConfig, read_qc_config, snapshot_qc_config
from paco.qc.curves import Reviewer, pick_line
from paco.qc.line import process_line
from paco.qc.log import read_attempts
from paco.qc.origin import window_work
from paco.qc.used import processing_used
from paco.settings import Settings

SAMPLING = 1000.0
RECEIVERS = 40
SOURCES = {"1.mseed": -3.0, "2.mseed": 42.0}
M0 = Mode("M", 0)


def _write_line(root: Path, name: str) -> None:
    """A line of RECEIVERS receivers 1 m apart, a shot off each end: a wavelet moving out at
    200 m/s, its peak 1 decaying as 1/sqrt(offset), over weak noise; 1 s after a 0.1 s lead."""
    rng = np.random.default_rng(3)
    folder = root / name
    folder.mkdir(parents=True)
    ts = np.arange(int(1.1 * SAMPLING)) / SAMPLING - 0.1
    xs = np.arange(RECEIVERS, dtype=float)
    for file, source in SOURCES.items():
        xt = rng.standard_normal((RECEIVERS, ts.size)) * 0.005
        for i, x in enumerate(xs):
            tau = ts - abs(x - source) / 200.0
            pulse = np.where(tau >= 0, tau * np.exp(-60 * tau) * np.cos(2 * np.pi * 30 * tau), 0.0)
            xt[i] += pulse / (np.exp(-1) / 60) / np.sqrt(abs(x - source))
        traces = [
            Trace(
                data=row.astype(np.float32),
                header={
                    "sampling_rate": SAMPLING,
                    "starttime": UTCDateTime(0),
                    "station": f"R{k}",
                },
            )
            for k, row in enumerate(xt)
        ]
        ObspyStream(traces).write(str(folder / file), format="MSEED")
    (folder / "receiver_positions.yaml").write_text(
        yaml.safe_dump([{"x": float(x), "z": 0.0} for x in xs]), encoding="utf-8"
    )
    (folder / "source_positions.yaml").write_text(
        yaml.safe_dump({file: {"x": x, "z": 0.0} for file, x in SOURCES.items()}),
        encoding="utf-8",
    )


@pytest.fixture
def line_settings(tmp_path: Path) -> Settings:
    _write_line(tmp_path / "input", "line")
    return Settings(input_dir=tmp_path / "input", output_dir=tmp_path / "output", workers=1)


def _line_notes(run_folder: Path) -> tuple[str, ...]:
    attempts = [
        a for a in read_attempts(run_folder) if a.unit == "line" and a.stage == "phase_shift"
    ]
    return attempts[-1].notes


def test_a_line_with_no_length_given_is_composed_at_every_receiver(
    line_settings: Settings,
) -> None:
    report = process_line("line", None, line_settings, QCConfig())
    run_folder = line_settings.output_dir / "line" / report.run_id
    manifest = load_manifest(report.run_id, line_settings)

    assert (run_folder / COMPOSITE_FILE).exists()
    assert not (run_folder / COHERENCE_FILE).exists()  # no ladder of trials
    assert [window.xmid for window in manifest.windows] == [float(x) for x in range(2, 38)]
    assert all(window.status == "succeeded" for window in manifest.windows)
    composite = json.loads((run_folder / COMPOSITE_FILE).read_text())
    assert manifest.preset.masw.length == max(composite["tops"].values())
    notes = _line_notes(run_folder)
    windows = next(note for note in notes if note.startswith("masw length"))
    assert "5, 9 and 17 receivers" in windows
    # The parameters used say the windows' range, not the longest alone.
    used = next(one for one in processing_used(manifest, None, notes) if one.startswith("MASW"))
    top = manifest.preset.masw.length
    assert used.startswith(f"MASW windows of 5 to {top} receivers (4 to {top - 1:g} m), 36 windows")
    # Every window's image judged by G2.
    judged = {
        a.unit for a in read_attempts(run_folder) if a.stage == "phase_shift" and "G2" in a.results
    }
    assert judged == {window.folder for window in manifest.windows}


def test_a_step_given_alone_keeps_every_step_th_position(line_settings: Settings) -> None:
    report = process_line("line", {"masw": {"step": 8}}, line_settings, QCConfig())
    manifest = load_manifest(report.run_id, line_settings)

    assert [window.xmid for window in manifest.windows] == [2.0, 10.0, 18.0, 26.0, 34.0]
    assert manifest.preset.masw.step == 8


@pytest.mark.slow
def test_a_passive_active_line_keeps_one_window_length(line_settings: Settings) -> None:
    report = process_line(
        "line", {"mode": "passive-active", "masw": {"step": 8}}, line_settings, QCConfig()
    )
    run_folder = line_settings.output_dir / "line" / report.run_id

    # No composite: the halves of a short window of correlations are too noisy for its test.
    assert not (run_folder / COMPOSITE_FILE).exists()
    assert (run_folder / COHERENCE_FILE).exists()


def test_a_given_length_keeps_one_window_length_for_the_line(line_settings: Settings) -> None:
    report = process_line("line", {"masw": {"length": 9}}, line_settings, QCConfig())
    run_folder = line_settings.output_dir / "line" / report.run_id

    assert not (run_folder / COMPOSITE_FILE).exists()
    assert load_manifest(report.run_id, line_settings).preset.masw.length == 9


def test_the_composite_mutes_the_records_to_the_cone_the_gathers_show(
    line_settings: Settings,
) -> None:
    report = process_line("line", None, line_settings, QCConfig())
    run_folder = line_settings.output_dir / "line" / report.run_id

    muting = stage_kwargs(load_manifest(report.run_id, line_settings).preset, "muting")
    assert muting["method"] == "mute"
    note = next(note for note in _line_notes(run_folder) if note.startswith("muting "))
    assert "cone" in note


@pytest.fixture
def composed(line_settings: Settings) -> str:
    return process_line("line", None, line_settings, QCConfig()).run_id


def _m0(folder: Path) -> tuple[np.ndarray, np.ndarray] | None:
    curves = load_curves(folder)
    curve = next((one for one in curves or () if one.mode == M0), None)
    return (np.asarray(curve.fs), np.asarray(curve.vs)) if curve is not None else None


def test_the_lines_modes_are_picked_together_in_every_window(
    composed: str, line_settings: Settings
) -> None:
    report = pick_line(composed, line_settings)
    run_folder = line_settings.output_dir / "line" / composed

    assert set(report.counts) >= {"G3", "G4"}
    for folder in (run_folder / name for name in window_folders(run_folder)):
        found = _m0(folder)
        assert found is not None, folder.name
        fs, vs = found
        middle = (fs >= 20) & (fs <= 60)
        # Within a few percent: a 16 m window resolves 20 Hz (10 m) to about 0.6 of its velocity.
        assert np.allclose(vs[middle], 200.0, rtol=0.06)
        assert curve_origin(folder, M0, None) == "auto"
    picks = [
        a
        for a in read_attempts(run_folder)
        if a.stage == "picking" and a.unit != "line"  # the line's is G4's
    ]
    assert picks and all(one.how == "modes" and "G3" in one.results for one in picks)


def test_an_older_runs_pick_follows_the_current_rules(
    composed: str, line_settings: Settings
) -> None:
    # A run processed under older rules (picks down to one spacing, none past three window
    # lengths): picked again, labelled with the current ones, its record updated, as PAC's
    # Auto-pick labels.
    run_folder = line_settings.output_dir / "line" / composed
    older = QCConfig().model_copy(
        update={
            "modes": QCConfig().modes.model_copy(update={"min_spacings": 1.0, "max_lengths": 3.0})
        }
    )
    snapshot_qc_config(older, run_folder)

    pick_line(composed, line_settings)

    assert read_qc_config(run_folder).modes == QCConfig().modes


def test_a_curve_picked_by_hand_stays_as_it_is(composed: str, line_settings: Settings) -> None:
    run_folder = line_settings.output_dir / "line" / composed
    pick_line(composed, line_settings)
    folder = run_folder / "xmid_20.00"
    image = load_image(folder)
    fs = np.arange(25.0, 45.0, 1.0)
    hand = DispersionCurve(
        fs=fs, vs=np.full(fs.size, 205.0), mode=M0, acquisition=image.acquisition
    )
    save_curves(folder, image, DispersionCurvesImage(dispersion_curves=(hand,)))
    mark_edited(folder, M0)

    pick_line(composed, line_settings)

    kept = _m0(folder)
    assert kept is not None and np.allclose(kept[0], fs) and np.allclose(kept[1], 205.0)


def test_a_band_typed_bounds_every_automatic_curve(composed: str, line_settings: Settings) -> None:
    pick_line(composed, line_settings, changes={"fmin": 20.0, "fmax": 50.0})
    run_folder = line_settings.output_dir / "line" / composed
    for folder in (run_folder / name for name in window_folders(run_folder)):
        found = _m0(folder)
        assert found is not None
        assert found[0].min() >= 20.0 and found[0].max() <= 50.0


def test_a_higher_mode_picked_automatically_is_no_persons_work(tmp_path: Path) -> None:
    window = tmp_path / "xmid_5.00"
    window.mkdir()
    image_like = DispersionCurve(fs=np.array([10.0, 20.0]), vs=np.array([300.0, 250.0]), mode=M0,
                                 acquisition=_acquisition())  # fmt: skip
    m1 = DispersionCurve(fs=np.array([20.0, 30.0]), vs=np.array([450.0, 400.0]),
                         mode=Mode("M", 1), acquisition=_acquisition())  # fmt: skip
    save_dispersion_curves(
        DispersionCurvesImage(dispersion_curves=(image_like, m1)),
        path=window / "DispersionCurves_0000.csv",
    )
    mark_auto(window, (M0, Mode("M", 1)))

    assert window_work(tmp_path, "xmid_5.00", []).by_hand == ()
    mark_edited(window, Mode("M", 1))
    assert window_work(tmp_path, "xmid_5.00", []).by_hand == ("M1",)


def _acquisition() -> LinearAcquisition:
    return LinearAcquisition(
        source=Coordinate(0.0, 0.0, 0.0),
        receivers=tuple(Coordinate(float(k), 0.0, 0.0) for k in range(5)),
    )


class _Reviewing:
    """A model that reviews every window alike: each piece kept, M0 from `low` Hz."""

    def __init__(self, low: float) -> None:
        self.calls = 0
        self.low = low

    async def __call__(
        self,
        messages: list[ChatCompletionMessageParam],
        tools: list[ChatCompletionFunctionToolParam],
    ) -> Reply:
        raise NotImplementedError

    async def fill(
        self, messages: list[ChatCompletionMessageParam], schema: dict[str, Any]
    ) -> Filled:
        del messages, schema
        self.calls += 1
        form = {
            "why": "M0 is the slowest ridge, as on its neighbours.",
            "pieces": [{"piece": 1, "verdict": "keep", "why": "the ridge"}],
            "m0_from_hz": self.low,
            "lassos": [],
        }
        return Filled(content=json.dumps(form), prompt_tokens=1000, completion_tokens=100)


def _not_improved(*args: object) -> list[object]:
    del args
    return []


def test_a_review_checks_every_pick_and_is_taken_again(
    composed: str, line_settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = _Reviewing(low=30.0)

    def reviewer(manifest: object) -> Reviewer:
        del manifest
        return Reviewer("a line", lambda: model, "fake")

    monkeypatch.setattr(curves_module, "_reviewer", reviewer)
    monkeypatch.setattr(curves_module, "_bounded", lambda: True)  # the autonomous mode
    # The review alone: the bounded agent after it is tested on its own (test_qc_bounded).
    monkeypatch.setattr(curves_module, "improve_line", _not_improved)
    monkeypatch.setattr(curves_module, "_chooser", _not_improved)
    reviewing = line_settings
    run_folder = line_settings.output_dir / "line" / composed

    pick_line(composed, reviewing)

    windows = window_folders(run_folder)
    assert model.calls == len(windows)  # every pick checked
    found = _m0(run_folder / windows[0])
    assert found is not None and float(found[0].min()) >= 30.0  # M0 from the review's low end
    picks = [a for a in read_attempts(run_folder) if a.stage == "picking" and a.unit != "line"]
    assert all(one.inputs["review"]["m0_from_hz"] == 30.0 for one in picks)
    # Picked again, the same pieces: the reviews kept in the run, the model not asked again.
    pick_line(composed, reviewing)
    assert model.calls == len(windows)


def test_a_review_that_makes_a_pick_worse_is_set_aside(
    composed: str, line_settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A review cutting M0 past the image's top: no M0 left, which G3 rejects.
    model = _Reviewing(low=1000.0)

    def reviewer(manifest: object) -> Reviewer:
        del manifest
        return Reviewer("a line", lambda: model, "fake")

    monkeypatch.setattr(curves_module, "_reviewer", reviewer)
    monkeypatch.setattr(curves_module, "_bounded", lambda: True)
    monkeypatch.setattr(curves_module, "improve_line", _not_improved)
    monkeypatch.setattr(curves_module, "_chooser", _not_improved)
    run_folder = line_settings.output_dir / "line" / composed

    pick_line(composed, line_settings)

    # Every window keeps its own pick, the review said set aside: nothing made worse.
    windows = window_folders(run_folder)
    assert all(_m0(run_folder / unit) is not None for unit in windows)
    picks = [a for a in read_attempts(run_folder) if a.stage == "picking" and a.unit != "line"]
    latest = {one.unit: one for one in picks}
    assert all("set_aside" in one.inputs["review"] for one in latest.values())
    assert all(one.results["G3"].verdict != "reject" for one in latest.values())

"""A short synthetic line processed and picked: its windows (a step or a length given), its
records muted to the cone its gathers show, its modes picked together in every window, the curves
a person picked kept, a band typed bounding the automatic curves, and the picks reviewed."""

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml
from obspy import Stream as ObspyStream
from obspy import Trace, UTCDateTime
from openai.types.chat import ChatCompletionFunctionToolParam, ChatCompletionMessageParam
from sigpipe.algorithms.presets import stage_kwargs
from sigpipe.base import Coordinate, LinearAcquisition
from sigpipe.base.dispersion_curve import DispersionCurve, DispersionCurvesImage, Mode
from sigpipe.dataio.dispersion.picks import load_curves, save_curves
from sigpipe.dataio.dispersion.saving import save_dispersion_curves
from sigpipe.dataio.run import load_image, load_manifest, window_folders
from sigpipe.dataio.run.origin import curve_origin, mark_auto, mark_edited

from paco.llm.protocol import Filled, Reply
from paco.qc import curves as curves_module
from paco.qc.coherence import COHERENCE_FILE
from paco.qc.config import QCConfig, read_qc_config, snapshot_qc_config
from paco.qc.curves import Reviewer, pick_line
from paco.qc.line import process_line
from paco.qc.log import read_attempts
from paco.qc.origin import window_work
from paco.settings import Settings

SAMPLING = 1_000.0
RECEIVERS = 40
SOURCES = {"1.mseed": -3.0, "2.mseed": 42.0}
M0 = Mode(wave="M", number=0)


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


def test_a_step_given_alone_keeps_every_step_th_position(line_settings: Settings) -> None:
    report = process_line("line", {"masw": {"step": 8}}, line_settings, QCConfig())
    manifest = load_manifest(report.run_id, line_settings)

    # Every 8th receiver along the line (1 m apart), at the length the line keeps.
    length = manifest.preset.masw.length
    assert [window.xmid for window in manifest.windows] == [
        (length - 1) / 2 + 8 * k for k in range((RECEIVERS - length) // 8 + 1)
    ]
    assert manifest.preset.masw.step == 8


@pytest.mark.slow
def test_a_passive_active_line_keeps_one_window_length(line_settings: Settings) -> None:
    report = process_line(
        "line", {"mode": "passive-active", "masw": {"step": 8}}, line_settings, QCConfig()
    )
    run_folder = line_settings.output_dir / "line" / report.run_id

    assert (run_folder / COHERENCE_FILE).exists()


def test_a_given_length_keeps_one_window_length_for_the_line(line_settings: Settings) -> None:
    report = process_line("line", {"masw": {"length": 9}}, line_settings, QCConfig())
    assert load_manifest(report.run_id, line_settings).preset.masw.length == 9


def test_the_records_are_muted_to_the_cone_the_gathers_show(
    line_settings: Settings,
) -> None:
    report = process_line("line", None, line_settings, QCConfig())
    run_folder = line_settings.output_dir / "line" / report.run_id

    muting = stage_kwargs(load_manifest(report.run_id, line_settings).preset, "muting")
    assert muting["method"] == "mute"
    note = next(note for note in _line_notes(run_folder) if note.startswith("muting "))
    assert "cone" in note


@pytest.fixture
def processed(line_settings: Settings) -> str:
    # The line's M0 does not rise (one velocity at every frequency): no length reads clean on it,
    # so the picking is tested at a length given.
    return process_line("line", {"masw": {"length": 25}}, line_settings, QCConfig()).run_id


def _m0(folder: Path) -> tuple[np.ndarray, np.ndarray] | None:
    curves = load_curves(folder)
    curve = next((one for one in curves or () if one.mode == M0), None)
    return (np.asarray(curve.fs), np.asarray(curve.vs)) if curve is not None else None


def test_the_lines_modes_are_picked_together_in_every_window(
    processed: str, line_settings: Settings
) -> None:
    report = pick_line(processed, line_settings)
    run_folder = line_settings.output_dir / "line" / processed

    assert set(report.counts) >= {"G3", "G4"}
    # Each window's M0 picked automatically. (Its accuracy on this line, whose M0 does not rise,
    # depends on the mute that shapes its images: step 2's, scored on the synthetic library.)
    for folder in (run_folder / name for name in window_folders(run_folder)):
        assert _m0(folder) is not None, folder.name
        assert curve_origin(folder, M0, None) == "auto"
    picks = [
        a
        for a in read_attempts(run_folder)
        if a.stage == "picking" and a.unit != "line"  # the line's is G4's
    ]
    assert picks and all(one.how == "modes" and "G3" in one.results for one in picks)


def test_an_older_runs_pick_follows_the_current_rules(
    processed: str, line_settings: Settings
) -> None:
    # A run processed under older rules (picks down to one spacing, none past three window
    # lengths): picked again, labelled with the current ones, its record updated, as PAC's
    # Auto-pick labels.
    run_folder = line_settings.output_dir / "line" / processed
    older = QCConfig().model_copy(
        update={
            "modes": QCConfig().modes.model_copy(update={"min_spacings": 1.0, "max_lengths": 3.0})
        }
    )
    snapshot_qc_config(older, run_folder)

    pick_line(processed, line_settings)

    assert read_qc_config(run_folder).modes == QCConfig().modes


def test_a_curve_picked_by_hand_stays_as_it_is(processed: str, line_settings: Settings) -> None:
    run_folder = line_settings.output_dir / "line" / processed
    pick_line(processed, line_settings)
    folder = run_folder / "xmid_20.00"
    image = load_image(folder)
    fs = np.arange(25.0, 45.0, 1.0)
    hand = DispersionCurve(
        fs=fs, vs=np.full(fs.size, 205.0), mode=M0, acquisition=image.acquisition
    )
    save_curves(folder, image, DispersionCurvesImage(dispersion_curves=(hand,)))
    mark_edited(folder, M0)

    pick_line(processed, line_settings)

    kept = _m0(folder)
    assert kept is not None and np.allclose(kept[0], fs) and np.allclose(kept[1], 205.0)


def test_a_band_typed_bounds_every_automatic_curve(processed: str, line_settings: Settings) -> None:
    pick_line(processed, line_settings, changes={"fmin": 20.0, "fmax": 50.0})
    run_folder = line_settings.output_dir / "line" / processed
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
                         mode=Mode(wave="M", number=1), acquisition=_acquisition())  # fmt: skip
    save_dispersion_curves(
        DispersionCurvesImage(dispersion_curves=(image_like, m1)),
        path=window / "DispersionCurves_0000.csv",
    )
    mark_auto(window, (M0, Mode(wave="M", number=1)))

    assert window_work(tmp_path, "xmid_5.00", []).by_hand == ()
    mark_edited(window, Mode(wave="M", number=1))
    assert window_work(tmp_path, "xmid_5.00", []).by_hand == ("M1",)


def _acquisition() -> LinearAcquisition:
    return LinearAcquisition(
        source=Coordinate(x=0.0, y=0.0, z=0.0),
        receivers=tuple(Coordinate(x=float(k), y=0.0, z=0.0) for k in range(5)),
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
        return Filled(content=json.dumps(form), prompt_tokens=1_000, completion_tokens=100)


def _not_improved(*args: object) -> list[object]:
    del args
    return []


def test_a_review_checks_every_pick_and_is_taken_again(
    processed: str, line_settings: Settings, monkeypatch: pytest.MonkeyPatch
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
    run_folder = line_settings.output_dir / "line" / processed

    pick_line(processed, reviewing)

    windows = window_folders(run_folder)
    assert model.calls == len(windows)  # every pick checked
    found = _m0(run_folder / windows[0])
    assert found is not None and float(found[0].min()) >= 30.0  # M0 from the review's low end
    picks = [a for a in read_attempts(run_folder) if a.stage == "picking" and a.unit != "line"]
    assert all(one.inputs["review"]["m0_from_hz"] == 30.0 for one in picks)
    # Picked again, the same pieces: the reviews kept in the run, the model not asked again.
    pick_line(processed, reviewing)
    assert model.calls == len(windows)


def test_a_review_that_makes_a_pick_worse_is_set_aside(
    processed: str, line_settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A review cutting M0 past the image's top: no M0 left, which G3 rejects.
    model = _Reviewing(low=1_000.0)

    def reviewer(manifest: object) -> Reviewer:
        del manifest
        return Reviewer("a line", lambda: model, "fake")

    monkeypatch.setattr(curves_module, "_reviewer", reviewer)
    monkeypatch.setattr(curves_module, "_bounded", lambda: True)
    monkeypatch.setattr(curves_module, "improve_line", _not_improved)
    monkeypatch.setattr(curves_module, "_chooser", _not_improved)
    run_folder = line_settings.output_dir / "line" / processed

    pick_line(processed, line_settings)

    # Every window keeps its own pick, the review said set aside: nothing made worse.
    windows = window_folders(run_folder)
    assert all(_m0(run_folder / unit) is not None for unit in windows)
    picks = [a for a in read_attempts(run_folder) if a.stage == "picking" and a.unit != "line"]
    latest = {one.unit: one for one in picks}
    assert all("set_aside" in one.inputs["review"] for one in latest.values())
    assert all(one.results["G3"].verdict != "reject" for one in latest.values())

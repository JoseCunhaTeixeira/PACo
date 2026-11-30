"""A line processed with no window length given: one composite image at every receiver
(sigpipe.masw.composite), its windows' lengths matched to each wavelength, nothing tried to
choose one length."""

import json
from pathlib import Path

import numpy as np
import pytest
import yaml
from obspy import Stream as ObspyStream
from obspy import Trace, UTCDateTime
from sigpipe.masw.composite import COMPOSITE_FILE
from sigpipe.masw.pipelines.common import stage_kwargs
from sigpipe.masw.runs import load_manifest

from paco.qc.coherence import COHERENCE_FILE
from paco.qc.config import QCConfig
from paco.qc.line import process_line
from paco.qc.log import read_attempts
from paco.settings import Settings

SAMPLING = 1000.0
RECEIVERS = 40
SOURCES = {"1.mseed": -3.0, "2.mseed": 42.0}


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

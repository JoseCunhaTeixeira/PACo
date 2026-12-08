"""The checks for changes that must not change results: scripts/same_outputs.py and
scripts/load_runs.py."""

import importlib.util
import json
from collections.abc import Sequence
from pathlib import Path
from types import ModuleType

import h5py
import numpy as np

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def _script(name: str) -> ModuleType:
    """scripts/<name>.py, loaded as a module."""
    found = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    assert found is not None and found.loader is not None
    module = importlib.util.module_from_spec(found)
    found.loader.exec_module(module)
    return module


def differences(before: Path, after: Path, atol: float = 0.0, rtol: float = 0.0) -> list[str]:
    return _script("same_outputs").differences(before, after, atol, rtol)


def load_failures(roots: Sequence[Path]) -> dict[str, str]:
    return _script("load_runs").load_failures(roots)


def test_same_outputs_ignores_times_run_ids_and_roots(tmp_path: Path) -> None:
    for side, run, at, seconds in (
        ("a", "20261204-004624-2666", "2026-12-04T00:51:50.24Z", 1.0),
        ("b", "20261205-101010-abcd", "2026-12-05T10:10:10Z", 2.5),
    ):
        folder = tmp_path / side / "line" / run
        folder.mkdir(parents=True)
        (folder / "run.json").write_text(
            json.dumps(
                {
                    "run_id": run,
                    "started_at": at,
                    "duration": seconds,
                    "duration_s": seconds,
                    "folder": str(folder),
                    "windows": 3,
                }
            )
        )
    assert differences(tmp_path / "a", tmp_path / "b") == []


def test_same_outputs_ignores_the_times_of_the_files_a_product_is_made_of(tmp_path: Path) -> None:
    # A line's product, made again: the same window files, written at other times.
    for side, written in (("a", 1_765_000_000_000_000_000), ("b", 1_765_000_123_000_000_000)):
        (tmp_path / side).mkdir()
        with h5py.File(tmp_path / side / "PseudoSections_0000.hdf5", "w") as file:
            file["energies"] = np.array([1.0, 2.0])
            file.attrs["made_of"] = json.dumps({"windows/xmid_0001/Image.hdf5": written})
            file.attrs["position"] = json.dumps({"x": 1.0})
    assert differences(tmp_path / "a", tmp_path / "b") == []


def test_same_outputs_reports_a_changed_number(tmp_path: Path) -> None:
    for side, value in (("a", 1.0), ("b", 1.5)):
        (tmp_path / side).mkdir()
        np.savez(tmp_path / side / "Spectrum_0000.npz", f=np.array([value]))
    assert differences(tmp_path / "a", tmp_path / "b") == ["Spectrum_0000.npz: f differs"]


def test_same_outputs_takes_a_file_numpy_cannot_read_as_a_whole(tmp_path: Path) -> None:
    # A test may leave an empty .npz: the same on both sides, it does not differ.
    for side in ("a", "b"):
        (tmp_path / side).mkdir()
        (tmp_path / side / "g3.npz").write_bytes(b"")
    assert differences(tmp_path / "a", tmp_path / "b") == []
    np.savez(tmp_path / "b" / "g3.npz", f=np.array([1.0]))
    assert differences(tmp_path / "a", tmp_path / "b") == ["g3.npz: differs"]


def test_same_outputs_compares_numbers_within_atol_dtype_aside(tmp_path: Path) -> None:
    # JSON and HDF5 numbers (an HDF5 object's fields held as JSON in its attributes too).
    for side, value, dtype in (("a", 2.0, np.float32), ("b", 2.000_000_4, np.float64)):
        (tmp_path / side).mkdir()
        with h5py.File(tmp_path / side / "grid.hdf5", "w") as file:
            file["vs"] = np.array([1.0, value, np.nan], dtype=dtype)
            file.attrs["position"] = json.dumps({"x": value, "kind": "grid"})
        model = {"vs": [1.0, value], "n": 3, "kind": "column"}
        (tmp_path / side / "model.json").write_text(json.dumps(model))
    assert differences(tmp_path / "a", tmp_path / "b") == [
        "grid.hdf5: @position differs",
        "grid.hdf5: vs differs",
        "model.json: differs",
    ]
    assert differences(tmp_path / "a", tmp_path / "b", atol=1e-6) == []
    model = {"vs": [1.0, 2.000_01], "n": 3, "kind": "column"}
    (tmp_path / "b" / "model.json").write_text(json.dumps(model))
    assert differences(tmp_path / "a", tmp_path / "b", atol=1e-6) == ["model.json: differs"]


def test_same_outputs_compares_numbers_within_rtol(tmp_path: Path) -> None:
    # A relative tolerance scales with each number, as numpy's isclose: 1e-6 of 2_000 is 2e-3.
    for side, value in (("a", 2_000.0), ("b", 2_000.001)):
        (tmp_path / side).mkdir()
        with h5py.File(tmp_path / side / "grid.hdf5", "w") as file:
            file["shear_velocities"] = np.array([value, np.nan])
            file.attrs["position"] = json.dumps({"x": value, "kind": "grid"})
        (tmp_path / side / "model.json").write_text(json.dumps({"shear_velocities": [value]}))
    changed = [
        "grid.hdf5: @position differs",
        "grid.hdf5: shear_velocities differs",
        "model.json: differs",
    ]
    assert differences(tmp_path / "a", tmp_path / "b", atol=1e-6) == changed
    assert differences(tmp_path / "a", tmp_path / "b", rtol=1e-6) == []
    assert differences(tmp_path / "a", tmp_path / "b", rtol=1e-7) == changed


def test_load_runs_reports_a_manifest_that_does_not_load(tmp_path: Path) -> None:
    run = tmp_path / "line" / "20261204-004624-2666"
    run.mkdir(parents=True)
    (run / "run.json").write_text("{}")
    assert list(load_failures([tmp_path])) == [str(run)]


def test_load_runs_reads_a_windows_petrophysical_model(tmp_path: Path) -> None:
    # Read with sigpipe's own rock physics, no extra: a model that does not load is reported.
    run = tmp_path / "line" / "20261204-004624-2666"
    window = run / "xmid_12.5"
    window.mkdir(parents=True)
    (run / "run.json").write_text("{}")
    (window / "PetroInversion_Model_0000.json").write_text("not a model\n")
    assert str(window) in load_failures([tmp_path])

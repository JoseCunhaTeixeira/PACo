"""The scripts, loaded as modules: the check for changes that must not change results
(same_outputs.py) and the synthetic sheets' account of a profile (synthetic_sheet.py). (The check
that old runs still load, scripts/load_runs.py, is PAC's: it loads their history too.)"""

import importlib.util
import json
import math
from pathlib import Path
from types import ModuleType

import h5py
import numpy as np

from paco.synthetic.library import library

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


def test_same_outputs_ignores_times_run_ids_and_roots(tmp_path: Path) -> None:
    for side, run, at, duration_s in (
        ("a", "20261204-004624-2666", "2026-12-04T00:51:50.24Z", 1.0),
        ("b", "20261205-101010-abcd", "2026-12-05T10:10:10Z", 2.5),
    ):
        folder = tmp_path / side / "profile" / run
        folder.mkdir(parents=True)
        (folder / "run.json").write_text(
            json.dumps(
                {
                    "run_id": run,
                    "started_at": at,
                    "duration_s": duration_s,
                    "folder": str(folder),
                    "windows": 3,
                }
            )
        )
    assert differences(tmp_path / "a", tmp_path / "b") == []


def test_same_outputs_ignores_the_times_of_the_files_a_product_is_made_of(tmp_path: Path) -> None:
    # A profile's product, made again: the same window files, written at other times.
    for side, written in (("a", 1_765_000_000_000_000_000), ("b", 1_765_000_123_000_000_000)):
        (tmp_path / side).mkdir()
        with h5py.File(tmp_path / side / "PseudoSections_0000.hdf5", "w") as file:
            file["energies"] = np.array([1.0, 2.0])
            file.attrs["made_of"] = json.dumps({"windows/xmid_0001/Image.hdf5": written})
            file.attrs["position"] = json.dumps({"x_m": 1.0})
    assert differences(tmp_path / "a", tmp_path / "b") == []


def test_same_outputs_reports_a_changed_number(tmp_path: Path) -> None:
    for side, value in (("a", 1.0), ("b", 1.5)):
        (tmp_path / side).mkdir()
        np.savez(tmp_path / side / "Samples_0000.npz", frequencies_hz=np.array([value]))
    assert differences(tmp_path / "a", tmp_path / "b") == [
        "Samples_0000.npz: frequencies_hz differs"
    ]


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
            file["shear_velocities_m_per_s"] = np.array([1.0, value, np.nan], dtype=dtype)
            file.attrs["position"] = json.dumps({"x_m": value, "kind": "grid"})
        model = {"shear_velocities_m_per_s": [1.0, value], "n": 3, "kind": "column"}
        (tmp_path / side / "model.json").write_text(json.dumps(model))
    assert differences(tmp_path / "a", tmp_path / "b") == [
        "grid.hdf5: @position differs",
        "grid.hdf5: shear_velocities_m_per_s differs",
        "model.json: differs",
    ]
    assert differences(tmp_path / "a", tmp_path / "b", atol=1e-6) == []
    model = {"shear_velocities_m_per_s": [1.0, 2.000_01], "n": 3, "kind": "column"}
    (tmp_path / "b" / "model.json").write_text(json.dumps(model))
    assert differences(tmp_path / "a", tmp_path / "b", atol=1e-6) == ["model.json: differs"]


def test_same_outputs_compares_numbers_within_rtol(tmp_path: Path) -> None:
    # A relative tolerance scales with each number, as numpy's isclose: 1e-6 of 2_000 is 2e-3.
    for side, value in (("a", 2_000.0), ("b", 2_000.001)):
        (tmp_path / side).mkdir()
        with h5py.File(tmp_path / side / "grid.hdf5", "w") as file:
            file["shear_velocities_m_per_s"] = np.array([value, np.nan])
            file.attrs["position"] = json.dumps({"x_m": value, "kind": "grid"})
        (tmp_path / side / "model.json").write_text(
            json.dumps({"shear_velocities_m_per_s": [value]})
        )
    changed = [
        "grid.hdf5: @position differs",
        "grid.hdf5: shear_velocities_m_per_s differs",
        "model.json: differs",
    ]
    assert differences(tmp_path / "a", tmp_path / "b", atol=1e-6) == changed
    assert differences(tmp_path / "a", tmp_path / "b", rtol=1e-6) == []
    assert differences(tmp_path / "a", tmp_path / "b", rtol=1e-7) == changed


def test_a_sheet_reads_a_profiles_trigger_errors_through_float_noise() -> None:
    sheet = _script("synthetic_sheet")
    spec = library()[0]

    def said(least_s: float, most_s: float) -> str:
        noise = spec.noise.replace(min_trigger_error_s=least_s, max_trigger_error_s=most_s)
        return sheet.trigger(spec.replace(noise=noise))

    # Its ends a float step apart, as two sums of one error make them: constant.
    assert said(0.003, math.nextafter(0.003, 1.0)) == "3 ms (constant)"
    assert said(0.002, 0.009) == "2 to 9 ms (varying)"
    assert said(0.0, 0.0) == "none"


def test_the_sheets_of_modeled_profiles_are_drawn_for_each_library_profile_alone(
    tmp_path: Path,
) -> None:
    sheet = _script("synthetic_sheet")
    for name in ("library_021", "library_021_clean", "library_003", "drawn_022", "library_x"):
        (tmp_path / name / "records").mkdir(parents=True)
    (tmp_path / "library_007").mkdir()  # no records: not a modeled profile
    assert sheet.modeled_profiles(tmp_path) == [
        (3, tmp_path / "library_003" / "records"),
        (21, tmp_path / "library_021" / "records"),
    ]

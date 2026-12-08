"""Whether two output trees hold the same results: each file compared with the file at the same
path in the other tree, times, run IDs and each tree's own root aside, so that a run made again
compares equal.

    UV_NO_SYNC=1 uv run python scripts/same_outputs.py BEFORE AFTER [--atol ATOL] [--rtol RTOL]

prints each difference and exits 1 if there is any.
- A folder named as a run ID pairs with the run-ID folder at the same place in the other tree,
  in sorted order.
- Text files are compared with their run IDs, ISO times and tree root replaced; JSON and JSONL
  files as their parsed values, without the keys `run_id`, `duration`, `duration_s`, `made_of`
  (the times of the files a product is made of) and `*_at`.
- NumPy and HDF5 files are compared array by array (dtype and values, NaN equal to NaN), and
  HDF5 attributes likewise, but those keys; every other file byte for byte.
- With --atol or --rtol, numbers (in JSON, NumPy and HDF5 files, and JSON held in HDF5 strings)
  compare within ATOL plus RTOL times the after's magnitude (numpy's isclose), whatever their type.
"""

import argparse
import json
import re
import sys
from pathlib import Path

import h5py
import numpy as np

RUN_FOLDER = re.compile(r"^\d{8}-\d{6}-[0-9a-f]{4}$")
RUN_ID = re.compile(r"\d{8}-\d{6}-[0-9a-f]{4}")
TIME = re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(\.\d+)?(Z|[+-]\d{2}:\d{2})?")
VOLATILE_KEYS = frozenset({"run_id", "duration", "duration_s", "made_of"})
NUMPY = frozenset({".npz", ".npy"})
HDF5 = frozenset({".hdf5", ".h5"})


def _files(root: Path) -> dict[str, Path]:
    """Each file under `root` by its path within it, a run-ID folder named by its rank among the
    run-ID folders beside it."""
    files: dict[str, Path] = {}

    def walk(folder: Path, key: tuple[str, ...]) -> None:
        children = sorted(folder.iterdir())
        runs = [c.name for c in children if c.is_dir() and RUN_FOLDER.match(c.name)]
        for child in children:
            name = f"<run {runs.index(child.name)}>" if child.name in runs else child.name
            if child.is_dir():
                walk(child, (*key, name))
            else:
                files["/".join((*key, name))] = child

    walk(root, ())
    return files


def _text(text: str, root: Path) -> str:
    """`text` with its tree's root, its run IDs and its ISO times replaced by placeholders."""
    for form in sorted({str(root), str(root.resolve())}, key=len, reverse=True):
        text = text.replace(form, "<root>")
    return TIME.sub("<time>", RUN_ID.sub("<run>", text))


def _stripped(value: object) -> object:
    """A parsed JSON value without the volatile keys (VOLATILE_KEYS) and `*_at`, at every
    depth."""
    if isinstance(value, dict):
        return {
            key: _stripped(item)
            for key, item in value.items()
            if key not in VOLATILE_KEYS and not str(key).endswith("_at")
        }
    if isinstance(value, list):
        return [_stripped(item) for item in value]
    return value


def _close(before: object, after: object, atol: float, rtol: float) -> bool:
    """Two parsed JSON values alike, their numbers within `atol` plus `rtol` times the after's
    magnitude whatever their type (NaN equal to NaN)."""
    if isinstance(before, dict) and isinstance(after, dict):
        return before.keys() == after.keys() and all(
            _close(before[key], after[key], atol, rtol) for key in before
        )
    if isinstance(before, list) and isinstance(after, list):
        return len(before) == len(after) and all(
            _close(one, other, atol, rtol) for one, other in zip(before, after, strict=True)
        )
    if isinstance(before, int | float) and isinstance(after, int | float):
        return bool(np.isclose(before, after, rtol=rtol, atol=atol, equal_nan=True))
    return before == after


def _same_json(before: str, after: str, atol: float, rtol: float) -> bool:
    """Two JSON texts alike as their parsed values without the volatile keys: written in one form
    (NaN kept), or their numbers within the tolerances when one is not 0. Raises ValueError for a
    text that does not parse."""
    one, other = _stripped(json.loads(before)), _stripped(json.loads(after))
    if json.dumps(one, sort_keys=True) == json.dumps(other, sort_keys=True):
        return True
    return (atol > 0 or rtol > 0) and _close(one, other, atol, rtol)


def _same_texts(name: str, before: str, after: str, atol: float, rtol: float) -> bool:
    if name.endswith(".json"):
        try:
            return _same_json(before, after, atol, rtol)
        except ValueError:
            pass
    if name.endswith(".jsonl"):
        lines = before.splitlines(), after.splitlines()
        if len(lines[0]) != len(lines[1]):
            return False
        for one, other in zip(*lines, strict=True):
            try:
                if not _same_json(one, other, atol, rtol):
                    return False
            except ValueError:
                if one != other:
                    return False
        return True
    return before == after


def _same_values(
    before: object, after: object, roots: tuple[Path, Path], atol: float, rtol: float
) -> bool:
    """Two arrays or values read from NumPy or HDF5 files: the same dtype and values, NaN equal to
    NaN, strings with their volatile parts replaced; when a tolerance is not 0, numbers within
    them whatever their dtype, and strings holding JSON compared as JSON files are."""
    tolerant = atol > 0 or rtol > 0
    if isinstance(before, bytes) and isinstance(after, bytes):
        before, after = before.decode("utf-8", "replace"), after.decode("utf-8", "replace")
    if isinstance(before, str) and isinstance(after, str):
        texts = _text(before, roots[0]), _text(after, roots[1])
        if texts[0] == texts[1] or not tolerant:
            return texts[0] == texts[1]
        try:
            return _same_json(*texts, atol, rtol)
        except ValueError:
            return False
    one, other = np.asarray(before), np.asarray(after)
    if one.shape != other.shape:
        return False
    if tolerant and one.dtype.kind in "iufc" and other.dtype.kind in "iufc":
        return bool(np.allclose(one, other, rtol=rtol, atol=atol, equal_nan=True))
    if one.dtype != other.dtype:
        return False
    if one.dtype.kind == "O":
        return all(
            _same_values(a, b, roots, atol, rtol)
            for a, b in zip(one.ravel(), other.ravel(), strict=True)
        )
    return bool(np.array_equal(one, other, equal_nan=one.dtype.kind in "fc"))


def _numpy_items(path: Path) -> dict[str, object]:
    if path.suffix == ".npy":
        return {"array": np.load(path, allow_pickle=False)}
    with np.load(path, allow_pickle=False) as saved:
        return {name: saved[name] for name in saved.files}


def _hdf5_items(path: Path) -> dict[str, object]:
    items: dict[str, object] = {}
    with h5py.File(path, "r") as file:

        def visit(name: str, item: h5py.Group | h5py.Dataset) -> None:
            for key, value in item.attrs.items():
                if key not in VOLATILE_KEYS:
                    items[f"{name}@{key}"] = value
            if isinstance(item, h5py.Dataset):
                items[name] = item[()]

        visit("", file)
        file.visititems(visit)
    return items


def _compare(
    name: str, before: Path, after: Path, roots: tuple[Path, Path], atol: float, rtol: float
) -> list[str]:
    """What differs between two files at the same place: nothing when their bytes are equal; a
    numpy or HDF5 file item by item, as a whole when it cannot be read."""
    one, other = before.read_bytes(), after.read_bytes()
    if one == other:
        return []
    suffix = before.suffix.lower()
    if suffix in NUMPY or suffix in HDF5:
        read = _numpy_items if suffix in NUMPY else _hdf5_items
        try:
            first, second = read(before), read(after)
        except EOFError, OSError, ValueError:
            return [f"{name}: differs"]
        return [
            f"{name}: {key} differs"
            for key in sorted(first.keys() | second.keys())
            if key not in first
            or key not in second
            or not _same_values(first[key], second[key], roots, atol, rtol)
        ]
    try:
        texts = _text(one.decode("utf-8"), roots[0]), _text(other.decode("utf-8"), roots[1])
    except UnicodeDecodeError:
        return [f"{name}: differs"]
    return [] if _same_texts(name, *texts, atol, rtol) else [f"{name}: differs"]


def differences(before: Path, after: Path, atol: float = 0.0, rtol: float = 0.0) -> list[str]:
    """Each difference between the trees `before` and `after`, by path within `before` (within
    `after` for a file only there), numbers compared within `atol` plus `rtol` times the after's
    magnitude."""
    one, other = _files(before), _files(after)
    found: list[str] = []
    for key in sorted(one.keys() | other.keys()):
        if key not in other:
            found.append(f"{one[key].relative_to(before)}: only in before")
        elif key not in one:
            found.append(f"{other[key].relative_to(after)}: only in after")
        else:
            name = str(one[key].relative_to(before))
            found.extend(_compare(name, one[key], other[key], (before, after), atol, rtol))
    return found


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path)
    parser.add_argument("--atol", type=float, default=0.0)
    parser.add_argument("--rtol", type=float, default=0.0)
    arguments = parser.parse_args()
    found = differences(arguments.before, arguments.after, arguments.atol, arguments.rtol)
    for line in found:
        print(line)
    sys.exit(1 if found else 0)


if __name__ == "__main__":
    main()

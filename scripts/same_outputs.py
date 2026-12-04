"""Whether two output trees hold the same results: each file compared with the file at the same
path in the other tree, times, run IDs and each tree's own root aside, so that a run made again
compares equal.

    UV_NO_SYNC=1 uv run python scripts/same_outputs.py BEFORE AFTER

prints each difference and exits 1 if there is any.
- A folder named as a run ID pairs with the run-ID folder at the same place in the other tree,
  in sorted order.
- Text files are compared with their run IDs, ISO times and tree root replaced; JSON and JSONL
  files as their parsed values, without the keys `run_id`, `duration_s` and `*_at`.
- NumPy and HDF5 files are compared array by array (dtype and values, NaN equal to NaN), and
  HDF5 attributes likewise; every other file byte for byte.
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
VOLATILE_KEYS = frozenset({"run_id", "duration_s"})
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
    """A parsed JSON value without the keys `run_id`, `duration_s` and `*_at`, at every depth."""
    if isinstance(value, dict):
        return {
            key: _stripped(item)
            for key, item in value.items()
            if key not in VOLATILE_KEYS and not str(key).endswith("_at")
        }
    if isinstance(value, list):
        return [_stripped(item) for item in value]
    return value


def _json(text: str) -> str:
    """JSON text as its parsed value without the volatile keys, written in one form (NaN kept)."""
    return json.dumps(_stripped(json.loads(text)), sort_keys=True)


def _same_texts(name: str, before: str, after: str) -> bool:
    if name.endswith(".json"):
        try:
            return _json(before) == _json(after)
        except ValueError:
            pass
    if name.endswith(".jsonl"):
        lines = before.splitlines(), after.splitlines()
        if len(lines[0]) != len(lines[1]):
            return False
        for one, other in zip(*lines, strict=True):
            try:
                if _json(one) != _json(other):
                    return False
            except ValueError:
                if one != other:
                    return False
        return True
    return before == after


def _same_values(before: object, after: object, roots: tuple[Path, Path]) -> bool:
    """Two arrays or values read from NumPy or HDF5 files: the same dtype and values, NaN equal to
    NaN, strings with their volatile parts replaced."""
    if isinstance(before, bytes) and isinstance(after, bytes):
        before, after = before.decode("utf-8", "replace"), after.decode("utf-8", "replace")
    if isinstance(before, str) and isinstance(after, str):
        return _text(before, roots[0]) == _text(after, roots[1])
    one, other = np.asarray(before), np.asarray(after)
    if one.dtype != other.dtype or one.shape != other.shape:
        return False
    if one.dtype.kind == "O":
        return all(
            _same_values(a, b, roots) for a, b in zip(one.ravel(), other.ravel(), strict=True)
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
                items[f"{name}@{key}"] = value
            if isinstance(item, h5py.Dataset):
                items[name] = item[()]

        visit("", file)
        file.visititems(visit)
    return items


def _compare(name: str, before: Path, after: Path, roots: tuple[Path, Path]) -> list[str]:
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
            or not _same_values(first[key], second[key], roots)
        ]
    try:
        texts = _text(one.decode("utf-8"), roots[0]), _text(other.decode("utf-8"), roots[1])
    except UnicodeDecodeError:
        return [f"{name}: differs"]
    return [] if _same_texts(name, *texts) else [f"{name}: differs"]


def differences(before: Path, after: Path) -> list[str]:
    """Each difference between the trees `before` and `after`, by path within `before` (within
    `after` for a file only there)."""
    one, other = _files(before), _files(after)
    found: list[str] = []
    for key in sorted(one.keys() | other.keys()):
        if key not in other:
            found.append(f"{one[key].relative_to(before)}: only in before")
        elif key not in one:
            found.append(f"{other[key].relative_to(after)}: only in after")
        else:
            name = str(one[key].relative_to(before))
            found.extend(_compare(name, one[key], other[key], (before, after)))
    return found


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path)
    arguments = parser.parse_args()
    found = differences(arguments.before, arguments.after)
    for line in found:
        print(line)
    sys.exit(1 if found else 0)


if __name__ == "__main__":
    main()

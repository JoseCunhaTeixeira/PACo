"""Whether old runs still load: every run folder (one holding run.json) under some folders, read
with sigpipe's loaders, and what fails, by folder.

    UV_NO_SYNC=1 uv run python scripts/load_runs.py ROOT...

prints {folder: "Type: message"} as sorted JSON (a folder's failures joined by "; "). A run's
record and QC log (PACo's reader) are read, then in each of its windows every file the loaders read: the image,
the curves and the changes, the inversion's parameters, spreads and samples, and the
petrophysical model, its curve and its profiles. A file a window lacks is skipped. The
petrophysical files are read only where sigpipe's petrophysics is installed (santiludo: PAC's
environment has it, PACo's not), so run it from PAC to read them all.
"""

import argparse
import importlib.util
import json
import sys
from collections.abc import Callable, Sequence
from functools import partial
from pathlib import Path

from sigpipe.dataio.dispersion.picks import load_curves
from sigpipe.dataio.inversion.window import (
    PARAMETERS_FILE,
    SAMPLES_FILE,
    load_misfits,
    load_parameters,
    load_profiles,
    load_samples,
    load_spread,
    load_vs_spread,
)
from sigpipe.dataio.run.finding import IMAGE_FILE, load_image, window_folders
from sigpipe.dataio.run.history import read_changes
from sigpipe.dataio.run.models import RunManifest

from paco.qc.log import log_entries

MANIFEST = "run.json"
PETRO = importlib.util.find_spec("santiludo") is not None


def _manifest(run: Path) -> RunManifest:
    return RunManifest.model_validate_json((run / MANIFEST).read_text(encoding="utf-8"))


def _petro_loaders(folder: Path) -> list[Callable[[], object]]:
    """The loaders of window folder `folder`'s petrophysical files; none without santiludo."""
    if not PETRO:
        return []
    from sigpipe.dataio.petro_model.window import (
        QUANTITIES,
        load_modeled_curve,
        load_petro_model,
        load_profile,
    )

    return [
        partial(load_petro_model, folder),
        partial(load_modeled_curve, folder),
        *(partial(load_profile, folder, quantity) for quantity in QUANTITIES),
    ]


def _window_loaders(folder: Path) -> list[Callable[[], object]]:
    """Each loader of window folder `folder`'s files, called as its signature asks."""
    image, parameters, samples = (
        folder / IMAGE_FILE,
        folder / PARAMETERS_FILE,
        folder / SAMPLES_FILE,
    )
    loaders: list[Callable[[], object]] = [
        partial(load_curves, folder),
        partial(read_changes, folder),
        partial(load_spread, folder),
        partial(load_vs_spread, folder),
        *_petro_loaders(folder),
    ]
    if image.exists():
        loaders.append(partial(load_image, folder))
    if parameters.exists():
        loaders.append(partial(load_parameters, parameters))
    if samples.exists():
        loaders += [partial(load_misfits, samples), partial(load_samples, samples)]
        loaders.append(partial(load_profiles, samples))
    return loaders


def load_failures(roots: Sequence[Path]) -> dict[str, str]:
    """Per folder of a run under `roots` (the run's own, or one of its windows'), what failed to
    load, as "Type: message"; folders that load left out."""
    failures: dict[str, list[str]] = {}

    def attempt[T](folder: Path, load: Callable[[], T]) -> T | None:
        try:
            return load()
        except FileNotFoundError:
            return None
        except Exception as error:  # every failure is what this check reports
            failures.setdefault(str(folder), []).append(f"{type(error).__name__}: {error}")
            return None

    for root in roots:
        for run in sorted(manifest.parent for manifest in root.rglob(MANIFEST)):
            attempt(run, partial(_manifest, run))
            attempt(run, partial(log_entries, run))
            for name in attempt(run, partial(window_folders, run)) or []:
                for load in _window_loaders(run / name):
                    attempt(run / name, load)
    return {folder: "; ".join(found) for folder, found in sorted(failures.items())}


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("roots", type=Path, nargs="+")
    arguments = parser.parse_args()
    if not PETRO:
        print("santiludo is not installed: the petrophysical files are not read", file=sys.stderr)
    print(json.dumps(load_failures(arguments.roots), indent=1, sort_keys=True))


if __name__ == "__main__":
    main()

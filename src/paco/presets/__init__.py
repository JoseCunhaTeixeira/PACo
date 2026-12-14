"""PACo's presets, its own choices: the processing its workflow starts a line from in each mode, a
file a mode (active.yaml, passive.yaml, passive-active.yaml) beside this module."""

import functools
from pathlib import Path

from sigpipe.applications.line.processing import LineProcessing, ProcessingMode


@functools.cache
def preset(mode: ProcessingMode) -> LineProcessing:
    """The processing PACo's workflow starts a line in `mode` from: <mode>.yaml beside this
    module, read once (a processing is frozen)."""
    return LineProcessing.load(Path(__file__).parent / f"{mode.value}.yaml")

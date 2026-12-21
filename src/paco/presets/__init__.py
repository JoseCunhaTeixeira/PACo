"""PACo's presets, its own choices: the processing the assistant starts a profile from in each mode,
a file a mode (active.yaml, passive.yaml, passive-active.yaml) beside this module."""

import functools
from pathlib import Path

from sigpipe.applications.profile.processing import ProcessingMode, ProfileProcessing


@functools.cache
def preset(mode: ProcessingMode) -> ProfileProcessing:
    """The processing the assistant starts a profile in `mode` from: <mode>.yaml beside this module,
    read once (a processing is frozen)."""
    return ProfileProcessing.load(Path(__file__).parent / f"{mode.value}.yaml")

"""The workflow's test lines: the stored ones (tests/stored_lines) as `made_lines` copies them,
read once a session; the inversion's chains short in every workflow test (a run test of what comes
before the inversion runs its line uninverted: run_line's `invert`)."""

from pathlib import Path

import pytest
from sigpipe.io.profile_folder import read_profile
from workflow_lines import SHORT_SAMPLING, Lines

from paco.synthetic.truth import load_truth
from paco.workflow.run import run_line


@pytest.fixture(autouse=True)
def short_chains(monkeypatch: pytest.MonkeyPatch) -> None:
    """The workflow's runs given no sampling inverted with SHORT_SAMPLING (run_line's default, the
    workflow's sampling), a run's windows inverted in a few seconds."""
    defaults = run_line.__kwdefaults__
    assert defaults is not None  # its settings are keyword-only
    monkeypatch.setitem(defaults, "sampling", SHORT_SAMPLING)


@pytest.fixture(scope="session")
def lines(made_lines: dict[str, Path]) -> Lines:
    """The stored line (noisy: "active"; "active_clean" its clean twin), its truth, its profile
    and its folder."""
    return {
        name: (load_truth(folder), read_profile(folder), folder)
        for name, folder in made_lines.items()
    }

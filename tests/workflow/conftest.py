"""The workflow's test lines: the stored ones (tests/stored_lines) as `made_lines` copies them,
read once a session; the inversion's chains short in every workflow test, and no inversion in a
run test of what comes before it (`uninverted`)."""

from pathlib import Path

import pytest
from sigpipe.io.profile_folder import read_profile
from workflow_lines import SHORT_SAMPLING, Lines

from paco.synthetic.truth import load_truth
from paco.workflow import inversion
from paco.workflow import run as running


@pytest.fixture(autouse=True)
def short_chains(monkeypatch: pytest.MonkeyPatch) -> None:
    """The workflow's inversions sampled with SHORT_SAMPLING, a run's windows inverted in a few
    seconds."""
    monkeypatch.setattr(inversion, "SAMPLING", SHORT_SAMPLING)


@pytest.fixture
def uninverted(monkeypatch: pytest.MonkeyPatch) -> None:
    """The workflow's run without its inversion (each run's windows inverted twice by the short
    chains, half a minute), for a test of what comes before it."""

    def inverting_none(*_: object, **__: object) -> tuple[dict[str, object], tuple[object, ...]]:
        return {}, ()

    monkeypatch.setattr(running, "invert_windows", inverting_none)


@pytest.fixture(scope="session")
def lines(made_lines: dict[str, Path]) -> Lines:
    """The stored line (noisy: "active"; "active_clean" its clean twin), its truth, its profile
    and its folder."""
    return {
        name: (load_truth(folder), read_profile(folder), folder)
        for name, folder in made_lines.items()
    }

"""The workflow's test lines: the stored ones (tests/stored_lines) as `made_lines` copies them,
read once a session."""

from pathlib import Path

import pytest
from sigpipe.io.profile_folder import read_profile
from workflow_lines import Lines

from paco.synthetic.truth import load_truth


@pytest.fixture(scope="session")
def lines(made_lines: dict[str, Path]) -> Lines:
    """The stored line (noisy: "active"; "active_clean" its clean twin), its truth, its profile
    and its folder."""
    return {
        name: (load_truth(folder), read_profile(folder), folder)
        for name, folder in made_lines.items()
    }

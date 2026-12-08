"""The workflow's test lines, made once a session (workflow_lines)."""

from pathlib import Path

import pytest
from sigpipe.io.profile_folder import read_profile
from sigpipe.objects.acquisition.profile import Profile
from synthlines.dataio.run import write_run
from synthlines.lines import Line, make_line
from workflow_lines import FILES


@pytest.fixture(scope="session")
def lines(tmp_path_factory: pytest.TempPathFactory) -> dict[str, tuple[Line, Profile, Path]]:
    """Each mode's line, its profile and its folder (the line written as the profile `line`)."""
    made: dict[str, tuple[Line, Profile, Path]] = {}
    for mode, file in FILES.items():
        line = make_line(file)
        folder = tmp_path_factory.mktemp(mode) / "input" / "line"
        write_run(line, folder)
        made[mode] = (line, read_profile(folder), folder)
    return made

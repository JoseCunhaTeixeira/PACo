"""The workflow's test lines, made once a session (workflow_lines)."""

import pytest
from sigpipe.base.workspace import Folders
from sigpipe.dataio.profile import load_profile
from sigpipe.objects.profile import Profile
from synthlines.dataio.run import write_run
from synthlines.lines import Line, make_line
from workflow_lines import FILES, WORKERS


@pytest.fixture(scope="session")
def lines(tmp_path_factory: pytest.TempPathFactory) -> dict[str, tuple[Line, Profile, Folders]]:
    """Each mode's line, its profile and its folders (the line written as the profile `line`)."""
    made: dict[str, tuple[Line, Profile, Folders]] = {}
    for mode, file in FILES.items():
        root = tmp_path_factory.mktemp(mode)
        line = make_line(file)
        write_run(line, root / "input" / "line")
        folders = Folders(input_dir=root / "input", output_dir=root / "output", workers=WORKERS)
        made[mode] = (line, load_profile("line", folders), folders)
    return made

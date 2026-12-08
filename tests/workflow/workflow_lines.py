"""What the workflow's tests share (conftest's `lines` reads the stored lines' copies,
`made_lines`): the lines' type, their receivers' count, the cores a run takes and a run's folder."""

from pathlib import Path

from sigpipe.objects.acquisition.profile import Profile

from paco.synthetic.truth import LineTruth

# Each line's truth, its profile and its folder, by name.
Lines = dict[str, tuple[LineTruth, Profile, Path]]
# The receivers' count of the stored lines, the cores the tests' runs take.
RECEIVER_COUNT, WORKERS = 24, 2


def run_folder(tmp_path: Path) -> Path:
    """A run's folder in `tmp_path`, made."""
    folder = tmp_path / "run"
    folder.mkdir()
    return folder

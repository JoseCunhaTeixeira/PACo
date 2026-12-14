"""What the workflow's tests share (conftest's `lines` reads the stored lines' copies,
`made_lines`): the lines' type, their receivers' count, the cores a run takes, the inversions'
sampling and a run's folder."""

from pathlib import Path

from sigpipe.objects.acquisition.profile import Profile
from sigpipe.objects.inversion.inversion import Sampling

from paco.synthetic.truth import LineTruth

# Each line's truth, its profile and its folder, by name.
Lines = dict[str, tuple[LineTruth, Profile, Path]]
# The receivers' count of the stored lines, the cores the tests' runs take.
RECEIVER_COUNT, WORKERS = 24, 2
# The workflow's inversions in the tests (conftest's short_chains): chains this short never
# converge, so each window is inverted again with RETRY_FACTOR times as many.
SHORT_SAMPLING = Sampling(iteration_count=1_500, chain_count=2)


def run_folder(tmp_path: Path) -> Path:
    """A run's folder in `tmp_path`, made."""
    folder = tmp_path / "run"
    folder.mkdir()
    return folder

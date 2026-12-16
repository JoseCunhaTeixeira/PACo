"""What the assistant's tests share (conftest's `lines` reads the stored lines' copies,
`made_lines`): the lines' type, their receivers' count, the cores a run takes, the inversions'
sampling, the window length the computed line keeps."""

from pathlib import Path

from sigpipe.objects.acquisition.profile import Profile
from sigpipe.objects.inversion.inversion import Sampling

from paco.synthetic.truth import LineTruth

# Each line's truth, its profile and its folder, by name.
Lines = dict[str, tuple[LineTruth, Profile, Path]]
# The receivers' count of the stored lines, the cores the tests' runs take.
RECEIVER_COUNT, WORKERS = 24, 2
# The inversions in the tests: chains this short never converge, so each window is inverted again
# with RETRY_FACTOR times as many.
SHORT_SAMPLING = Sampling(iteration_count=1_500, chain_count=2)
# The window length kept on the computed line (conftest's `computed`), its row's label.
KEPT_LENGTH = "9 receivers"

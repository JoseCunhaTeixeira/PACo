"""The stored test lines (tests/lines): one small active line and its clean twin, each a folder of
sigpipe's files (its records, its description, what it drew), made once by scripts/test_lines.py.
SPECFEM2D takes minutes to model a line, so the tests read them and model nothing. A test that
reads a line's truth reads a copy that holds it (`made_lines`, tests/conftest.py)."""

from pathlib import Path

from sigpipe.applications.line.modeling import ModeledLine, named_files, write_line
from sigpipe.objects.acquisition.acquisition import LinearAcquisition, known_acquisition
from sigpipe.objects.records.stream import Stream

from paco.synthetic.lines import read_line
from paco.synthetic.truth import TRUTH_FILE, line_truth

ACTIVE = Path(__file__).parent / "lines" / "active"
ACTIVE_CLEAN = Path(__file__).parent / "lines" / "active_clean"
# Each stored line by its name.
STORED = {"active": ACTIVE, "active_clean": ACTIVE_CLEAN}


def short_line(made_folder: Path, folder: Path, receiver_count: int) -> None:
    """The line made in `made_folder` (a copy of a stored line, with its truth) with its first
    `receiver_count` receivers alone, written into the new `folder` as a line made (its truth the
    shorter line's)."""
    made = read_line(made_folder)
    receivers = made.description.receivers
    assert receivers is not None  # a made line's: sigpipe makes none without
    description = made.description.replace(receivers=receivers.replace(count=receiver_count))
    write_line(
        ModeledLine(
            description=description,
            records={
                name: _first_receivers(stream, receiver_count)
                for name, stream in made.records.items()
            },
            drew=made.drew,
            meshes=(),  # cut from the line's records: no run of its own
            files=named_files(description),
        ),
        folder,
    )
    line_truth(description).save(folder / TRUTH_FILE)


def _first_receivers(stream: Stream, receiver_count: int) -> Stream:
    """`stream`, a made line's record (its source and receivers known), with its first
    `receiver_count` receivers alone."""
    acquisition = known_acquisition(stream.acquisition)
    return stream.replace(
        amplitudes=stream.amplitudes[:receiver_count],
        acquisition=LinearAcquisition(
            source=acquisition.source, receivers=acquisition.receivers[:receiver_count]
        ),
    )

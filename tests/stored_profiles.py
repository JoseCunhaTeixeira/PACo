"""The stored test profiles (tests/profiles): one small active profile and its clean twin, each a
folder of sigpipe's files (its records, its description, what it drew), modeled once by
scripts/test_profiles.py. SPECFEM2D takes minutes to model a profile, so the tests read them and
model nothing. A test that reads a profile's truth reads a copy that holds it (`modeled_profiles`,
tests/conftest.py)."""

from pathlib import Path

from sigpipe.applications.profile.modeling import ModeledProfile, named_files, write_modeled_profile
from sigpipe.objects.acquisition.acquisition import LinearAcquisition, known_acquisition
from sigpipe.objects.records.stream import Stream

from paco.synthetic.profiles import read_synthetic_profile
from paco.synthetic.truth import TRUTH_FILE, profile_truth

ACTIVE = Path(__file__).parent / "profiles" / "active"
ACTIVE_CLEAN = Path(__file__).parent / "profiles" / "active_clean"
# Each stored profile by its name.
STORED = {"active": ACTIVE, "active_clean": ACTIVE_CLEAN}


def short_profile(modeled_folder: Path, folder: Path, receiver_count: int) -> None:
    """The profile modeled in `modeled_folder` (a copy of a stored profile, with its truth) with its
    first `receiver_count` receivers alone, written into the new `folder` as a profile modeled (its
    truth the shorter profile's)."""
    synthetic = read_synthetic_profile(modeled_folder)
    receivers = synthetic.description.receivers
    assert receivers is not None  # a modeled profile's: sigpipe models none without
    description = synthetic.description.replace(receivers=receivers.replace(count=receiver_count))
    write_modeled_profile(
        ModeledProfile(
            description=description,
            records={
                name: _first_receivers(stream, receiver_count)
                for name, stream in synthetic.records.items()
            },
            drew=synthetic.drew,
            meshes=(),  # cut from the profile's records: no run of its own
            files=named_files(description),
        ),
        folder,
    )
    profile_truth(description).save(folder / TRUTH_FILE)


def _first_receivers(stream: Stream, receiver_count: int) -> Stream:
    """`stream`, a modeled profile's record (its source and receivers known), with its first
    `receiver_count` receivers alone."""
    acquisition = known_acquisition(stream.acquisition)
    return stream.replace(
        amplitudes=stream.amplitudes[:receiver_count],
        acquisition=LinearAcquisition(
            source=acquisition.source, receivers=acquisition.receivers[:receiver_count]
        ),
    )

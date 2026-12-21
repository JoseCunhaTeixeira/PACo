"""A synthetic profile: its description's records modeled by sigpipe (SPECFEM2D's shots, which
take minutes) and written as the profile sigpipe reads, its truth (truth.profile_truth) beside it. A
profile's folder is read back whole by `read_synthetic_profile`."""

import threading
from pathlib import Path

import numpy as np
from sigpipe.applications.profile.modeling import (
    DrawnProfile,
    ProfileDescription,
    model_profile,
    read_profile_files,
    receiver_positions_m,
    write_modeled_profile,
)
from sigpipe.applications.profile.processing import read_record
from sigpipe.io.profile_folder import read_profile
from sigpipe.objects.acquisition.profile import Profile
from sigpipe.objects.forward.wavelet import BandWavelet
from sigpipe.objects.model import Model
from sigpipe.objects.records.stream import Stream
from sigpipe.running.tasks import ProgressCallback

from paco.synthetic.truth import TRUTH_FILE, ProfileTruth, load_truth, profile_truth


class SyntheticProfile(Model):
    """A profile modeled, read back from its folder: its `description` and what it `drew` (sigpipe's
    files), its `truth`, its `profile` as sigpipe reads it and its `records` (a Stream each, by its
    file's name)."""

    description: ProfileDescription
    drew: DrawnProfile
    truth: ProfileTruth
    profile: Profile
    records: dict[str, Stream]

    @property
    def receiver_positions_m(self) -> np.ndarray:
        """The receivers' positions (m along the profile), in order."""
        return np.array(receiver_positions_m(self.description.receivers))


def model_synthetic_profile(
    description: ProfileDescription,
    folder: Path,
    workers: int,
    on_progress: ProgressCallback | None = None,
    stop: threading.Event | None = None,
) -> None:
    """The profile `description` describes, modeled on `workers` cores and written into the new or
    empty `folder` (sigpipe's model_profile and write_modeled_profile: ValueError where the physics
    refuses the profile, sigpipe.running.tasks.Stopped where `stop` is set), its truth beside it
    (TRUTH_FILE). The truth is made first: a ground it cannot be made on is refused before any
    run."""
    truth = profile_truth(description)
    write_modeled_profile(model_profile(description, workers, on_progress, stop), folder)
    truth.save(folder / TRUTH_FILE)


def read_synthetic_profile(folder: Path) -> SyntheticProfile:
    """The profile modeled in `folder`, read back whole."""
    description, drew = read_profile_files(folder)
    profile = read_profile(folder)
    return SyntheticProfile(
        description=description,
        drew=drew,
        truth=load_truth(folder),
        profile=profile,
        records={record.name: read_record(folder, profile, record) for record in profile.records},
    )


def clean_twin(description: ProfileDescription) -> ProfileDescription:
    """`description`'s clean twin: the same ground, receivers and shots, without what the profile
    adds to its waves (white noise, bursts, spikes, bad traces, trigger errors). Its attenuation
    stays: it is the ground's."""
    return description.replace(noise=description.noise.replace(clean=True))


def source_band_hz(description: ProfileDescription) -> tuple[float, float]:
    """The band (Hz) a profile's source excites: its wavelet's min and max frequencies (a band
    wavelet's: the library draws no other)."""
    wavelet = description.source.wavelet
    if not isinstance(wavelet, BandWavelet):
        raise ValueError(f"A profile's band is its band wavelet's, got a {wavelet.kind} wavelet")
    return wavelet.min_frequency_hz, wavelet.max_frequency_hz

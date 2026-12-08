"""A synthetic line made: its description's records modelled by sigpipe (SPECFEM2D's shots, which
take minutes) and written as the profile sigpipe reads, its truth (truth.line_truth) beside it. A
line's folder is read back whole by `read_line`."""

import threading
from pathlib import Path

import numpy as np
from sigpipe.applications.line.modelling import (
    DrawnLine,
    LineDescription,
    model_line,
    read_line_files,
    receiver_positions_m,
    write_line,
)
from sigpipe.applications.line.processing import read_record
from sigpipe.io.profile_folder import read_profile
from sigpipe.objects.acquisition.profile import Profile
from sigpipe.objects.forward.wavelet import BandWavelet
from sigpipe.objects.model import Model
from sigpipe.objects.records.stream import Stream
from sigpipe.running.tasks import ProgressCallback

from paco.synthetic.truth import TRUTH_FILE, LineTruth, line_truth, load_truth


class MadeLine(Model):
    """A line made, read back from its folder: its `description` and what it `drew` (sigpipe's
    files), its `truth`, its `profile` as sigpipe reads it and its `records` (a Stream each, by its
    file's name)."""

    description: LineDescription
    drew: DrawnLine
    truth: LineTruth
    profile: Profile
    records: dict[str, Stream]

    @property
    def receiver_positions_m(self) -> np.ndarray:
        """The receivers' positions (m along the line), in order."""
        return np.array(receiver_positions_m(self.description.receivers))


def make_line(
    description: LineDescription,
    folder: Path,
    workers: int,
    on_progress: ProgressCallback | None = None,
    stop: threading.Event | None = None,
) -> None:
    """The line `description` describes, modelled on `workers` cores and written into the new or
    empty `folder` (sigpipe's model_line and write_line: ValueError where the physics refuses the
    line, sigpipe.running.tasks.Stopped where `stop` is set), its truth beside it (TRUTH_FILE). The
    truth is made first: a ground it cannot be made on is refused before any run."""
    truth = line_truth(description)
    write_line(model_line(description, workers, on_progress, stop), folder)
    truth.save(folder / TRUTH_FILE)


def read_line(folder: Path) -> MadeLine:
    """The line made in `folder`, read back whole."""
    description, drew = read_line_files(folder)
    profile = read_profile(folder)
    return MadeLine(
        description=description,
        drew=drew,
        truth=load_truth(folder),
        profile=profile,
        records={record.name: read_record(folder, profile, record) for record in profile.records},
    )


def clean_twin(description: LineDescription) -> LineDescription:
    """`description`'s clean twin: the same ground, receivers and shots, without what the line adds
    to its waves (white noise, bursts, spikes, bad traces, trigger errors). Its attenuation stays:
    it is the ground's."""
    return description.replace(noise=description.noise.replace(clean=True))


def source_band_hz(description: LineDescription) -> tuple[float, float]:
    """The band (Hz) a line's source excites: its wavelet's min and max frequencies (a band
    wavelet's: the library draws no other)."""
    wavelet = description.source.wavelet
    if not isinstance(wavelet, BandWavelet):
        raise ValueError(f"A line's band is its band wavelet's, got a {wavelet.kind} wavelet")
    return wavelet.min_frequency_hz, wavelet.max_frequency_hz

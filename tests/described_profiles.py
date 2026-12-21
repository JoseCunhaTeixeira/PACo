"""A profile's description on a given ground, for the tests that read its truth and model
nothing."""

from sigpipe.applications.profile.modeling import (
    ChangingGround,
    ColumnGround,
    ProfileDescription,
    Receivers,
    Recording,
    Shots,
    ShotSource,
)
from sigpipe.objects.forward.modeling import Specfem2D
from sigpipe.objects.forward.wavelet import BandWavelet


def described(
    ground: ColumnGround | ChangingGround, quality_factor: float | None = 30.0
) -> ProfileDescription:
    """A profile of 24 receivers 2 m apart (from 0 to 46 m) on `ground`, its Q `quality_factor`
    (None: elastic)."""
    return ProfileDescription(
        ground=ground,
        quality_factor=quality_factor,
        receivers=Receivers(count=24, spacing_m=2.0),
        shots=Shots(every=6),
        record=Recording(duration_s=1.0, sampling_frequency_hz=500.0, quantity="displacement"),
        source=ShotSource(wavelet=BandWavelet(min_frequency_hz=4.0, max_frequency_hz=80.0)),
        specfem2d=Specfem2D(geometry="plane_strain", source_type="vertical"),
        seed=2,
    )

"""What the assistant's tests share (conftest's `lines` reads the stored lines' copies,
`made_lines`): the lines' type, their receivers' count, the cores a run takes, the inversions'
sampling, the window length the computed line keeps, and a model's report edited to hold what
the checks find (passing, then with_bounds)."""

from pathlib import Path

from sigpipe.objects.acquisition.profile import Profile
from sigpipe.objects.inversion.inversion import Sampling
from sigpipe.objects.measures.report import BoundFraction, ModelReport

from paco.synthetic.truth import LineTruth

# Each line's truth, its profile and its folder, by name.
Lines = dict[str, tuple[LineTruth, Profile, Path]]
# The receivers' count of the stored lines, the cores the tests' runs take.
RECEIVER_COUNT, WORKERS = 24, 2
# The inversions in the tests: chains this short never converge; the iterations given, so none is
# inverted again for it.
SHORT_SAMPLING = Sampling(iteration_count=1_500, chain_count=2)
# The window length kept on the computed line (conftest's `computed`), its row's label.
KEPT_LENGTH = "9 receivers"


def passing(report: ModelReport) -> ModelReport:
    """`report` holding nothing a check finds: chains converged, nothing piled at a bound, the
    whole column informed, both models fitting every picked point, plausible Vs."""
    inversion = report.inversion
    fits = tuple(
        fit.model_copy(
            update={
                "normalized_rms": 1.0,
                "missing_point_count": 0,
                "lowest_missing_frequency_hz": None,
                "bands": tuple(
                    band.model_copy(update={"normalized_rms": 1.0}) for band in fit.bands
                ),
            }
        )
        for fit in inversion.fits
    )
    return report.model_copy(
        update={
            "chains_agree": True,
            "converged": True,
            "informed": True,
            "inversion": inversion.model_copy(
                update={
                    "fits": fits,
                    "bound_fractions": (),
                    "informed_depth_m": None,
                    "layered_shear_velocities_m_per_s": (200.0, 400.0),
                }
            ),
        }
    )


def with_bounds(report: ModelReport, *piled: BoundFraction) -> ModelReport:
    """`report` with the posterior's fractions at its bounds `piled`."""
    return report.model_copy(
        update={"inversion": report.inversion.model_copy(update={"bound_fractions": piled})}
    )

"""The muting's settings: the five mutes a cone gives, from the least cutting to the most, and the
profile's trigger where the first breaks put the shots."""

from sigpipe.objects.acquisition.window import Exclusions
from sigpipe.objects.measures.report import Measure
from sigpipe.objects.records.cone import Cone

from paco.assistant.cleaning import GateResult, Settled, kept_results
from paco.assistant.muting import mute_candidates, mute_settings, profile_trigger


def _judged(error_s: float) -> GateResult:
    measure = Measure(name="trigger_error_s", kind="number", value=error_s, passed=True, unit="s")
    return GateResult(gate="G1", unit="1.dat", verdict="pass", measures=(measure,))


def test_the_profiles_trigger_moves_only_beyond_10_ms() -> None:
    within = {name: _judged(0.005) for name in ("1.dat", "2.dat", "3.dat")}
    assert profile_trigger(within, {}, limit_s=0.01) == ({}, ())

    beyond = {"1.dat": _judged(0.02), "2.dat": _judged(0.03), "3.dat": _judged(0.025)}
    triggers = {"1.dat": 0.0, "2.dat": 0.001, "3.dat": None}
    settings, notes = profile_trigger(beyond, triggers, limit_s=0.01)
    assert settings == {"Shift.trigger_time_s": 0.025} and len(notes) == 1
    # Never before the records' start.
    early = {name: _judged(-0.05) for name in ("1.dat", "2.dat", "3.dat")}
    assert profile_trigger(early, {}, limit_s=0.01)[0] == {"Shift.trigger_time_s": 0.0}


def test_the_profiles_trigger_reads_the_records_g1_kept() -> None:
    # 2.dat left out (its trigger 0.5 s off): the median of the two G1 kept, as the original read
    # its first G1.
    settled = Settled(
        exclusions=Exclusions(records=("2.dat",)),
        results={"1.dat": _judged(0.02), "2.dat": _judged(0.5), "3.dat": _judged(0.03)},
        usable_bands_hz={},
    )

    settings, _ = profile_trigger(kept_results(settled), {}, limit_s=0.01)

    assert settings == {"Shift.trigger_time_s": 0.025}


CONE = Cone(
    min_velocity_m_per_s=100.0,
    median_velocity_m_per_s=200.0,
    max_velocity_m_per_s=400.0,
    trace_count=50,
)


def test_a_cone_makes_five_mutes_from_the_least_cutting_to_the_most() -> None:
    candidates = mute_candidates(CONE, sampling_frequency_hz=1_000.0)

    assert list(candidates) == ["none", "standard", "wider", "cone", "tight"]
    assert candidates["none"] is None
    velocities = {
        name: (mute.min_velocity_m_per_s, mute.max_velocity_m_per_s)
        for name, mute in candidates.items()
        if mute is not None
    }
    assert velocities == {
        "standard": (80.0, 1_500.0),
        "wider": (44.4, 900.0),
        "cone": (66.7, 600.0),
        "tight": (133.3, 300.0),
    }
    standard = candidates["standard"]
    assert standard is not None
    assert standard.pulse_duration_s == 0.05 and standard.taper_sample_count == 10


def test_a_profile_without_a_cone_has_no_mute_but_the_standard() -> None:
    candidates = mute_candidates(None, sampling_frequency_hz=1_000.0)

    assert list(candidates) == ["none", "standard"]
    standard = candidates["standard"]
    assert standard is not None
    assert mute_settings(standard) == {
        "Mute.min_velocity_m_per_s": 80.0,
        "Mute.max_velocity_m_per_s": 1_500.0,
        "Mute.pulse_duration_s": 0.05,
        "Mute.taper_sample_count": 10,
    }

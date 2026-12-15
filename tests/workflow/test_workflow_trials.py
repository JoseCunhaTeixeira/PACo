"""The line's trials and the choices they make: the trial windows along the line, the window length
the most trial windows pass at (the shortest on a tie), the images' band within the records'
usable band, the line's trigger, the mute's candidates and the one kept, a passive line's segments
by its windows' span; one ladder on a stored SPECFEM2D line."""

from pathlib import Path

from sigpipe.applications.line.measuring import measured_reach_m, record_reports
from sigpipe.applications.line.processing import ProcessingMode
from sigpipe.applications.line.runner import preprocess_records
from sigpipe.objects.acquisition.profile import Profile, ProfileKind, Record
from sigpipe.objects.acquisition.window import Exclusions
from sigpipe.objects.coordinate import Coordinate
from sigpipe.objects.measures.report import Measure, number_text
from sigpipe.objects.records.cone import Cone
from sigpipe.pipelines.steps.dispersion import DispersionPhaseShift
from workflow_lines import WORKERS, Lines

from paco.presets import preset
from paco.workflow.gates import GateResult
from paco.workflow.judging import Settled, kept_results, settle_records
from paco.workflow.muting import (
    Candidate,
    MuteTrial,
    kept_mute,
    line_trigger,
    mute_candidates,
)
from paco.workflow.record import TriedLength
from paco.workflow.segments import sized_slicing
from paco.workflow.trials import cap_band, choose_length, kept_length, ladder, trial_indices


def test_trial_windows_reach_both_ends_of_the_line() -> None:
    assert trial_indices(100, 27)[0] == 0 and trial_indices(100, 27)[-1] == 99
    assert len(trial_indices(100, 27)) == 27
    assert trial_indices(10, 27) == list(range(10))
    assert trial_indices(0, 27) == []


def test_the_ladder_tries_the_lengths_shorter_than_the_line() -> None:
    assert ladder(24) == (5, 7, 9, 11, 13, 15, 17, 21)
    # A line of the shortest rung's receivers, or shorter: the whole line.
    assert ladder(5) == (5,)
    assert ladder(4) == (4,)


def _tried(count: int, passed: int, of: int = 27) -> TriedLength:
    return TriedLength(
        window_receiver_count=count,
        windows=tuple(f"xmid_{index}.00" for index in range(of)),
        passed=tuple(index < passed for index in range(of)),
    )


def test_the_length_most_trial_windows_pass_at_is_kept_the_shortest_on_a_tie() -> None:
    kept, tied = kept_length([_tried(5, 20), _tried(7, 22), _tried(9, 22), _tried(11, 15)])
    assert kept.window_receiver_count == 7 and tied
    kept, tied = kept_length([_tried(5, 27), _tried(7, 27), _tried(9, 27)])
    assert kept.window_receiver_count == 5 and tied
    # Shares, not counts: a longer length's line holds fewer trial windows.
    kept, tied = kept_length([_tried(5, 20), _tried(33, 10, of=11)])
    assert kept.window_receiver_count == 33 and not tied


def _band(min_hz: float, max_hz: float) -> DispersionPhaseShift:
    return DispersionPhaseShift(
        wave_type="rayleigh",
        min_frequency_hz=min_hz,
        max_frequency_hz=max_hz,
        min_velocity_m_per_s=1.0,
        max_velocity_m_per_s=1_000.0,
        velocity_count=1_000,
    )


def test_the_images_band_is_capped_at_the_records_usable_band_never_widened() -> None:
    usable = [(4.0, 35.0), (5.0, 40.0), (6.0, 45.0), None]
    settings, _ = cap_band(_band(0.0, 100.0), usable, nyquist_frequency_hz=500.0)
    assert settings == {
        "DispersionPhaseShift.max_frequency_hz": 40.0,
        "DispersionPhaseShift.min_frequency_hz": 5.0,
    }
    assert cap_band(_band(10.0, 30.0), usable, nyquist_frequency_hz=500.0)[0] == {}
    # A band the user gave stays, said.
    settings, notes = cap_band(
        _band(0.0, 100.0),
        usable,
        nyquist_frequency_hz=500.0,
        given=("DispersionPhaseShift.max_frequency_hz",),
    )
    assert settings == {"DispersionPhaseShift.min_frequency_hz": 5.0}
    assert any("kept as given" in note for note in notes)
    # The preset's band wholly under the usable band: the one case it is widened, to its top.
    settings, _ = cap_band(_band(0.0, 3.0), usable, nyquist_frequency_hz=500.0)
    assert settings["DispersionPhaseShift.max_frequency_hz"] == 40.0


def _judged(error_s: float) -> GateResult:
    measure = Measure(name="trigger_error_s", kind="number", value=error_s, passed=True, unit="s")
    return GateResult(gate="G1", unit="1.dat", verdict="pass", measures=(measure,))


def test_the_lines_trigger_moves_only_beyond_10_ms() -> None:
    within = {name: _judged(0.005) for name in ("1.dat", "2.dat", "3.dat")}
    assert line_trigger(within, {}, limit_s=0.01) == ({}, ())

    beyond = {"1.dat": _judged(0.02), "2.dat": _judged(0.03), "3.dat": _judged(0.025)}
    triggers = {"1.dat": 0.0, "2.dat": 0.001, "3.dat": None}
    settings, notes = line_trigger(beyond, triggers, limit_s=0.01)
    assert settings == {"Shift.trigger_time_s": 0.025} and len(notes) == 1
    # Never before the records' start.
    early = {name: _judged(-0.05) for name in ("1.dat", "2.dat", "3.dat")}
    assert line_trigger(early, {}, limit_s=0.01)[0] == {"Shift.trigger_time_s": 0.0}


def test_the_lines_trigger_reads_the_records_g1_kept() -> None:
    # 2.dat left out (its trigger 0.5 s off): the median of the two G1 kept, as the original read
    # its first G1.
    settled = Settled(
        exclusions=Exclusions(records=("2.dat",)),
        results={"1.dat": _judged(0.02), "2.dat": _judged(0.5), "3.dat": _judged(0.03)},
        usable_bands_hz={},
    )

    settings, _ = line_trigger(kept_results(settled), {}, limit_s=0.01)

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


def test_the_mute_most_trial_windows_pass_with_is_kept_the_tightest_on_a_tie() -> None:
    candidates = mute_candidates(CONE, sampling_frequency_hz=1_000.0)
    passes: dict[Candidate, int] = {
        "none": 10,
        "standard": 12,
        "wider": 12,
        "cone": 12,
        "tight": 11,
    }
    trials = [
        MuteTrial(
            candidate=name,
            mute=candidates[name],
            verdicts=("pass",) * count,
            passed_count=count,
        )
        for name, count in passes.items()
    ]

    assert kept_mute(trials).candidate == "cone"


def test_a_passive_lines_segments_take_the_slowest_wave_ten_crossings_of_its_windows() -> None:
    receivers = tuple(Coordinate(x_m=1.5 * index, y_m=0.0, z_m=0.0) for index in range(24))
    record = Record(
        name="1.dat",
        trace_count=24,
        sampling_frequency_hz=500.0,
        duration_s=120.0,
        source=None,
        trigger_time_s=None,
    )
    profile = Profile(
        name="passive",
        kind=ProfileKind.PASSIVE,
        records=(record,),
        receivers=receivers,
        trace_indices=tuple(range(24)),
    )

    # 10 crossings of 12 spacings of 1.5 m at 80 m/s.
    assert sized_slicing(13, profile) == {
        "SliceSegments.segment_duration_s": 2.25,
        "SliceSegments.segment_step_s": 2.25,
    }


def test_one_ladder_on_a_stored_line(lines: Lines, tmp_path: Path) -> None:
    _, profile, folder = lines["active"]
    processing = preset(ProcessingMode.ACTIVE)
    records = preprocess_records(processing, profile, folder, tmp_path, WORKERS)

    choice = choose_length(processing, profile, records, tmp_path, WORKERS)

    assert choice.window_receiver_count in ladder(len(profile.receivers))
    assert [tried.window_receiver_count for tried in choice.tried] == list(
        ladder(len(profile.receivers))
    )
    assert all(tried.windows for tried in choice.tried)
    assert choice.choice.setting == "windowing.receiver_count"
    assert (tmp_path / "trials" / f"{choice.window_receiver_count}").is_dir()


def test_g1_measures_each_record_within_the_lines_reach(lines: Lines, tmp_path: Path) -> None:
    # Records processed as a part of the line (a trial's, the line loop's) were measured within
    # the reach of those processed with them (here: none, every trace's SNR holding): G1
    # measures each again within the line's, short of the first record's farthest receiver.
    _, profile, folder = lines["active"]
    processing = preset(ProcessingMode.ACTIVE)
    records = preprocess_records(processing, profile, folder, tmp_path, WORKERS)
    assert measured_reach_m(record_reports(tmp_path, records)) is None
    first = profile.records[0]
    assert first.source is not None
    offsets_m = sorted(abs(one.x_m - first.source.x_m) for one in profile.receivers)
    reach_m = round(offsets_m[len(offsets_m) // 2], 2)

    settled = settle_records(tmp_path, processing, profile, records, reach_m=reach_m)

    snr = next(one for one in settled.results[first.name].measures if one.name == "snr_db")
    assert snr.over is not None
    assert f"within {number_text(reach_m)} m of the source" in snr.over

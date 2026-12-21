"""The yardstick of step 1 (paco.synthetic.yardstick) on the stored profiles: each length's error at
the xmids every length holds, the best single length, the best shot range and stacking at each
xmid, and code's choices scored against them. The profiles are the stored ones as `modeled_profiles`
copies them, with their truths."""

import math
import shutil
from pathlib import Path

import numpy as np
import pytest
from sigpipe.applications.profile.folder import XMID_MARGIN_M
from sigpipe.applications.profile.modeling import read_profile_files
from sigpipe.applications.profile.processing import ProcessingMode, ProfileProcessing
from sigpipe.objects.acquisition.window import Window
from sigpipe.pipelines.steps.dispersion import DispersionPhaseShift
from stored_profiles import short_profile

from paco.presets import preset
from paco.synthetic import scoring
from paco.synthetic import yardstick as yardstick_module
from paco.synthetic.images import WindowImage
from paco.synthetic.yardstick import CodeScore, ProfileYardstick, code_score, summary, yardstick


def measured(folder: Path) -> ProfileYardstick:
    return yardstick(folder, sample=2)


def test_the_best_length_is_the_least_mean_error(modeled_profiles: dict[str, Path]) -> None:
    stick = measured(modeled_profiles["active"])
    assert stick.window_receiver_counts == (5, 7, 9, 11)  # up to half the profile's 24 receivers
    means = {count: float(np.mean(errors)) for count, errors in stick.errors.items()}
    assert stick.best_window_receiver_count == min(means, key=lambda count: (means[count], count))
    assert all(len(errors) == len(stick.xmids_m) for errors in stick.errors.values())
    assert stick.sampled == 2
    assert scoring.length_ratio(means, stick.best_window_receiver_count) == 1.0
    # Each xmid's best range at the best length, with PAC's stacking and with the other one.
    for stacking in ("linear", "root"):
        assert len(stick.ranges[stacking]) == len(stick.xmids_m)
        assert all(0.0 <= choice.error <= 1.0 for choice in stick.ranges[stacking])


def test_a_short_profile_takes_only_the_lengths_it_has(
    modeled_profiles: dict[str, Path], tmp_path: Path
) -> None:
    short_profile(modeled_profiles["active"], tmp_path / "short", 16)
    assert measured(tmp_path / "short").window_receiver_counts == (5, 7)


def test_a_profile_modeled_again_in_its_folder_is_read_anew(
    modeled_profiles: dict[str, Path], tmp_path: Path
) -> None:
    folder = tmp_path / "profile"
    short_profile(modeled_profiles["active"], folder, 16)
    assert measured(folder).window_receiver_counts == (5, 7)
    shutil.rmtree(folder)
    short_profile(modeled_profiles["active"], folder, 20)

    assert measured(folder).window_receiver_counts == (5, 7, 9)


def test_a_preset_imaging_no_window_is_refused(
    modeled_profiles: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    active = preset(ProcessingMode.ACTIVE)
    steps = tuple(
        step for step in active.windows.steps if not isinstance(step, DispersionPhaseShift)
    )
    imaging_nothing = active.replace(windows=active.windows.replace(steps=steps))

    def preset_imaging_nothing(mode: ProcessingMode) -> ProfileProcessing:
        del mode
        return imaging_nothing

    monkeypatch.setattr(yardstick_module, "preset", preset_imaging_nothing)

    with pytest.raises(ValueError, match="The active preset images no window"):
        yardstick(modeled_profiles["active"])


def test_code_s_range_leaves_the_farthest_shot_unbound_where_the_wave_never_fades(
    modeled_profiles: dict[str, Path],
) -> None:
    # Code's range as the workflow sets it (paco.synthetic.windows.window_range): the stored
    # profile's wave carries throughout it (no reach), so a window's own traces never fade and no
    # farthest shot is cut; its nearest is the window's.
    stick = measured(modeled_profiles["active"])
    score = code_score(modeled_profiles["active"], stick, modeled_profiles["active_clean"])
    assert stick.reach_m is None and len(score.ranges_m) == len(stick.xmids_m)
    assert all(near_m is not None and far_m is None for near_m, far_m in score.ranges_m)


def test_code_is_scored_against_the_best(modeled_profiles: dict[str, Path]) -> None:
    stick = measured(modeled_profiles["active"])
    score = code_score(modeled_profiles["active"], stick, modeled_profiles["active_clean"])
    assert score.window_receiver_count in stick.window_receiver_counts
    assert score.length_ratio >= 1.0
    assert len(score.range_ratios) == len(stick.xmids_m)
    assert all(ratio >= 1.0 or np.isnan(ratio) for ratio in score.range_ratios)


def test_the_clean_twin_is_scored_too(modeled_profiles: dict[str, Path]) -> None:
    twin = measured(modeled_profiles["active_clean"])
    profile = measured(modeled_profiles["active"])
    assert twin.window_receiver_counts == profile.window_receiver_counts
    assert twin.xmids_m == pytest.approx(profile.xmids_m, abs=XMID_MARGIN_M)  # the same windows


def test_code_reads_images_as_the_workflow_makes_them(modeled_profiles: dict[str, Path]) -> None:
    # PAC's grid (the preset's band to the records' Nyquist, its velocities), not the harness's.
    stick = measured(modeled_profiles["active"])
    sampling_frequency_hz = read_profile_files(modeled_profiles["active"])[
        0
    ].record.sampling_frequency_hz
    assert set(stick.code_readings) == set(stick.window_receiver_counts)
    for readings in stick.code_readings.values():
        assert len(readings) == len(stick.xmids_m)
        for reading in readings:
            assert reading.frequencies_hz.min() == 0.0
            assert reading.frequencies_hz.max() <= min(100.0, sampling_frequency_hz / 2)


def test_the_choices_are_scored_on_another_noise_draw(modeled_profiles: dict[str, Path]) -> None:
    # The clean twin stands for the profile's other draw: the same profile with other noise.
    stick = measured(modeled_profiles["active"])
    score = code_score(modeled_profiles["active"], stick, modeled_profiles["active_clean"])
    assert all(0.0 <= e <= 1.0 for e in score.heldout_length_errors)
    assert len(score.heldout_range_errors) == len(stick.xmids_m)
    assert all(0.0 <= e <= 1.0 for pair in score.heldout_range_errors for e in pair)
    # A clean twin draws nothing: its other draw is itself, scored alike.
    twin = modeled_profiles["active_clean"]
    twin_score = code_score(twin, measured(twin), twin)
    assert twin_score.heldout_range_errors == twin_score.range_errors
    assert twin_score.heldout_length_errors == twin_score.length_errors


def test_the_xmids_compared_find_their_windows_through_float_noise(
    modeled_profiles: dict[str, Path],
) -> None:
    # Each xmid a float step off, as another sum makes it: the same windows, scored alike (exact:
    # the same computations). Half a spacing off (1 m), no window is there.
    profile = modeled_profiles["active"]
    stick = measured(profile)
    noisy = stick.replace(xmids_m=tuple(math.nextafter(x_m, math.inf) for x_m in stick.xmids_m))
    shifted = stick.replace(xmids_m=tuple(x_m + 1.0 for x_m in stick.xmids_m))

    assert code_score(profile, noisy, profile) == code_score(profile, stick, profile)
    with pytest.raises(ValueError, match="no window of"):
        code_score(profile, shifted, profile)


def test_an_error_equal_to_the_bests_to_float_rounding_is_within_it() -> None:
    # Code's error 0.1 + 0.2 (0.30000000000000004), the best's 0.3: as good as the best.
    errors = (0.1 + 0.2, 0.3)
    score = CodeScore(
        window_receiver_count=9,
        length_ratio=1.0,
        range_ratios=[1.0],
        length_errors=errors,
        range_errors=[errors],
        heldout_length_errors=errors,
        heldout_range_errors=[errors],
        ranges_m=[(None, None)],
    )

    assert summary([score], within=1.0) == {"profiles_within": 1.0, "xmids_within": 1.0}


def test_the_records_error_scores_passive_active_windows_on_their_correlations(
    modeled_profiles: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    # Each window imaged through its shots' correlations, the shots one to two window lengths
    # from its middle where it has some there, as the workflow keeps them (passive_active_range).
    imaged: list[tuple[float | None, float | None, bool]] = []
    image = yardstick_module.window_image

    def recorded(*arguments: object, **keywords: object) -> WindowImage | None:
        window = arguments[2]
        assert isinstance(window, Window) and isinstance(keywords["passive_active"], bool)
        imaged.append((window.min_distance_m, window.max_distance_m, keywords["passive_active"]))
        return image(*arguments, **keywords)  # pyright: ignore[reportArgumentType]

    monkeypatch.setattr(yardstick_module, "window_image", recorded)
    steps = preset(ProcessingMode.PASSIVE_ACTIVE).records

    error = yardstick_module.records_error(
        modeled_profiles["active"], lambda _: steps, passive_active=True
    )

    assert 0.0 <= error <= 1.0
    assert imaged
    assert all(passive_active for _, _, passive_active in imaged)
    ranged = [(low_m, high_m) for low_m, high_m, _ in imaged if low_m is not None]
    assert ranged
    assert all(high_m == pytest.approx(2 * low_m) for low_m, high_m in ranged)

"""A line's windows: its length, every length of the ladder up to half the line imaged and read,
the one read clean at the most xmids kept; each window's own shot range."""

from pathlib import Path

import numpy as np
import pytest
from sigpipe.algorithms.presets import make_preset, resolve_preset
from sigpipe.algorithms.windowing import build_windows
from sigpipe.base.profile import ProcessingMode, Profile
from sigpipe.base.workspace import Folders
from sigpipe.dataio.run import RunError
from sigpipe.runs.processing import preprocess_records, window_folder
from synthlines.lines import Line
from workflow_lines import RECEIVERS, WORKERS, run_folder

from paco.qc.reading import RidgeReading
from paco.qc.windows import ladder
from paco.workflow.windows import (
    LADDER,
    line_length,
    line_reach,
    own_ranges,
    record_snrs,
)

Lines = dict[str, tuple[Line, Profile, Folders]]


class _Chosen:
    """A line's run up to its length: its profile, preset, records, length and readings."""

    def __init__(self, lines: Lines, mode: str, tmp_path: Path) -> None:
        _, self.profile, _ = lines[mode]
        self.folder = run_folder(tmp_path)
        self.preset = resolve_preset(make_preset(mode, None), self.profile)
        self.records = preprocess_records(self.preset, self.profile, self.folder, WORKERS)
        self.length, self.readings = line_length(
            self.profile, self.preset, self.records, self.folder, WORKERS
        )


@pytest.mark.parametrize("mode", ["active", "passive-active", "passive"])
def test_the_line_takes_the_length_read_clean_most(lines: Lines, mode: str, tmp_path: Path) -> None:
    run = _Chosen(lines, mode, tmp_path)
    chosen = run.length
    assert chosen.length in ladder(LADDER, RECEIVERS)
    assert chosen.choice.setting == "masw.length" and chosen.choice.value == str(chosen.length)
    assert "read clean" in chosen.choice.why
    assert set(run.readings) == {window.xmid for window in chosen.windows}
    assert all((run.folder / "trials" / f"{n}").is_dir() for n in ladder(LADDER, RECEIVERS))


def test_a_line_no_length_fits_is_refused(lines: Lines, tmp_path: Path) -> None:
    _, profile, _ = lines["active"]
    folder = run_folder(tmp_path)
    preset = resolve_preset(make_preset("active", None), profile)
    records = preprocess_records(preset, profile, folder, WORKERS)
    with pytest.raises(RunError, match="No window length"):
        line_length(profile, preset, records, folder, WORKERS, lengths=(47,))


def test_active_windows_take_their_own_shot_ranges(lines: Lines, tmp_path: Path) -> None:
    run = _Chosen(lines, "active", tmp_path)
    snrs = record_snrs(run.profile, run.preset, run.records)
    assert set(snrs) == {record.name for record in run.records}
    failed = (run.records[0].replace(status="failed"), *run.records[1:])
    assert run.records[0].name not in record_snrs(run.profile, run.preset, failed)
    ranged, choices = own_ranges(
        run.length.windows, run.profile, ProcessingMode.ACTIVE, run.readings, snrs,
        line_reach(run.profile, snrs),
    )  # fmt: skip
    assert [window.xmid for window in ranged] == [window.xmid for window in run.length.windows]
    assert all(window.selected_files for window in ranged)
    for window in ranged:
        made = {choice.setting: choice for choice in choices[window_folder(window.xmid)]}
        assert set(made) == {"masw.distance_min", "masw.distance_max"}
        for name, bound in (("min", window.distance_min), ("max", window.distance_max)):
            assert made[f"masw.distance_{name}"].value == (
                "none" if bound is None else f"{bound:g}"
            )
    assert any(window.distance_min is not None for window in ranged)


def test_passive_active_windows_take_shots_one_to_two_lengths_away(
    lines: Lines, tmp_path: Path
) -> None:
    run = _Chosen(lines, "passive-active", tmp_path)
    ranged, choices = own_ranges(
        run.length.windows, run.profile, ProcessingMode.PASSIVE_ACTIVE, run.readings, {}, None
    )
    for window in ranged:
        why = choices[window_folder(window.xmid)][0].why
        if window.distance_min is None:  # no shot one to two lengths away: the line's bounds
            assert "leaves it no shot" in why
            continue
        x = [run.profile.receivers[i].x for i in window.receiver_indices]
        span = max(x) - min(x)
        assert (window.distance_min, window.distance_max) == pytest.approx((span, 2 * span))
        assert "one to two window lengths" in why
    assert any(window.distance_min is not None for window in ranged)


def test_passive_windows_keep_their_records(lines: Lines, tmp_path: Path) -> None:
    run = _Chosen(lines, "passive", tmp_path)
    ranged, choices = own_ranges(
        run.length.windows, run.profile, ProcessingMode.PASSIVE, run.readings, {}, None
    )
    assert ranged == list(run.length.windows) and choices == {}


def test_a_range_leaving_no_shot_keeps_the_window(lines: Lines) -> None:
    _, profile, _ = lines["active"]
    window = build_windows(profile, resolve_preset(make_preset("active", None), profile).masw)[0]
    # Its longest wavelength 2 km: its nearest shot 1 km away, past the line's end.
    far_off = RidgeReading(
        np.array([5.0, 10.0]), np.array([10_000.0, 10_000.0]), 1.0, 0, True, True
    )
    ranged, choices = own_ranges(
        [window], profile, ProcessingMode.ACTIVE, {window.xmid: far_off}, {}, None
    )
    assert ranged == [window]
    made = choices[window_folder(window.xmid)]
    assert [choice.value for choice in made] == ["none", "none"]
    assert all("leaves it no shot" in choice.why for choice in made)

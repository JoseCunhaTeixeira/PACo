"""The windows of the test profiles against the ones PAC's own build_windows gives; their own
tests, on synthetic lines, are sigpipe's (sigpipe.algorithms.acquisition.windowing)."""

import json
import logging
from pathlib import Path
from typing import TypedDict

import pytest
from sigpipe.algorithms.acquisition.windowing import build_windows
from sigpipe.io.profile_folder import read_profile
from sigpipe.objects.acquisition.window import Window, Windowing


# Format of tests/snapshots/pac_windows.json: the windows PAC's own build_windows gives for the
# test lines (masw.adapters.windows, PAC's until it took sigpipe's). "generated_with" in the file
# records the PAC and sigpipe commits used. The cases' distances suit test_active_profile's shots,
# 24 m apart: some windows keep a shot on each side, some none, and the narrowest band puts shots
# at exactly min_distance_m and max_distance_m, which leave them out.
class WindowReference(TypedDict):
    xmid_m: float
    files: list[str]
    receivers: list[int]
    sources: list[list[float]]


class CaseReference(TypedDict):
    profile: str
    params: dict[str, float]
    windows: list[WindowReference]


REFERENCE_CASES: list[CaseReference] = json.loads(
    (Path(__file__).parent / "snapshots" / "pac_windows.json").read_text(encoding="utf-8")
)["cases"]


def _case_id(case: CaseReference) -> str:
    p = case["params"]
    return (
        f"{case['profile']}-L{p['receiver_count']:g}-S{p['receiver_step']:g}"
        f"-D{p['min_distance_m']:g}-{p['max_distance_m']:g}"
    )


def _describe(window: Window) -> WindowReference:
    return {
        "xmid_m": window.xmid_m,
        "files": list(window.records),
        "receivers": [window.receiver_indices[0], window.receiver_indices[-1] + 1],
        "sources": [[a.source.x_m, a.source.z_m] for a in window.acquisitions],
    }


# ---------------------------------------------------------------- parity with PAC


@pytest.mark.parametrize("case", REFERENCE_CASES, ids=_case_id)
def test_windows_match_pac(test_records_dir: Path, case: CaseReference) -> None:
    profile = read_profile(test_records_dir / case["profile"])
    windows = build_windows(profile, Windowing.model_validate(case["params"]))

    assert len(windows) == len(case["windows"])
    for window, expected in zip(windows, case["windows"], strict=True):
        actual = _describe(window)
        assert actual["xmid_m"] == pytest.approx(expected["xmid_m"], abs=1e-9)
        assert {**actual, "xmid_m": 0.0} == {**expected, "xmid_m": 0.0}
        assert window.receiver_indices == tuple(range(*expected["receivers"]))


def test_reference_covers_skipped_windows() -> None:
    # Guards the reference itself: at least one case must drop windows for lack of valid shots.
    def n_windows(case: CaseReference) -> int:
        p = case["params"]
        return int((96 - p["receiver_count"]) // p["receiver_step"] + 1)

    assert any(len(case["windows"]) < n_windows(case) for case in REFERENCE_CASES)


# ---------------------------------------------------------------- behaviour


def test_passive_windows_use_the_first_receiver_as_source(test_records_dir: Path) -> None:
    profile = read_profile(test_records_dir / "test_passive_profile")
    params = Windowing(receiver_count=24, receiver_step=24, min_distance_m=0, max_distance_m=1)

    for window in build_windows(profile, params):
        assert len(window.records) == 2
        assert all(a.source == a.receivers[0] for a in window.acquisitions)


def test_windows_without_valid_shots_are_skipped_with_a_warning(
    test_records_dir: Path, caplog: pytest.LogCaptureFixture
) -> None:
    profile = read_profile(test_records_dir / "test_active_profile")
    params = Windowing(receiver_count=24, receiver_step=6, min_distance_m=0.5, max_distance_m=20)

    with caplog.at_level(logging.WARNING, logger="paco.windows"):
        windows = build_windows(profile, params)

    assert len(windows) == 4
    assert sum("No valid shots" in message for message in caplog.messages) == 13 - 4


def test_receiver_count_longer_than_the_line_is_rejected(test_records_dir: Path) -> None:
    profile = read_profile(test_records_dir / "test_active_profile")
    params = Windowing(receiver_count=97, receiver_step=1, min_distance_m=0, max_distance_m=100)

    with pytest.raises(ValueError, match=r"receiver_count \(97\) exceeds the 96 receivers"):
        build_windows(profile, params)

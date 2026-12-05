"""The line's window length: every length of the ladder up to half the line imaged and read, the
one read clean at the most xmids kept, with its reason."""

from pathlib import Path

import pytest
from sigpipe.algorithms.presets import make_preset, resolve_preset
from sigpipe.base.profile import Profile
from sigpipe.base.workspace import Folders
from sigpipe.dataio.run import RunError
from sigpipe.runs.processing import preprocess_records
from synthlines.lines import Line
from workflow_lines import RECEIVERS, WORKERS, run_folder

from paco.qc.windows import ladder
from paco.workflow.windows import LADDER, line_length

Lines = dict[str, tuple[Line, Profile, Folders]]


@pytest.mark.parametrize("mode", ["active", "passive-active", "passive"])
def test_the_line_takes_the_length_read_clean_most(lines: Lines, mode: str, tmp_path: Path) -> None:
    _, profile, _ = lines[mode]
    folder = run_folder(tmp_path)
    preset = resolve_preset(make_preset(mode, None), profile)
    records = preprocess_records(preset, profile, folder, WORKERS)
    chosen, readings = line_length(profile, preset, records, folder, WORKERS)
    assert chosen.length in ladder(LADDER, RECEIVERS)
    assert chosen.choice.setting == "masw.length" and chosen.choice.value == str(chosen.length)
    assert "read clean" in chosen.choice.why
    assert set(readings) == {window.xmid for window in chosen.windows}
    assert all((folder / "trials" / f"{length}").is_dir() for length in ladder(LADDER, RECEIVERS))


def test_a_line_no_length_fits_is_refused(lines: Lines, tmp_path: Path) -> None:
    _, profile, _ = lines["active"]
    folder = run_folder(tmp_path)
    preset = resolve_preset(make_preset("active", None), profile)
    records = preprocess_records(preset, profile, folder, WORKERS)
    with pytest.raises(RunError, match="No window length"):
        line_length(profile, preset, records, folder, WORKERS, lengths=(47,))

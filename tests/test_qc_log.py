"""The QC log only grows: forgetting a window's stage sets its files aside (sigpipe's `forget`)
and appends a reset, past which the log's readers leave the stage's older lines."""

import json
from pathlib import Path

from sigpipe.dataio.run.history import ATTEMPTS_FOLDER

from paco.qc.log import LOG_FILE, LOG_VERSION, forget, log_entries


def _run(tmp_path: Path) -> Path:
    """A run whose window xmid_5.00 was picked, inverted twice (the first attempt archived) and
    given a soil column, as the assistant leaves one; and a neighbour, xmid_6.50, inverted."""
    run = tmp_path / "run"
    (run / "xmid_6.50").mkdir(parents=True)
    archive = run / "xmid_5.00" / ATTEMPTS_FOLDER / "1_inversion"
    archive.mkdir(parents=True)
    (archive / "SeismicInversion_Samples_0000.npz").write_text("first models", encoding="utf-8")
    lines = [
        {"unit": "xmid_5.00", "stage": "picking", "attempt": 1},
        {"unit": "xmid_5.00", "stage": "inversion", "attempt": 1},
        {"unit": "xmid_5.00", "stage": "inversion", "attempt": 2},
        {"unit": "xmid_5.00", "stage": "inversion", "attempt": 2, "results": {"G5": "pass"}},
        {"unit": "xmid_5.00", "stage": "petro_inversion", "attempt": 1},
        {"unit": "xmid_6.50", "stage": "inversion", "attempt": 1},
    ]
    (run / LOG_FILE).write_text("".join(json.dumps(line) + "\n" for line in lines), "utf-8")
    return run


def _logged(run: Path) -> list[tuple[str, str, int]]:
    """The attempts the log says now."""
    return [
        (entry["unit"], entry["stage"], entry["attempt"])
        for entry in log_entries(run)
        if "attempt" in entry
    ]


def test_a_stage_forgotten_leaves_its_lines_behind_a_reset(tmp_path: Path) -> None:
    run = _run(tmp_path)
    before = (run / LOG_FILE).read_text(encoding="utf-8")

    forget(run, "xmid_5.00", "inversion", results=False, actor="agent")

    # Its archived attempt set aside, and its lines read no more; the others' kept.
    assert not (run / "xmid_5.00" / ATTEMPTS_FOLDER).exists()
    assert _logged(run) == [
        ("xmid_5.00", "picking", 1),
        ("xmid_5.00", "petro_inversion", 1),
        ("xmid_6.50", "inversion", 1),
    ]
    # The log only grew: a reset after its lines.
    log = (run / LOG_FILE).read_text(encoding="utf-8")
    assert log.startswith(before)
    reset = json.loads(log.removeprefix(before))
    assert {key: reset[key] for key in ("event", "version", "unit", "stages", "actor")} == {
        "event": "reset",
        "version": LOG_VERSION,
        "unit": "xmid_5.00",
        "stages": ["inversion"],
        "actor": "agent",
    }


def test_picks_changed_by_hand_forget_every_stage_made_of_them(tmp_path: Path) -> None:
    run = _run(tmp_path)

    forget(run, "xmid_5.00", "picking", results=False)

    assert _logged(run) == [("xmid_6.50", "inversion", 1)]
    assert json.loads((run / LOG_FILE).read_text(encoding="utf-8").splitlines()[-1])["stages"] == [
        "picking",
        "inversion",
        "petro_inversion",
    ]


def test_the_log_says_what_came_after_each_reset(tmp_path: Path) -> None:
    run = _run(tmp_path)
    forget(run, "xmid_5.00", "inversion", results=False)
    with (run / LOG_FILE).open("a", encoding="utf-8") as log:
        log.write(json.dumps({"unit": "xmid_5.00", "stage": "inversion", "attempt": 1}) + "\n")
        log.write('{"unit": "xmid_5.00", "stage": "inv')  # the last line, while written

    # The attempt logged after the reset is the window's inversion now.
    assert _logged(run) == [
        ("xmid_5.00", "picking", 1),
        ("xmid_5.00", "petro_inversion", 1),
        ("xmid_6.50", "inversion", 1),
        ("xmid_5.00", "inversion", 1),
    ]
    # Another kind of line is read as it is.
    with (run / LOG_FILE).open("a", encoding="utf-8") as log:
        log.write("\n" + json.dumps({"event": "given", "family": "picking"}) + "\n")
    assert log_entries(run)[-1] == {"event": "given", "family": "picking"}


def test_a_run_without_a_log_is_given_none(tmp_path: Path) -> None:
    run = _run(tmp_path)
    (run / LOG_FILE).unlink()

    forget(run, "xmid_5.00", "inversion", results=False)

    assert not (run / LOG_FILE).exists()
    assert not (run / "xmid_5.00" / ATTEMPTS_FOLDER).exists()

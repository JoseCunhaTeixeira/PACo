"""The server's settings (paco.settings): the workers a run takes unless PACO_WORKERS says, as many
as the machine's cores less one and its memory allow."""

from pathlib import Path

import pytest
from pydantic import ValidationError

from paco import settings
from paco.settings import WORKER_MEMORY_BYTES, Settings, default_workers, memory_workers

GIGABYTE = 1_000_000_000


@pytest.mark.parametrize(("cores", "workers"), [(12, 11), (2, 1), (1, 1), (None, 1)])
def test_workers_default_to_the_cores_less_one(
    cores: int | None, workers: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(settings, "core_count", lambda: cores)
    monkeypatch.setattr(settings, "memory_bytes", lambda: 64 * GIGABYTE)

    assert default_workers() == workers
    assert Settings().workers == workers


def test_workers_are_as_many_as_half_the_memory_holds(monkeypatch: pytest.MonkeyPatch) -> None:
    # 16 cores and 8 GB: 4 workers of a gigabyte in half of it.
    monkeypatch.setattr(settings, "core_count", lambda: 16)
    monkeypatch.setattr(settings, "memory_bytes", lambda: 8 * GIGABYTE)
    assert WORKER_MEMORY_BYTES == GIGABYTE
    assert default_workers() == 4
    # Less than a worker's memory in half of it: one worker still.
    monkeypatch.setattr(settings, "memory_bytes", lambda: GIGABYTE)
    assert default_workers() == 1
    # Memory not known: the cores alone.
    monkeypatch.setattr(settings, "memory_bytes", lambda: None)
    assert default_workers() == 15


def test_the_memory_holds_the_workers_half_of_it_holds(monkeypatch: pytest.MonkeyPatch) -> None:
    # 8 GB: 4 workers of a gigabyte in half of it, PAC's caution over them.
    monkeypatch.setattr(settings, "memory_bytes", lambda: 8 * GIGABYTE)
    assert memory_workers() == 4
    # Less than a worker's memory in half of it: one still, as a run takes.
    monkeypatch.setattr(settings, "memory_bytes", lambda: GIGABYTE)
    assert memory_workers() == 1
    monkeypatch.setattr(settings, "memory_bytes", lambda: None)
    assert memory_workers() is None


def test_paco_workers_sets_the_workers(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "core_count", lambda: 12)
    monkeypatch.setenv("PACO_WORKERS", "3")

    assert Settings().workers == 3


def test_an_empty_paco_workers_is_the_rule(monkeypatch: pytest.MonkeyPatch) -> None:
    # Empty, as PAC keeps it where its popup chose PACo's rule: the rule, over a .env's count too.
    monkeypatch.setattr(settings, "core_count", lambda: 12)
    monkeypatch.setattr(settings, "memory_bytes", lambda: 64 * GIGABYTE)
    monkeypatch.setenv("PACO_WORKERS", "")

    assert Settings().workers == 11


def test_the_memory_is_this_machine_s_or_its_container_s() -> None:
    known = settings.memory_bytes()

    assert known is None or known > 0


def test_a_choices_file_that_is_not_there_is_refused_as_the_settings_load(tmp_path: Path) -> None:
    # PAC writes its choices before it names them: a file missing is a mistake, said as the
    # server starts, not as a bare error at a tool's call.
    with pytest.raises(ValidationError, match="assistant_choices_file"):
        Settings(assistant_choices_file=tmp_path / "missing.yaml")

"""The server's settings, read from environment variables prefixed with ``PACO_`` or from a
``.env`` file."""

import math
import os
from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

# The memory a worker may take, bytes: twice what an inversion's worker took at most, measured on
# ge_active_p1 with 11 workers (about 450 MB each, 2026-12-15).
WORKER_MEMORY_BYTES = 1_000_000_000
# This process's cgroup (v2) and where cgroups are, on Linux: a container's or a service's
# limits on its cores and memory.
CGROUP_FILE = Path("/proc/self/cgroup")
CGROUPS_FOLDER = Path("/sys/fs/cgroup")


def _cgroup_value(name: str) -> str | None:
    """This process's own cgroup's file `name` (cpu.max, memory.max), as text; None where there is
    none (no cgroup v2: macOS, Windows, an older Linux)."""
    try:
        path = next(
            line.removeprefix("0::")
            for line in CGROUP_FILE.read_text().splitlines()
            if line.startswith("0::")
        )
        return (CGROUPS_FOLDER / path.lstrip("/") / name).read_text().strip()
    except OSError, StopIteration:
        return None


def core_count() -> int | None:
    """The cores this process may use: those it may run on, fewer where its cgroup's quota allows
    fewer (a container started with --cpus); None where not known."""
    cores = os.process_cpu_count()
    quota, _, period = (_cgroup_value("cpu.max") or "max").partition(" ")
    # None on macOS and Windows, where typeshed says it may be.
    if quota != "max" and cores is not None:  # pyright: ignore[reportUnnecessaryComparison]
        cores = min(cores, max(1, math.ceil(int(quota) / int(period))))
    return cores


def memory_bytes() -> int | None:
    """The memory this process may use, bytes: the machine's physical memory, or its cgroup's
    limit where lower (a container started with --memory); None where neither is known."""
    try:
        physical: int | None = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except AttributeError, ValueError, OSError:  # no sysconf (Windows), or not this name
        physical = None
    limit = _cgroup_value("memory.max")
    known = [one for one in (physical, None if limit in (None, "max") else int(limit)) if one]
    return min(known) if known else None


def memory_workers() -> int | None:
    """The workers half the memory holds at WORKER_MEMORY_BYTES each (memory_bytes), at least one;
    None where the memory is not known."""
    memory = memory_bytes()
    return None if memory is None else max(1, memory // 2 // WORKER_MEMORY_BYTES)


def default_workers() -> int:
    """The worker processes a run takes unless PACO_WORKERS says: the cores less one (core_count),
    no more than the memory holds (memory_workers), at least one."""
    workers = (core_count() or 1) - 1
    memory = memory_workers()
    if memory is not None:
        workers = min(workers, memory)
    return max(1, workers)


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="PACO_",
        env_file=".env",
        # .env also holds the chat's PACO_LLM_* settings (paco.llm), which are not the server's.
        extra="ignore",
        frozen=True,
    )

    # PAC's folders, laid out as PAC lays them (PAC sets them to its own): the field profiles, a
    # folder each, which PACo only reads; the Modeling app's drawings, each holding the records
    # made from it in its records folder (a synthetic profile); the runs (<profile>/<run_id>);
    # the Silex models a site imported, a folder each, beside those sigpipe bundles. /data in
    # PACo's image.
    records_dir: Path = Path("/data/records")
    modeling_dir: Path = Path("/data/modeling")
    processing_dir: Path = Path("/data/processing")
    silex_models_dir: Path = Path("/data/silex_models")
    # PAC's user guide, a `## ` section a page of PAC (paco.guide), which the chat reads; PAC sets
    # it to its own. None: no guide (PACo's own image).
    guide_file: Path | None = None
    # A file of the assistant's choices (paco/assistant/choices.yaml's keys), each it gives in
    # place of PACo's; PAC sets it to its own. None: PACo's alone.
    assistant_choices_file: Path | None = None
    # The worker processes a job takes, its windows computed in parallel (default_workers).
    workers: int = Field(default_factory=default_workers, ge=1)

    # Where the MCP server listens (paco-server). 127.0.0.1 keeps it on this machine; in a
    # container it listens on 0.0.0.0, and the container's port is published on 127.0.0.1 only.
    host: str = "127.0.0.1"
    # 8002: PAC's backend listens on 8000, a model's vLLM server on 8001 (the README's).
    port: int = Field(default=8_002, ge=1, le=65_535)
    # Host headers the server accepts, e.g. ["paco-server:*", "localhost:*"]: protection against
    # DNS rebinding, which the SDK only turns on by itself when the host is 127.0.0.1.
    allowed_hosts: tuple[str, ...] = ()


@lru_cache
def get_settings() -> Settings:
    return Settings()

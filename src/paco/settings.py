"""The server's settings, read from environment variables prefixed with ``PACO_`` or from a
``.env`` file."""

from functools import lru_cache
from pathlib import Path

from pydantic import Field, FilePath, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict
from sigpipe.running.workers import core_count, memory_bytes

# The memory a worker may take, bytes: twice what an inversion's worker took at most, measured on
# ge_active_p1 with 11 workers (about 450 MB each, 2026-12-15).
WORKER_MEMORY_BYTES = 1_000_000_000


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
    # modeled from it in its records folder (a synthetic profile); the runs (<profile>/<run_id>);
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
    # place of PACo's; PAC sets it to its own, written before. None: PACo's alone. Named, it must
    # be there as the server starts.
    assistant_choices_file: FilePath | None = None
    # The worker processes a job takes, its windows computed in parallel (default_workers); an
    # empty PACO_WORKERS that rule (PAC keeps it empty where its popup chose it).
    workers: int = Field(default_factory=default_workers, ge=1)

    # Where the MCP server listens (paco-server). 127.0.0.1 keeps it on this machine; in a
    # container it listens on 0.0.0.0, and the container's port is published on 127.0.0.1 only.
    host: str = "127.0.0.1"
    # 8002: PAC's backend listens on 8000, a model's vLLM server on 8001 (the README's).
    port: int = Field(default=8_002, ge=1, le=65_535)
    # Host headers the server accepts, e.g. ["paco-server:*", "localhost:*"]: protection against
    # DNS rebinding, which the SDK only turns on by itself when the host is 127.0.0.1.
    allowed_hosts: tuple[str, ...] = ()

    @field_validator("workers", mode="before")
    @classmethod
    def _empty_is_the_rule(cls, workers: object) -> object:
        return default_workers() if workers == "" else workers


@lru_cache
def get_settings() -> Settings:
    return Settings()

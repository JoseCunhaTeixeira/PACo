"""The server's settings, read from environment variables prefixed with ``PACO_`` or from a
``.env`` file."""

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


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
    # The worker processes a run takes, its windows computed in parallel.
    workers: int = Field(default=1, ge=1)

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

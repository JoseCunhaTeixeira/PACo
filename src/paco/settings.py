"""The server's settings, read from environment variables prefixed with ``PACO_`` or from a
``.env`` file."""

from functools import lru_cache

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="PACO_",
        env_file=".env",
        # .env also holds the agent's PACO_LLM_* settings (paco.agent), which are not the server's.
        extra="ignore",
        frozen=True,
    )

    # Where the MCP server listens (paco-server). 127.0.0.1 keeps it on this machine; in a
    # container it listens on 0.0.0.0, and the container's port is published on 127.0.0.1 only.
    host: str = "127.0.0.1"
    port: int = Field(default=8_000, ge=1, le=65_535)
    # Host headers the server accepts, e.g. ["paco-server:*", "localhost:*"]: protection against
    # DNS rebinding, which the SDK only turns on by itself when the host is 127.0.0.1.
    allowed_hosts: tuple[str, ...] = ()


@lru_cache
def get_settings() -> Settings:
    return Settings()

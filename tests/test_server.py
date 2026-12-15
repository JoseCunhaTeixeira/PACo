"""PACo's MCP server (paco.server): its host checks follow the settings; its folders and workers
are PAC's, by default as PACo's image holds them."""

from pathlib import Path

import pytest
from pydantic import ValidationError

from paco import server
from paco.settings import Settings, default_workers


def test_host_checks_follow_the_allowed_hosts() -> None:
    open_to_all = Settings()
    compose = Settings(allowed_hosts=("paco-server:*", "localhost:*"))

    assert server.transport_security(open_to_all) is None
    security = server.transport_security(compose)
    assert security is not None
    assert security.model_dump() == {
        "enable_dns_rebinding_protection": True,
        "allowed_hosts": ["paco-server:*", "localhost:*"],
        "allowed_origins": ["http://paco-server:*", "http://localhost:*"],
    }


def test_the_server_listens_beside_pacs_backend_and_the_models_server(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # PAC's backend listens on 8000 and a model's vLLM server on 8001 (the README's): PACo's own
    # server on one machine with both, by default.
    monkeypatch.delenv("PACO_PORT", raising=False)

    assert Settings(_env_file=None).port == 8_002  # pyright: ignore[reportCallIssue]


def test_the_server_works_in_pacs_folders_as_its_image_holds_them(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for name in ("RECORDS_DIR", "MODELING_DIR", "PROCESSING_DIR", "SILEX_MODELS_DIR", "WORKERS"):
        monkeypatch.delenv(f"PACO_{name}", raising=False)

    settings = Settings(_env_file=None)  # pyright: ignore[reportCallIssue]

    assert settings.records_dir == Path("/data/records")
    assert settings.modeling_dir == Path("/data/modeling")
    assert settings.processing_dir == Path("/data/processing")
    assert settings.silex_models_dir == Path("/data/silex_models")
    assert settings.workers == default_workers()  # the machine's
    # PAC sets them for its own folders.
    monkeypatch.setenv("PACO_PROCESSING_DIR", "/elsewhere/processing")
    monkeypatch.setenv("PACO_WORKERS", "4")
    settings = Settings(_env_file=None)  # pyright: ignore[reportCallIssue]
    assert settings.processing_dir == Path("/elsewhere/processing") and settings.workers == 4
    monkeypatch.setenv("PACO_WORKERS", "0")
    with pytest.raises(ValidationError, match="greater than or equal to 1"):
        Settings(_env_file=None)  # pyright: ignore[reportCallIssue]

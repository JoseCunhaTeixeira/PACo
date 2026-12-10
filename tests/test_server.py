"""PACo's MCP server, the chat's frame (paco.server): its host checks follow the settings."""

import pytest

from paco import server
from paco.settings import Settings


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

"""PACo's MCP server, the chat's frame (paco.server): its host checks follow the settings."""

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

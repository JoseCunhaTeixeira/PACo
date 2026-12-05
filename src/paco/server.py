"""PACo's MCP server, the chat's: the frame its tools go in, none until the new workflow's come.

Settings come from the server's environment (PACO_* variables or .env), never from the model.
PAC's chat connects to it in its own process; `paco-server` serves it over Streamable HTTP at
http://<PACO_HOST>:<PACO_PORT>/mcp, by default http://127.0.0.1:8000/mcp, this machine only.
"""

from mcp.server import MCPServer
from mcp.server.transport_security import TransportSecuritySettings

from paco import logs
from paco.settings import Settings, get_settings

server = MCPServer("paco")


def transport_security(settings: Settings) -> TransportSecuritySettings | None:
    """Host checks for the settings' allowed hosts; None leaves the SDK's own rule (checks on
    127.0.0.1 only)."""
    if not settings.allowed_hosts:
        return None
    return TransportSecuritySettings(
        enable_dns_rebinding_protection=True,
        allowed_hosts=list(settings.allowed_hosts),
        allowed_origins=[f"http://{host}" for host in settings.allowed_hosts],
    )


def main() -> None:
    """paco-server: serve over Streamable HTTP where the settings say (PACO_HOST, PACO_PORT)."""
    # A wrong setting stops the server here, before any client connects.
    settings = get_settings()
    logs.setup()
    server.run(
        transport="streamable-http",
        host=settings.host,
        port=settings.port,
        transport_security=transport_security(settings),
    )


if __name__ == "__main__":
    main()

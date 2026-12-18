"""Why a model does not answer (paco.llm.chat.unanswered), its API reached as the model's client
reaches it: at an address the settings give (a server's), any answer will do, a connection that
fails said with its cause; a provider's own API must take the key and know the model."""

import contextlib
import http.server
import json
import socket
import threading
from collections.abc import Generator

import anyio
import pytest
from pydantic import SecretStr

from paco.llm import chat
from paco.llm.chat import unanswered
from paco.llm.settings import ModelSettings, Provider


@pytest.fixture(autouse=True)
def no_token(monkeypatch: pytest.MonkeyPatch) -> None:
    """The clients take the key the tests give them, no token of the environment's."""
    monkeypatch.delenv("ANTHROPIC_AUTH_TOKEN", raising=False)


def _settings(
    provider: Provider, base_url: str | None = None, model: str = "the-model"
) -> ModelSettings:
    return ModelSettings(
        llm_provider=provider, llm_model=model, llm_base_url=base_url, llm_api_key=SecretStr("key")
    )


@contextlib.contextmanager
def provider_api(status: int, body: object) -> Generator[tuple[str, list[str]]]:
    """A provider's API standing in for the real one: its address, and the paths asked of it,
    each answered with `status` and `body`."""
    asked: list[str] = []

    class Answers(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            asked.append(self.path)
            sent = json.dumps(body).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(sent)))
            self.end_headers()
            self.wfile.write(sent)

    server = http.server.HTTPServer(("127.0.0.1", 0), Answers)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        yield f"http://127.0.0.1:{server.server_port}", asked
    finally:
        server.shutdown()
        server.server_close()


def _free_port() -> int:
    """A port nothing listens on."""
    with socket.socket() as free:
        free.bind(("127.0.0.1", 0))
        return free.getsockname()[1]


def _reached_at(provider: Provider, address: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """`provider`'s own API at `address`, for its client and the check alike: Anthropic's where
    ANTHROPIC_BASE_URL says, the others' at PACo's addresses (paco.llm.chat.ADDRESSES)."""
    if provider == "anthropic":
        monkeypatch.setenv("ANTHROPIC_BASE_URL", address)
    else:
        monkeypatch.setitem(chat.ADDRESSES, provider, address)


@pytest.mark.parametrize("provider", ["server", "anthropic"])
def test_a_model_s_client_closes_in_the_loop_it_ran_in(provider: Provider) -> None:
    # Left open, the client closes itself once collected, its loop gone by then: an error logged.
    async def closed() -> bool:
        model = chat.connect(provider, "any", SecretStr("key"), "http://127.0.0.1:1")
        await model.aclose()
        return model._client.is_closed()  # pyright: ignore[reportPrivateUsage]

    assert anyio.run(closed)


@pytest.mark.parametrize("provider", ["server", "anthropic"])
def test_an_address_answering_anything_answers(provider: Provider) -> None:
    # A company's gateway refusing the model list (400 Bad Request) still answers; a provider's
    # API behind a proxy (an address given) is reached so too.
    with provider_api(400, {}) as (address, asked):
        said = unanswered(_settings(provider, f"{address}/v1"), 10)

    assert said is None and asked == ["/v1/models"]


def test_an_address_where_nothing_listens_is_said_with_its_cause() -> None:
    url = f"http://127.0.0.1:{_free_port()}/v1"

    said = unanswered(_settings("server", f"{url}/"), 10)

    assert said is not None
    assert said.startswith(f"The model server at {url} does not answer (ConnectError"), said
    assert said.endswith("Start it, or choose another model in the agent's settings.")


@pytest.mark.parametrize(
    ("provider", "status", "said"),
    [
        ("openai", 401, "OpenAI's API refused the API key (AuthenticationError"),
        ("mistral", 401, "Mistral's API refused the API key (AuthenticationError"),
        # Gemini's refuses a key it does not take as a request refused as made.
        ("gemini", 400, "Google's Gemini API refused the model's settings (BadRequestError"),
        ("anthropic", 404, "Anthropic's API does not know the model the-model (NotFoundError"),
    ],
)
def test_what_a_provider_refuses_is_said(
    provider: Provider, status: int, said: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    with provider_api(status, {"error": {"message": "refused"}}) as (address, asked):
        _reached_at(provider, address, monkeypatch)
        reason = unanswered(_settings(provider), 5.0)

    assert reason is not None and reason.startswith(said), reason
    # Asked of its models API alone, which costs no token.
    assert len(asked) == 1 and asked[0].endswith("/models/the-model")


@pytest.mark.parametrize(
    ("provider", "status"),
    [
        # A key barred from the models' list alone, as OpenAI's restricted keys may be: the chat
        # may take it.
        ("openai", 403),
        # A limit reached, the API overloaded: the chat says it if they last.
        ("anthropic", 429),
        ("anthropic", 529),
        ("anthropic", 200),
    ],
)
def test_a_provider_answering_otherwise_answers(
    provider: Provider, status: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = {"type": "model", "id": "the-model", "display_name": "The model"}
    with provider_api(status, model if status == 200 else {"error": {}}) as (address, _):
        _reached_at(provider, address, monkeypatch)

        assert unanswered(_settings(provider), 5.0) is None


def test_a_provider_out_of_reach_is_said(monkeypatch: pytest.MonkeyPatch) -> None:
    _reached_at("mistral", f"http://127.0.0.1:{_free_port()}/v1", monkeypatch)

    reason = unanswered(_settings("mistral", model="mistral-large-latest"), 5.0)

    assert reason is not None and reason.startswith("Mistral's API does not answer ("), reason
    assert reason.endswith(
        "Check this machine's connection, or choose another model in the agent's settings."
    )

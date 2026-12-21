"""PACo's client of Anthropic's API (paco.llm.claude), on a stand-in API: the conversation read
into Anthropic's turns (each figure inside its result, the cache marked), a reply's thinking given
back with its calls, thinking as the model takes it, how a reply ended, its errors as the OpenAI
SDK's; and each provider's client (paco.llm.chat.connect) asked the connection test's question
(tried)."""

import contextlib
import http.server
import json
import threading
from collections.abc import Generator
from typing import Any

import anyio
import httpx2
import openai
import pytest
from anthropic import AsyncAnthropic
from openai.types.chat import ChatCompletionFunctionToolParam, ChatCompletionMessageParam
from pydantic import SecretStr

from paco.llm import chat
from paco.llm.chat import connect, tried
from paco.llm.claude import CACHED, FIXED, REPLY_TOKENS, THINKING_TOKENS, AnthropicChat
from paco.llm.model import PROBE, OpenAIChat
from paco.llm.protocol import Ending, Reply, ToolCall
from paco.llm.settings import Provider

MODEL = "claude-test-1"
TOOLS: list[ChatCompletionFunctionToolParam] = [
    {
        "type": "function",
        "function": {
            "name": "profile_names",
            "description": "The profiles.",
            "parameters": {"type": "object", "properties": {}},
        },
    }
]
HELLO: list[ChatCompletionMessageParam] = [{"role": "user", "content": "Hello?"}]
# An error as Anthropic's API answers one.
ERROR = {"type": "error", "error": {"type": "api_error", "message": "refused"}}


@pytest.fixture(autouse=True)
def no_token(monkeypatch: pytest.MonkeyPatch) -> None:
    """The clients take the key the tests give them, no token of the environment's."""
    monkeypatch.delenv("ANTHROPIC_AUTH_TOKEN", raising=False)


def described(
    kinds: tuple[str, ...], max_tokens: int = 64_000, context: int | None = None
) -> dict[str, Any]:
    """What Anthropic's models API says of the model: its most tokens a reply, its context
    (None: not said), and the kinds of thinking it takes (adaptive, enabled: within a budget;
    disabled, between_tools: none)."""
    types = {
        kind: {"supported": kind in kinds}
        for kind in ("adaptive", "enabled", "disabled", "between_tools")
    }
    thinking = {"supported": bool({"adaptive", "enabled"} & set(kinds)), "types": types}
    return {
        "type": "model",
        "id": MODEL,
        "display_name": "Claude Test",
        "created_at": "2026-01-01T00:00:00Z",
        "max_tokens": max_tokens,
        "max_input_tokens": context,
        "capabilities": {"thinking": thinking},
    }


def message(*content: dict[str, Any], stop_reason: str = "end_turn") -> dict[str, Any]:
    """A reply of Anthropic's API holding `content` blocks, its usage told: 100 tokens read
    beside the 60 read from the cache and the 30 written to it, 20 written."""
    usage = {
        "input_tokens": 100,
        "output_tokens": 20,
        "cache_read_input_tokens": 60,
        "cache_creation_input_tokens": 30,
    }
    return {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "model": MODEL,
        "content": list(content),
        "stop_reason": stop_reason,
        "stop_sequence": None,
        "usage": usage,
    }


def text(said: str) -> dict[str, Any]:
    return {"type": "text", "text": said}


class AnthropicAPI:
    """Stands in for Anthropic's API: its models API describing the model (`model`; None: not
    served), each message answered by the next of `replies` (a reply, a status to refuse with, or
    an error of the connection to raise); what it was asked kept."""

    def __init__(
        self,
        *replies: dict[str, Any] | int | type[httpx2.TransportError],
        model: dict[str, Any] | None = None,
    ) -> None:
        self.replies = list(replies)
        self.model = model
        self.asked: list[httpx2.Request] = []

    def __call__(self, request: httpx2.Request) -> httpx2.Response:
        self.asked.append(request)
        if request.url.path.startswith("/v1/models/"):
            served = self.model is not None
            return httpx2.Response(200 if served else 404, json=self.model if served else ERROR)
        reply = self.replies.pop(0)
        if isinstance(reply, type):
            raise reply("no answer", request=request)
        if isinstance(reply, int):
            return httpx2.Response(reply, json=ERROR)
        return httpx2.Response(200, json=reply)

    @property
    def sent(self) -> list[dict[str, Any]]:
        """The bodies of the messages asked for, in order."""
        return [json.loads(one.content) for one in self.asked if one.url.path == "/v1/messages"]

    def client(self) -> AsyncAnthropic:
        transport = httpx2.MockTransport(self)
        return AsyncAnthropic(
            api_key="secret",
            base_url="http://anthropic.test",
            max_retries=0,
            http_client=httpx2.AsyncClient(transport=transport),
        )


def reply_to(
    model: AnthropicChat,
    messages: list[ChatCompletionMessageParam],
    tools: list[ChatCompletionFunctionToolParam] | None = None,
    *,
    thinking: bool | None = None,
) -> Reply:
    async def ask() -> Reply:
        return await model(messages, tools or [], thinking=thinking)

    return anyio.run(ask)


def test_claude_reads_the_conversation_into_anthropics_turns() -> None:
    api = AnthropicAPI(message(text("The first is profile_a.")), model=described(("adaptive",)))
    messages: list[ChatCompletionMessageParam] = [
        {"role": "system", "content": "You are PACo's assistant."},
        {"role": "user", "content": "Which profiles?"},
        # A reply this client did not make: its text and its calls.
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "profile_names", "arguments": "{}"},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call_1", "content": "profile_a, profile_b"},
        # The result's figure, as OpenAI's API takes images: a user message after it.
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Its figure:"},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0K"}},
            ],
        },
        {"role": "assistant", "content": "Two profiles."},
        {"role": "user", "content": "And the first?"},
    ]

    reply = reply_to(AnthropicChat(api.client(), MODEL), messages, TOOLS)

    assert reply == Reply(
        content="The first is profile_a.",
        tool_calls=(),
        ending="complete",
        prompt_tokens=190,
        completion_tokens=20,
        cached_tokens=60,
    )
    (sent,) = api.sent
    assert sent["system"] == [
        {"type": "text", "text": "You are PACo's assistant.", "cache_control": CACHED}
    ]
    figure = {"type": "base64", "media_type": "image/png", "data": "iVBORw0K"}
    assert sent["messages"] == [
        # The first turn, fixed for the phase, marked for the cache.
        {"role": "user", "content": [{**text("Which profiles?"), "cache_control": CACHED}]},
        {
            "role": "assistant",
            "content": [{"type": "tool_use", "id": "call_1", "name": "profile_names", "input": {}}],
        },
        # The figure inside its result: Anthropic's API takes images there.
        {
            "role": "user",
            "content": [
                {
                    "type": "tool_result",
                    "tool_use_id": "call_1",
                    "content": [
                        text("profile_a, profile_b"),
                        text("Its figure:"),
                        {"type": "image", "source": figure},
                    ],
                }
            ],
        },
        {"role": "assistant", "content": [text("Two profiles.")]},
        # The last message: the next call reads the whole conversation back from the cache,
        # each part written to it once.
        {"role": "user", "content": [{**text("And the first?"), "cache_control": CACHED}]},
    ]
    assert sent["tools"] == [
        {
            "name": "profile_names",
            "description": "The profiles.",
            "input_schema": {"type": "object", "properties": {}},
            "cache_control": CACHED,
        }
    ]
    # One call a reply at most.
    assert sent["tool_choice"] == {"type": "auto", "disable_parallel_tool_use": True}
    assert (sent["model"], sent["max_tokens"]) == (MODEL, REPLY_TOKENS)


def test_claude_gives_its_thinking_back_with_its_calls() -> None:
    thought = {"type": "thinking", "thinking": "The user wants the profiles.", "signature": "s"}
    call = {"type": "tool_use", "id": "toolu_1", "name": "profile_names", "input": {}}
    api = AnthropicAPI(
        message(thought, call, stop_reason="tool_use"),
        message(text("Two profiles.")),
        model=described(("adaptive",)),
    )
    model = AnthropicChat(api.client(), MODEL)
    asked: list[ChatCompletionMessageParam] = [{"role": "user", "content": "Which profiles?"}]

    first = reply_to(model, asked, TOOLS)
    # The conversation as the agent writes it, in OpenAI's format: the calls, then their result.
    conversation: list[ChatCompletionMessageParam] = [
        *asked,
        {
            "role": "assistant",
            "content": first.content,
            "tool_calls": [
                {
                    "id": one.id,
                    "type": "function",
                    "function": {"name": one.name, "arguments": one.arguments},
                }
                for one in first.tool_calls
            ],
        },
        {"role": "tool", "tool_call_id": "toolu_1", "content": "profile_a, profile_b"},
    ]
    reply_to(model, conversation, TOOLS)

    assert (first.content, first.ending) == ("", "complete")
    assert first.tool_calls == (ToolCall(id="toolu_1", name="profile_names", arguments="{}"),)
    # The reply as it came, its thinking unchanged, as the API asks within a tool loop; the
    # result after it, the last message, marked: written to the cache once, by the call sending it.
    _, given, result = api.sent[1]["messages"]
    assert given == {"role": "assistant", "content": [thought, call]}
    assert result["content"] == [
        {
            "type": "tool_result",
            "tool_use_id": "toolu_1",
            "content": "profile_a, profile_b",
            "cache_control": CACHED,
        }
    ]


@pytest.mark.parametrize(
    ("kinds", "max_tokens", "thinking", "sent"),
    [
        # Adaptive where the model can.
        (("adaptive", "enabled", "disabled"), 64_000, None, {"type": "adaptive"}),
        # Else within a budget: half the reply at most.
        (("enabled",), 64_000, None, {"type": "enabled", "budget_tokens": THINKING_TOKENS}),
        (("enabled",), 8_192, None, {"type": "enabled", "budget_tokens": 4_096}),
        # Off where the model can be turned off; else its own default.
        (("adaptive", "disabled"), 64_000, False, {"type": "disabled"}),
        # Or between tools where the model refuses disabled, as Claude Sonnet 5.5 does.
        (("adaptive", "between_tools"), 64_000, False, {"type": "between_tools"}),
        (("adaptive",), 64_000, False, None),
    ],
)
def test_claude_thinks_as_the_model_takes_it(
    kinds: tuple[str, ...], max_tokens: int, thinking: bool | None, sent: dict[str, Any] | None
) -> None:
    api = AnthropicAPI(message(text("Hello.")), model=described(kinds, max_tokens))

    reply_to(AnthropicChat(api.client(), MODEL), HELLO, thinking=thinking)

    (body,) = api.sent
    assert (body.get("thinking"), body["max_tokens"]) == (sent, min(REPLY_TOKENS, max_tokens))


def test_claude_where_the_models_api_does_not_answer_takes_the_models_defaults() -> None:
    api = AnthropicAPI(message(text("Hello.")), message(text("Hello again.")), model=None)
    model = AnthropicChat(api.client(), MODEL)

    for _ in range(2):
        reply_to(model, HELLO)

    # Asked once; then no thinking said (the model's default), and the client's cap.
    assert [one.url.path for one in api.asked] == [f"/v1/models/{MODEL}", *["/v1/messages"] * 2]
    assert all("thinking" not in body and body["max_tokens"] == REPLY_TOKENS for body in api.sent)
    assert model.context is None


def test_claudes_context_is_the_one_its_models_api_says() -> None:
    api = AnthropicAPI(message(text("Hello.")), model=described(("adaptive",), context=1_000_000))
    model = AnthropicChat(api.client(), MODEL)

    reply_to(model, HELLO)

    assert model.context == 1_000_000


@pytest.mark.parametrize(
    ("stop_reason", "ending"),
    [
        ("end_turn", "complete"),
        ("tool_use", "complete"),
        ("stop_sequence", "complete"),
        ("max_tokens", "cut"),
        ("model_context_window_exceeded", "cut"),
        ("refusal", "refused"),
        ("pause_turn", None),
    ],
)
def test_claude_says_how_a_reply_ended(stop_reason: str, ending: Ending | None) -> None:
    api = AnthropicAPI(
        message(text("The profiles are"), stop_reason=stop_reason), model=described(("adaptive",))
    )

    assert reply_to(AnthropicChat(api.client(), MODEL), HELLO).ending == ending


@pytest.mark.parametrize(
    ("status", "raised"),
    [
        (400, openai.BadRequestError),
        (401, openai.AuthenticationError),
        (403, openai.PermissionDeniedError),
        (404, openai.NotFoundError),
        (409, openai.ConflictError),
        (422, openai.UnprocessableEntityError),
        (429, openai.RateLimitError),
        (500, openai.InternalServerError),
        (529, openai.InternalServerError),
        (418, openai.APIStatusError),
    ],
)
def test_claudes_errors_are_the_openai_sdks(
    status: int, raised: type[openai.APIStatusError]
) -> None:
    # The host tells the errors apart as the OpenAI SDK's, whichever client raised them.
    api = AnthropicAPI(status, model=described(("adaptive",)))

    with pytest.raises(openai.APIStatusError) as error:
        reply_to(AnthropicChat(api.client(), MODEL), HELLO)

    assert (type(error.value), error.value.status_code) == (raised, status)


def test_claude_asks_again_while_the_server_refuses_the_connection() -> None:
    # A proxy in front of the API restarting: refused, then there again.
    hello = message(text("Hello."))
    api = AnthropicAPI(httpx2.ConnectError, httpx2.ConnectError, hello, model=None)
    waits_s: list[float] = []

    async def sleep(duration_s: float) -> None:
        waits_s.append(duration_s)

    assert reply_to(AnthropicChat(api.client(), MODEL, sleep=sleep), HELLO).content == "Hello."
    assert waits_s == [1.0, 2.0]
    # Refused past its budget, or out of time (not asked again: the server was there).
    for failing, raised in (
        (httpx2.ConnectError, openai.APIConnectionError),
        (httpx2.ReadTimeout, openai.APITimeoutError),
    ):
        api.replies[:] = [failing, hello]
        with pytest.raises(raised):
            reply_to(AnthropicChat(api.client(), MODEL, reconnect_s=0.0), HELLO)


# A request a stand-in provider was asked: its path, the key it carried (Anthropic's header, or
# the bearer of OpenAI's), and its body.
type Asked = tuple[str, str | None, dict[str, Any] | None]


@contextlib.contextmanager
def provider_api() -> Generator[tuple[str, list[Asked]]]:
    """A provider's API standing in for each one's, at its address (returned): Anthropic's
    models API describing a model that thinks adaptively or not at all, Anthropic's messages and
    OpenAI's chat completions each answering "OK"; each request asked of it kept."""
    asked: list[Asked] = []

    class Answers(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            self._answer(described(("adaptive", "disabled")), None)

        def do_POST(self) -> None:
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if self.path.endswith("/messages"):
                self._answer(message(text("OK")), body)
                return
            said = {"role": "assistant", "content": "OK"}
            choice = {"index": 0, "finish_reason": "stop", "message": said}
            completion = {"id": "c", "object": "chat.completion", "created": 0, "model": "m"}
            self._answer({**completion, "choices": [choice]}, body)

        def _answer(self, answer: dict[str, Any], body: dict[str, Any] | None) -> None:
            key = self.headers.get("x-api-key") or self.headers.get("authorization")
            asked.append((self.path, key, body))
            sent = json.dumps(answer).encode()
            self.send_response(200)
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


@pytest.mark.parametrize(
    ("provider", "dialect"),
    [
        ("anthropic", None),
        ("openai", "openai"),
        ("gemini", "gemini"),
        ("mistral", "plain"),
        ("server", "server"),
    ],
)
def test_each_provider_s_client_answers_the_connection_test(
    provider: Provider, dialect: str | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    with provider_api() as (address, asked):
        # Each provider's own address: the SDK's (Anthropic's and OpenAI's, which their
        # variables move), PACo's (Gemini's and Mistral's), or the server's, given.
        base_url = None
        if provider == "anthropic":
            monkeypatch.setenv("ANTHROPIC_BASE_URL", address)
        elif provider == "openai":
            monkeypatch.setenv("OPENAI_BASE_URL", f"{address}/v1")
        elif provider == "server":
            base_url = f"{address}/v1"
        else:
            monkeypatch.setitem(chat.ADDRESSES, provider, f"{address}/v1")
        model = connect(provider, MODEL, SecretStr("a-key"), base_url)

        assert anyio.run(tried, model) == "OK"

    *_, (path, key, body) = asked
    assert body is not None
    if provider == "anthropic":
        assert isinstance(model, AnthropicChat)
        # Its model described first (thinking it can turn off), the question asked without.
        assert [one[0] for one in asked] == [f"/v1/models/{MODEL}", "/v1/messages"]
        assert (key, body["thinking"]) == ("a-key", {"type": "disabled"})
        assert body["messages"] == [
            {"role": "user", "content": [{**text(PROBE), "cache_control": CACHED}]}
        ]
        return
    assert isinstance(model, OpenAIChat) and model.dialect == dialect
    assert (path, key) == ("/v1/chat/completions", "Bearer a-key")
    assert body["messages"] == [{"role": "user", "content": PROBE}]
    # vLLM's switch of thinking, on a server alone.
    switch = {"enable_thinking": False} if provider == "server" else None
    assert body.get("chat_template_kwargs") == switch


@pytest.mark.parametrize(("proxied", "fixed"), [(False, FIXED), (True, CACHED)])
def test_claude_on_anthropics_own_api_keeps_the_prompts_fixed_parts_an_hour(
    proxied: bool, fixed: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    # A proxy may not take the hour-long cache: every part kept 5 minutes there.
    with provider_api() as (address, asked):
        monkeypatch.setenv("ANTHROPIC_BASE_URL", address)
        model = connect("anthropic", MODEL, SecretStr("a-key"), address if proxied else None)
        prompt: list[ChatCompletionMessageParam] = [
            {"role": "system", "content": "You are PACo's assistant."},
            *HELLO,
        ]

        async def ask() -> Reply:
            return await model(prompt, [])

        anyio.run(ask)

    *_, (_, _, body) = asked
    assert body is not None
    assert body["system"] == [
        {"type": "text", "text": "You are PACo's assistant.", "cache_control": fixed}
    ]

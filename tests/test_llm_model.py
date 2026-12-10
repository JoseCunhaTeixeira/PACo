"""PACo's client of OpenAI's chat API (paco.llm.model), on a stand-in server: the conversation
sent and the tool calls read back, how a reply ended, a server refusing the connection asked
again, and the thinking left out."""

import json

import anyio
import httpx2
import openai
import pytest
from openai import AsyncOpenAI
from openai.types.chat import ChatCompletionFunctionToolParam, ChatCompletionMessageParam

from paco.llm.model import OpenAIChat
from paco.llm.protocol import Ending, Reply, ToolCall, without_thinking


def test_openai_chat_sends_the_conversation_and_reads_tool_calls() -> None:
    requests: list[httpx2.Request] = []

    def vllm(request: httpx2.Request) -> httpx2.Response:
        requests.append(request)
        message = {
            "role": "assistant",
            "content": "<think>\nThe user wants the profiles.\n</think>\n\n",
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "profile_names", "arguments": "{}"},
                }
            ],
        }
        return httpx2.Response(
            200,
            json={
                "id": "chatcmpl-1",
                "object": "chat.completion",
                "created": 0,
                "model": "Qwen/Qwen3-14B-FP8",
                "choices": [{"index": 0, "finish_reason": "tool_calls", "message": message}],
            },
        )

    client = AsyncOpenAI(
        base_url="http://vllm.test/v1",
        api_key="secret",
        http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(vllm)),
    )
    messages: list[ChatCompletionMessageParam] = [{"role": "user", "content": "Profiles?"}]
    tools: list[ChatCompletionFunctionToolParam] = [
        {"type": "function", "function": {"name": "profile_names", "parameters": {}}}
    ]

    async def ask() -> Reply:
        return await OpenAIChat(client, "Qwen/Qwen3-14B-FP8")(messages, tools)

    reply = anyio.run(ask)

    assert reply == Reply(
        content="",
        tool_calls=(ToolCall(id="call_1", name="profile_names", arguments="{}"),),
        ending="complete",
    )
    (request,) = requests
    assert request.url.path == "/v1/chat/completions"
    assert request.headers["authorization"] == "Bearer secret"
    body = json.loads(request.content)
    assert (body["model"], body["messages"], body["tools"]) == (
        "Qwen/Qwen3-14B-FP8",
        messages,
        tools,
    )
    # Each call is chosen after the result of the one before.
    assert body["parallel_tool_calls"] is False


@pytest.mark.parametrize(
    ("finish_reason", "ending"),
    [
        ("stop", "complete"),
        ("tool_calls", "complete"),
        ("length", "cut"),
        ("content_filter", "refused"),
        ("a_servers_own", None),
    ],
)
def test_openai_chat_says_how_a_reply_ended(finish_reason: str, ending: Ending | None) -> None:
    def server(_: httpx2.Request) -> httpx2.Response:
        message = {"role": "assistant", "content": "The profiles are"}
        choice = {"index": 0, "finish_reason": finish_reason, "message": message}
        completion = {"id": "c", "object": "chat.completion", "created": 0, "model": "m"}
        return httpx2.Response(200, json={**completion, "choices": [choice]})

    client = AsyncOpenAI(
        base_url="http://vllm.test/v1",
        api_key="secret",
        http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(server)),
    )

    async def ask() -> Reply:
        return await OpenAIChat(client, "m")([{"role": "user", "content": "Profiles?"}], [])

    assert anyio.run(ask).ending == ending


def test_openai_chat_asks_again_while_the_server_refuses_the_connection() -> None:
    # The tunnel to the model's server restarting: refused, then there again.
    answers: list[str] = []

    def vllm(request: httpx2.Request) -> httpx2.Response:
        answer = answers.pop(0) if answers else "refused"
        if answer == "refused":
            raise httpx2.ConnectError("All connection attempts failed", request=request)
        if answer == "slow":
            raise httpx2.ReadTimeout("The model took too long", request=request)
        return httpx2.Response(
            200,
            json={
                "id": "chatcmpl-3",
                "object": "chat.completion",
                "created": 0,
                "model": "Qwen/Qwen3-14B-FP8",
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": "Two profiles."},
                    }
                ],
            },
        )

    client = AsyncOpenAI(
        base_url="http://vllm.test/v1",
        api_key="secret",
        max_retries=0,
        http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(vllm)),
    )
    messages: list[ChatCompletionMessageParam] = [{"role": "user", "content": "Which profiles?"}]
    waits_s: list[float] = []

    async def sleep(duration_s: float) -> None:
        waits_s.append(duration_s)

    async def reply(reconnect_s: float = 30.0) -> Reply:
        model = OpenAIChat(client, "Qwen/Qwen3-14B-FP8", reconnect_s=reconnect_s, sleep=sleep)
        return await model(messages, [])

    answers[:] = ["refused", "refused", "reply"]
    assert anyio.run(reply).content == "Two profiles."
    assert waits_s == [1.0, 2.0]
    # Refused past its budget: the error, the waits doubling up to it.
    waits_s.clear()
    with pytest.raises(openai.APIConnectionError):
        anyio.run(reply, 10.0)
    assert waits_s == [1.0, 2.0, 4.0, 3.0]
    # A timeout is not asked again: the server was there.
    waits_s.clear()
    answers[:] = ["slow", "reply"]
    with pytest.raises(openai.APITimeoutError):
        anyio.run(reply)
    assert waits_s == []


@pytest.mark.parametrize(
    ("text", "kept"),
    [
        ("<think>\nplan\n</think>\n\nTwo profiles.", "Two profiles."),
        ("Two profiles.", "Two profiles."),
    ],
)
def test_thinking_is_not_kept(text: str, kept: str) -> None:
    assert without_thinking(text) == kept

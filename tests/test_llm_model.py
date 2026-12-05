"""PACo's client of OpenAI's chat API (paco.llm.model), on a stand-in server: the conversation
sent and the tool calls read back, a server refusing the connection asked again, a form filled
under its schema, and the thinking left out."""

import json
from typing import Any

import anyio
import httpx2
import openai
import pytest
from openai import AsyncOpenAI
from openai.types.chat import ChatCompletionFunctionToolParam, ChatCompletionMessageParam

from paco.agent import OpenAIChat, Reply, ToolCall
from paco.llm.protocol import Filled, without_thinking

# A form's schema, as a tool's arguments or the agent's own forms would be.
SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {"pick": {"type": "boolean"}},
    "required": ["pick"],
    "additionalProperties": False,
}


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
                    "function": {"name": "list_profiles", "arguments": "{}"},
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
        {"type": "function", "function": {"name": "list_profiles", "parameters": {}}}
    ]

    async def ask() -> Reply:
        return await OpenAIChat(client, "Qwen/Qwen3-14B-FP8")(messages, tools)

    reply = anyio.run(ask)

    assert reply == Reply(content="", tool_calls=(ToolCall("call_1", "list_profiles", "{}"),))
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
                        "message": {"role": "assistant", "content": '{"pick": true}'},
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
    messages: list[ChatCompletionMessageParam] = [{"role": "user", "content": "Pick it."}]
    waits: list[float] = []

    async def sleep(seconds: float) -> None:
        waits.append(seconds)

    async def fill(reconnect_s: float = 30.0) -> Filled:
        model = OpenAIChat(client, "Qwen/Qwen3-14B-FP8", reconnect_s=reconnect_s, sleep=sleep)
        return await model.fill(messages, SCHEMA)

    answers[:] = ["refused", "refused", "form"]
    assert anyio.run(fill).content == '{"pick": true}'
    assert waits == [1.0, 2.0]
    # Refused past its budget: the error, the waits doubling up to it.
    waits.clear()
    with pytest.raises(openai.APIConnectionError):
        anyio.run(fill, 10.0)
    assert waits == [1.0, 2.0, 4.0, 3.0]
    # A timeout is not asked again: the server was there.
    waits.clear()
    answers[:] = ["slow", "form"]
    with pytest.raises(openai.APITimeoutError):
        anyio.run(fill)
    assert waits == []


def test_openai_chat_fills_a_form_under_its_schema() -> None:
    requests: list[httpx2.Request] = []

    def vllm(request: httpx2.Request) -> httpx2.Response:
        requests.append(request)
        return httpx2.Response(
            200,
            json={
                "id": "chatcmpl-2",
                "object": "chat.completion",
                "created": 0,
                "model": "Qwen/Qwen3-14B-FP8",
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": '{"pick": true}'},
                    }
                ],
                "usage": {"prompt_tokens": 400, "completion_tokens": 90, "total_tokens": 490},
            },
        )

    client = AsyncOpenAI(
        base_url="http://vllm.test/v1",
        api_key="secret",
        http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(vllm)),
    )
    messages: list[ChatCompletionMessageParam] = [{"role": "user", "content": "Pick it."}]

    async def fill() -> Filled:
        return await OpenAIChat(client, "Qwen/Qwen3-14B-FP8").fill(messages, SCHEMA)

    filled = anyio.run(fill)

    assert filled == Filled(content='{"pick": true}', prompt_tokens=400, completion_tokens=90)
    body = json.loads(requests[0].content)
    # Constrained to the schema, greedy, without thinking, and capped.
    assert body["response_format"]["json_schema"]["schema"] == SCHEMA
    assert body["response_format"]["json_schema"]["strict"] is True
    assert body["temperature"] == 0 and "seed" not in body
    assert body["chat_template_kwargs"] == {"enable_thinking": False}
    assert body["max_tokens"] > 0


@pytest.mark.parametrize(
    ("text", "kept"),
    [
        ("<think>\nplan\n</think>\n\nTwo profiles.", "Two profiles."),
        ("Two profiles.", "Two profiles."),
    ],
)
def test_thinking_is_not_kept(text: str, kept: str) -> None:
    assert without_thinking(text) == kept

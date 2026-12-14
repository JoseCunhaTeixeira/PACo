"""A scripted model, standing in for the chat's model in the tests: its replies given in order,
what it was sent kept; and the replies it gives, tool calls asked for (asks_for) or an answer
(says)."""

import json
from typing import Any

from openai.types.chat import ChatCompletionFunctionToolParam, ChatCompletionMessageParam

from paco.llm.protocol import Reply, ToolCall


class ScriptedModel:
    """Stands in for the model: gives its replies in order, and keeps what it was sent."""

    def __init__(self, *replies: Reply, context: int | None = None) -> None:
        self._replies = list(replies)
        self.name: str | None = None  # a model behind a server names itself
        self.context = context  # the model's context, as its API says it
        self.seen: list[list[ChatCompletionMessageParam]] = []
        self.tools: list[ChatCompletionFunctionToolParam] = []

    async def __call__(
        self,
        messages: list[ChatCompletionMessageParam],
        tools: list[ChatCompletionFunctionToolParam],
        *,
        thinking: bool | None = None,  # noqa: ARG002
    ) -> Reply:
        self.seen.append(list(messages))
        self.tools = tools
        return self._replies.pop(0)


def asks_for(*calls: tuple[str, dict[str, Any] | str], tokens: int | None = None) -> Reply:
    """A reply asking for tool calls, with their arguments as a dict, or as raw text."""
    return Reply(
        content="",
        tool_calls=tuple(
            ToolCall(
                id=f"call_{index}",
                name=name,
                arguments=arguments if isinstance(arguments, str) else json.dumps(arguments),
            )
            for index, (name, arguments) in enumerate(calls)
        ),
        completion_tokens=tokens,
    )


def says(text: str, tokens: int | None = None) -> Reply:
    """A reply answering the user."""
    return Reply(content=text, tool_calls=(), completion_tokens=tokens)

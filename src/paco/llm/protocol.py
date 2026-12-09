"""PACo's ChatModel: the interface the agent talks to its model through, the replies it gives
back, and what the clients share (the reconnection budget, the thinking left out of a reply). The
real models are paco.llm's clients; the tests use scripted ones."""

import logging
import re
from typing import Literal, Protocol

from openai.types.chat import ChatCompletionFunctionToolParam, ChatCompletionMessageParam
from sigpipe.objects.model import Model

logger = logging.getLogger(__name__)

# Qwen3 thinks aloud between these tags, unless vLLM's reasoning parser removes them.
_THINKING = re.compile(r"<think>.*?</think>\s*", re.DOTALL)
# How long a model server that refuses or drops the connection is asked again, in seconds,
# the waits doubling from 1 s: a tunnel or a proxy in front of it may restart, refusing
# connections for a few seconds.
RECONNECT_S = 30.0
# How a reply ended: whole; cut at its cap of tokens (its thinking's included) or at the
# context's end; refused, by the model or its provider's filter.
type Ending = Literal["complete", "cut", "refused"]


class ToolCall(Model):
    """A tool call the model asks for."""

    id: str  # the model's name for this call, which the tool's result must quote
    name: str
    arguments: str  # JSON text, as the model wrote it: not necessarily valid


class Reply(Model):
    """The model's reply: what it says, or the tool calls it asks for."""

    content: str  # what the model says, without its thinking
    tool_calls: tuple[ToolCall, ...]  # empty when the model answers the user
    # When the API says: how the reply ended; the context the model read, and what it wrote;
    # the prompt tokens the server took from its cache.
    ending: Ending | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    cached_tokens: int | None = None


class ChatModel(Protocol):
    """What the agent asks of its model: a reply to the conversation, offered the tools."""

    async def __call__(
        self,
        messages: list[ChatCompletionMessageParam],
        tools: list[ChatCompletionFunctionToolParam],
    ) -> Reply: ...


def without_thinking(text: str) -> str:
    """`text` without the model's thinking: it would fill the context at every turn."""
    return _THINKING.sub("", text).strip()

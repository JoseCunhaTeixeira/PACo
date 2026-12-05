"""The model the agent talks to, behind a small interface (paco.llm.protocol): the real ones are
paco.llm's clients, made from the settings by paco.llm.chat; the tests use a scripted one."""

from paco.llm.model import OpenAIChat
from paco.llm.protocol import ChatModel, Reply, ToolCall

__all__ = ["ChatModel", "OpenAIChat", "Reply", "ToolCall"]

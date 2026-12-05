"""The chat's agent: the host between the model (any provider, paco.llm) and PACo's MCP server.
The model sees the server's tool cards and instructions, asks for tool calls, and reads their
results; none until the new workflow's tools come."""

from .conversion import result_for_model, tools_for_model
from .loop import Agent, Limits
from .model import ChatModel, OpenAIChat, Reply, ToolCall
from .record import ModelStep, Step, ToolStep, Transcript, save_transcript

__all__ = [
    "Agent",
    "ChatModel",
    "Limits",
    "ModelStep",
    "OpenAIChat",
    "Reply",
    "Step",
    "ToolCall",
    "ToolStep",
    "Transcript",
    "result_for_model",
    "save_transcript",
    "tools_for_model",
]

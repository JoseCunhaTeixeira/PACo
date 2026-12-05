"""Log lines as JSON: when, the level, the logger, the message, and the conversation and the turn
the line belongs to, as the agent's loop sets them."""

import json
import logging
import sys
from contextvars import ContextVar
from datetime import UTC, datetime

# What a log line belongs to: set by the agent for each answer; contextvars follow a call into
# its thread.
CONVERSATION: ContextVar[str | None] = ContextVar("conversation", default=None)
TURN: ContextVar[int | None] = ContextVar("turn", default=None)


class JsonLines(logging.Formatter):
    """One JSON object a line, the fields with no value left out."""

    def format(self, record: logging.LogRecord) -> str:
        line = {
            "at": datetime.fromtimestamp(record.created, UTC).isoformat(timespec="milliseconds"),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
            "conversation": CONVERSATION.get(),
            "turn": TURN.get(),
        }
        if record.exc_info:
            line["error"] = self.formatException(record.exc_info)
        return json.dumps({key: value for key, value in line.items() if value is not None})


def setup(level: int = logging.INFO) -> None:
    """Every log line of the process as JSON, on stderr (stdout stays the command's own)."""
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(JsonLines())
    root = logging.getLogger()
    root.handlers[:] = [handler]
    root.setLevel(level)

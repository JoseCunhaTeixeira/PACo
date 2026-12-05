"""Log lines as JSON, each naming the conversation and turn it belongs to."""

import json
import logging

from paco import logs


def test_a_log_line_is_json_with_what_it_belongs_to() -> None:
    record = logging.LogRecord(
        "paco.agent.loop", logging.WARNING, __file__, 1, "No answer from %s", ("the model",), None
    )
    conversation, turn = logs.CONVERSATION.set("c1"), logs.TURN.set(2)
    try:
        line = json.loads(logs.JsonLines().format(record))
    finally:
        logs.CONVERSATION.reset(conversation)
        logs.TURN.reset(turn)

    assert {key: line[key] for key in ("level", "logger", "message", "conversation", "turn")} == {
        "level": "WARNING",
        "logger": "paco.agent.loop",
        "message": "No answer from the model",
        "conversation": "c1",
        "turn": 2,
    }
    assert line["at"].endswith("+00:00")
    # Outside an answer, the line names nothing it does not belong to.
    assert set(json.loads(logs.JsonLines().format(record))) == {"at", "level", "logger", "message"}

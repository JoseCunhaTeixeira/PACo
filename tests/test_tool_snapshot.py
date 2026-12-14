"""PACo's tools as a model is offered them (their names, descriptions, arguments and annotations)
are the ones reviewed: a change to one is reviewed, then the snapshot written anew with
PACO_TOOLS_REVIEWED=1."""

import json
import os
from pathlib import Path

import anyio

from paco import server

SNAPSHOT = Path(__file__).parent / "references" / "tools.json"
# Set once a change to the tools is reviewed: the test writes the snapshot anew.
REVIEWED_VARIABLE = "PACO_TOOLS_REVIEWED"
# What a tool says to a model and the host: its output's schema the model is not given.
OFFERED = {"name", "description", "input_schema", "annotations"}


def test_the_tools_are_the_ones_reviewed() -> None:
    tools = sorted(anyio.run(server.server.list_tools), key=lambda tool: tool.name)
    current = [
        tool.model_dump(mode="json", by_alias=True, exclude_none=True, include=OFFERED)
        for tool in tools
    ]

    if os.environ.get(REVIEWED_VARIABLE) == "1":
        SNAPSHOT.write_text(json.dumps(current, indent=2, ensure_ascii=False) + "\n", "utf-8")
    assert current == json.loads(SNAPSHOT.read_text(encoding="utf-8")), (
        f"The tools changed: run with {REVIEWED_VARIABLE}=1 once the change is reviewed."
    )

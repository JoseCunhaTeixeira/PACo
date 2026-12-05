"""The old workflow and agent are gone: their packages, and the old host's scope, plans and
answer forms; the chat's server is a frame, without tools or resources until the new workflow's
come."""

import asyncio
import importlib.util

import pytest

from paco import server

OLD = [
    "paco.qc",
    "paco.autonomous",
    "paco.evaluation",
    "paco.inversion",
    "paco.jobs",
    "paco.adaptive",
    "paco.choices",
    "paco.examples",
    "paco.call",
    "paco.inspection",
    "paco.quality",
    "paco.modes",
    "paco.runs",
    "paco.agent.scope",
    "paco.agent.answer",
    "paco.agent.runs",
    "paco.agent.host",
    "paco.agent.terminal",
    "paco.agent.trace",
]


@pytest.mark.parametrize("name", OLD)
def test_the_old_workflow_is_gone(name: str) -> None:
    assert importlib.util.find_spec(name) is None


def test_the_chat_s_server_has_no_tools_and_no_resources() -> None:
    assert asyncio.run(server.server.list_tools()) == []
    assert asyncio.run(server.server.list_resources()) == []
    assert asyncio.run(server.server.list_resource_templates()) == []

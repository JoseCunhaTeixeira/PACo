"""The old workflow and agent are gone: their packages, and the old host's scope, plans and
answer forms; the model clients' forms, image check and vision; the chat's server is a frame,
without tools or resources until the new workflow's come."""

import asyncio
import importlib.util
import inspect

import pytest

from paco import server
from paco.llm import protocol
from paco.llm.claude import AnthropicChat
from paco.llm.model import OpenAIChat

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
    "paco.agent.model",
]


@pytest.mark.parametrize("name", OLD)
def test_the_old_workflow_is_gone(name: str) -> None:
    assert importlib.util.find_spec(name) is None


@pytest.mark.parametrize("client", [OpenAIChat, AnthropicChat])
def test_the_model_clients_only_reply(client: type) -> None:
    # The old host's forms, its check that a model sees images, the switch keeping images from a
    # text model and its several calls a reply: the chat asks a reply to the conversation alone.
    assert not hasattr(client, "fill") and not hasattr(client, "takes_images")
    asked = {*inspect.signature(client).parameters, *inspect.signature(client.__call__).parameters}
    assert not {"vision", "parallel"} & asked
    assert not hasattr(protocol, "Filled")


def test_the_chat_s_server_has_no_tools_and_no_resources() -> None:
    assert asyncio.run(server.server.list_tools()) == []
    assert asyncio.run(server.server.list_resources()) == []
    assert asyncio.run(server.server.list_resource_templates()) == []

"""The old workflow and agent are gone: their packages, and the old host's scope, plans and
answer forms; the model clients' forms, image check and vision; the chat's server has no
resources. The workflow that chose the dispersion images is gone too: the assistant asks the user
(paco.assistant)."""

import asyncio
import importlib.util
import inspect
from pathlib import Path

import pytest

from paco import server
from paco.llm import protocol
from paco.llm.claude import AnthropicChat
from paco.llm.model import OpenAIChat

OLD = [
    "paco.qc",
    "paco.autonomous",
    "paco.inversion",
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


def test_paco_workflow_is_gone() -> None:
    assert importlib.util.find_spec("paco.workflow") is None
    sources = Path(__file__).parents[1] / "src" / "paco"
    assert not [path for path in sources.rglob("*.py") if "paco.workflow" in path.read_text()]


@pytest.mark.parametrize("client", [OpenAIChat, AnthropicChat])
def test_the_model_clients_only_reply(client: type) -> None:
    # The old host's forms, its check that a model sees images, the switch keeping images from a
    # text model and its several calls a reply: the chat asks a reply to the conversation alone.
    assert not hasattr(client, "fill") and not hasattr(client, "takes_images")
    asked = {*inspect.signature(client).parameters, *inspect.signature(client.__call__).parameters}
    assert not {"vision", "parallel"} & asked
    assert not hasattr(protocol, "Filled")


def test_the_chat_s_server_has_no_resources() -> None:
    assert asyncio.run(server.server.list_resources()) == []
    assert asyncio.run(server.server.list_resource_templates()) == []

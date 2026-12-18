"""The model's client, made from the settings: Claude through
Anthropic's own client (paco.llm.claude); the others through the client of OpenAI's chat API
(paco.llm.model), in the dialect each takes: OpenAI's, Gemini's, Mistral's, or a server's (vLLM,
Ollama, LM Studio, OpenRouter, a company's gateway). Both are PACo's ChatModel. And why the model
the settings name does not answer (`unanswered`), for the person who set it."""

import anthropic
from anthropic import AsyncAnthropic
from openai import APIConnectionError, APIStatusError, AsyncOpenAI, OpenAI
from pydantic import SecretStr

from paco.llm.claude import AnthropicChat
from paco.llm.model import PROBE, Dialect, OpenAIChat
from paco.llm.protocol import RECONNECT_S, ChatModel
from paco.llm.settings import ModelSettings, Provider

# The address of a provider's API when the settings give none: OpenAI's and Anthropic's are their
# SDK's own.
ADDRESSES: dict[Provider, str] = {
    "gemini": "https://generativelanguage.googleapis.com/v1beta/openai/",
    "mistral": "https://api.mistral.ai/v1",
}
DIALECTS: dict[Provider, Dialect] = {
    "openai": "openai",
    "gemini": "gemini",
    "mistral": "plain",
    "server": "server",
}
# The providers' own APIs, as a person names them.
APIS: dict[Provider, str] = {
    "anthropic": "Anthropic's API",
    "openai": "OpenAI's API",
    "gemini": "Google's Gemini API",
    "mistral": "Mistral's API",
}
# What a provider's API refuses, by the status it answers a question about the model with: the
# key; the model, unknown to it; the request as made, as Gemini's refuses a key. Any other status
# is an answer: a key barred from the models' list alone (403, as OpenAI's restricted keys may
# be), a limit reached, the API overloaded, which the chat says if they last.
REFUSALS: dict[int, str] = {
    401: "{api} refused the API key ({error}). Set a valid one in the agent's settings.",
    404: "{api} does not know the model {model} ({error}). Choose another in the agent's settings.",
    400: "{api} refused the model's settings ({error}). Check the key and the model's name in the "
    "agent's settings.",
}


def connect(
    provider: Provider,
    model: str,
    api_key: SecretStr,
    base_url: str | None = None,
    *,
    reconnect_s: float = RECONNECT_S,
) -> AnthropicChat | OpenAIChat:
    """The client of `model` at `provider`'s API (at `base_url` when given), with `api_key`; a
    server refusing the connection asked again for `reconnect_s`. Its maker closes it (aclose)."""
    key = api_key.get_secret_value()
    if provider == "anthropic":
        client = AsyncAnthropic(api_key=key, base_url=base_url)
        # The prompt's fixed parts cached an hour on Anthropic's own API, which takes it.
        return AnthropicChat(client, model, reconnect_s=reconnect_s, hour=base_url is None)
    return OpenAIChat(
        AsyncOpenAI(base_url=base_url or ADDRESSES.get(provider), api_key=key),
        model,
        dialect=DIALECTS[provider],
        reconnect_s=reconnect_s,
    )


async def tried(chat: ChatModel) -> str:
    """The model's reply to a short question, without thinking: its provider, its name and the
    key given reach it. The client's error otherwise (a key refused, a model not there), which a
    settings page shows."""
    reply = await chat([{"role": "user", "content": PROBE}], [], thinking=False)
    return reply.content


def chat_model(
    settings: ModelSettings, *, reconnect_s: float = RECONNECT_S
) -> AnthropicChat | OpenAIChat:
    """A client of the model `settings` name (PACO_LLM_*); a server refusing the connection asked
    again for `reconnect_s`."""
    return connect(
        settings.llm_provider,
        settings.llm_model,
        settings.llm_api_key,
        settings.llm_base_url,
        reconnect_s=reconnect_s,
    )


def unanswered(settings: ModelSettings, wait_s: float) -> str | None:
    """Why the model `settings` name does not answer, for the person who set it, what to do
    said; None when it answers. Asked of its models API, which costs no token, as the model's
    client reaches it (its proxies, the system's certificates, as a company's gateway asks), within
    about `wait_s` seconds, half for the connection, half for the answer: at the address the
    settings give (a server's, or a proxy in front of a provider's API), any answer will do (a
    gateway may serve no model list, or guard it otherwise); a provider's own API must take the
    key and know the model (REFUSALS)."""
    key = settings.llm_api_key.get_secret_value()
    if settings.llm_base_url:
        try:
            with OpenAI(
                base_url=settings.llm_base_url, api_key=key, timeout=wait_s / 2, max_retries=0
            ) as server:
                server.models.list()
        except APIStatusError:
            return None
        except APIConnectionError as error:
            return (
                f"The model server at {settings.llm_base_url.rstrip('/')} does not answer "
                f"({_cause(error)}). Start it, or choose another model in the agent's settings."
            )
        return None
    provider, model = settings.llm_provider, settings.llm_model
    api = APIS.get(provider, provider)
    try:
        if provider == "anthropic":
            with anthropic.Anthropic(api_key=key, timeout=wait_s / 2, max_retries=0) as claude:
                claude.models.retrieve(model)
        else:
            with OpenAI(
                api_key=key, base_url=ADDRESSES.get(provider), timeout=wait_s / 2, max_retries=0
            ) as other:
                other.models.retrieve(model)
    except (anthropic.APIStatusError, APIStatusError) as error:
        said = REFUSALS.get(error.status_code)
        if said is None:
            return None
        return said.format(api=api, model=model, error=f"{type(error).__name__}: {error}")
    except (anthropic.APIConnectionError, APIConnectionError) as error:
        return (
            f"{api} does not answer ({_cause(error)}). Check this machine's connection, or choose "
            "another model in the agent's settings."
        )
    return None


def _cause(error: Exception) -> str:
    """What a failed connection says of its cause: its kind, and its message where it has one."""
    cause = error.__cause__ or error
    return f"{type(cause).__name__}: {cause}" if str(cause) else type(cause).__name__

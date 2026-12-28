"""Model providers: which model answers a request, and what happens when it fails.

A provider is a server with one model behind an OpenAI-compatible API, for
example a cloud service or llama.cpp on this machine. They are listed in .env:

    LLM_PROVIDER_ORDER=cloud,local    who is asked first, who is the fallback
    LLM_CLOUD_BASE_URL=...            the same three settings for every name
    LLM_CLOUD_MODEL=...
    LLM_CLOUD_API_KEY=...

An agent run makes several model requests: one to choose a tool, another to
write the answer from the tool's result. Each request goes its own way:

    run                  starts the agent with FailoverModel as its model
    FailoverModel        gets every model request of that run
    order_providers      lists whom to ask, skipping those that cool down
    the first provider
      answers            -> it also gets the turn's next requests
      429, 5xx, timeout  -> it cools down, the next provider gets the request
      401, 402, 403      -> the same: its key or its credits ran out
      any other error    -> the error is raised: the request is wrong

A turn is all the work on one client message, and trace_id is its id. Cooling
down means getting no requests for LLM_FAILOVER_COOLDOWN_SEC, so that a broken
provider doesn't slow down every request.
"""
from __future__ import annotations

import json
import os
import time
from collections.abc import AsyncIterator
from dataclasses import dataclass, replace
from typing import Any

import httpx2
from agents import (
    Agent,
    AgentOutputSchemaBase,
    Handoff,
    Model,
    ModelResponse,
    ModelSettings,
    ModelTracing,
    OpenAIChatCompletionsModel,
    RunConfig,
    Runner,
    RunResult,
    Tool,
    TResponseInputItem,
)
from agents.items import TResponseStreamEvent
from openai import APIConnectionError, APIError, APIStatusError, AsyncOpenAI
from openai.types.responses.response_prompt_param import ResponsePromptParam

from api.inference import router
from api.inference.anonymizer import MaskedAsyncOpenAI, is_masking_on
from core import config
from core.config import ROOT
from core.logging import get_logger

logger = get_logger(__name__)

COOLDOWN_SEC = float(os.environ.get("LLM_FAILOVER_COOLDOWN_SEC", "60"))
# How long a client waits before a request gives up on a hung server. The local
# model needs up to about 30 seconds for its longest answers.
REQUEST_TIMEOUT_SEC = 60
# Google's documented signature for tool calls that Gemini didn't make itself.
GEMINI_PLACEHOLDER_SIGNATURE = "skip_thought_signature_validator"


@dataclass
class Provider:
    """An OpenAI-compatible endpoint and the model it serves."""

    name: str
    model: str
    client: Any
    # The time.monotonic() value at which the provider gets requests again.
    cooldown_until: float = 0.0

    def is_live(self) -> bool:
        """Return whether the provider is not cooling down."""
        return time.monotonic() >= self.cooldown_until

    def cool_down(self) -> None:
        """Keep requests away from the provider for a while."""
        self.cooldown_until = time.monotonic() + COOLDOWN_SEC

    def describe(self) -> dict[str, str]:
        """Return what a run's manifest records about the provider."""
        return {"name": self.name, "model": self.model}


class NoProviderAvailableError(Exception):
    """Every provider failed the request."""


# The key is wrong or revoked, the credits ran out, the key has no right to the model.
ACCOUNT_ERROR_STATUSES = (401, 402, 403)

# In order of preference. Filled in place: other modules import the list itself.
PROVIDERS: list[Provider] = []
# Sticky routing: the provider each running turn is pinned to, by trace_id.
# Kept in this process's memory, so all calls of a turn must run in this process.
PROVIDER_NAME_BY_TRACE_ID: dict[str, str] = {}


async def use_google_key_header(request: httpx2.Request) -> None:
    """Move the API key to the only header Google's Agent Platform accepts it in."""
    if request.url.host.endswith("aiplatform.googleapis.com"):
        api_key = request.headers.pop("Authorization").removeprefix("Bearer ")
        request.headers["x-goog-api-key"] = api_key


def build_provider(*, name: str, base_url: str, model: str, api_key: str) -> Provider:
    """Return a provider whose client doesn't retry: the next provider gets the request."""
    client = AsyncOpenAI(
        base_url=base_url,
        api_key=api_key,
        # Otherwise a failing request would first be repeated on this provider.
        max_retries=0,
        http_client=httpx2.AsyncClient(
            trust_env=False,
            timeout=REQUEST_TIMEOUT_SEC,
            event_hooks={"request": [use_google_key_header]},
        ),
    )
    return Provider(name=name, model=model, client=client)


def setup_model_providers() -> list[Provider]:
    """Fill PROVIDERS from .env in the order of LLM_PROVIDER_ORDER; refuse an unknown ROUTING_MODE.

    The cloud's client masks personal data unless ANONYMIZE_CLOUD=0.
    """
    configured_providers = []
    for name in os.environ.get("LLM_PROVIDER_ORDER", "cloud,local").split(","):
        name = name.strip()
        prefix = f"LLM_{name.upper()}"
        base_url = os.environ.get(f"{prefix}_BASE_URL", "")
        model = os.environ.get(f"{prefix}_MODEL", "")
        if base_url and model:
            api_key = os.environ.get(f"{prefix}_API_KEY", "")
            provider = build_provider(name=name, base_url=base_url, model=model, api_key=api_key)
            # Only the cloud is outside the perimeter: the local model sees the data as is.
            if name == "cloud" and is_masking_on():
                client_names = [user.name for user in config.USERS.values() if user.role == "client"]
                provider.client = MaskedAsyncOpenAI(provider.client, client_names=client_names)
            configured_providers.append(provider)
    if not configured_providers:
        raise SystemExit("no model provider in .env: set LLM_CLOUD_* or LLM_LOCAL_*")
    # Checked once here: a typo would otherwise fail every turn's routing.
    routing_mode = os.environ.get("ROUTING_MODE", "off")
    if routing_mode not in router.ROUTING_MODES:
        raise SystemExit(f"ROUTING_MODE={routing_mode!r} in .env, expected one of {router.ROUTING_MODES}")
    PROVIDERS[:] = configured_providers
    PROVIDER_NAME_BY_TRACE_ID.clear()
    return PROVIDERS


def describe_model_settings() -> dict[str, Any]:
    """Return what decides which model answers a turn of this process, and how."""
    return {
        "provider_order": [provider.name for provider in PROVIDERS],
        "model_by_provider": {provider.name: provider.model for provider in PROVIDERS},
        "masked_providers": [provider.name for provider in PROVIDERS
                             if isinstance(provider.client, MaskedAsyncOpenAI)],
        "routing_mode": os.environ.get("ROUTING_MODE", "off"),
        "temperature": config.LLM_TEMPERATURE,
    }


def order_providers(trace_id: str) -> list[Provider]:
    """Return the providers to try for a turn's request, best first.

    With cloud,local in .env that is [cloud, local]. After the cloud fails it is
    [local] until the cooldown ends. A turn that local has answered keeps local
    first, so that one answer isn't written by two models.
    """
    # With every provider cooling down, trying them beats giving up at once:
    # a lone provider would otherwise refuse all requests after a single failure.
    candidates = [provider for provider in PROVIDERS if provider.is_live()] or PROVIDERS
    turn_provider_name = PROVIDER_NAME_BY_TRACE_ID.get(trace_id)
    # The sort is stable: the turn's provider comes first, the rest keep their order.
    return sorted(candidates, key=lambda provider: provider.name != turn_provider_name)


async def route_turn_by_track(
    trace_id: str, message: str, *, live_provider_names: list[str]
) -> router.Track | None:
    """Give the turn to its track's provider; return the track, None with ROUTING_MODE=off.

    The provider is put first for every model request of the turn, and a
    failing one still hands over to the next. When the track's provider
    doesn't answer, the turn goes to the first one that does; with none of
    them it keeps the order of PROVIDERS.
    """
    mode = os.environ.get("ROUTING_MODE", "off")
    if mode == "off":
        return None
    # The routing model runs on the local server: without it the rules choose.
    if mode == "prompt" and "local" not in live_provider_names:
        mode = "rule"
    track = await router.choose_track_in_mode(message, mode=mode)
    provider_name = router.PROVIDER_BY_TRACK[track]
    if provider_name not in live_provider_names:
        # A hung server would hold each request for the whole timeout before the next provider gets it.
        provider_name = next(iter(live_provider_names), "")
    if provider_name:
        PROVIDER_NAME_BY_TRACE_ID[trace_id] = provider_name
    logger.info("turn_routed", mode=mode, track=track, provider=provider_name)
    return track


def forget_turn_provider(trace_id: str) -> None:
    """Drop the provider a finished turn was pinned to."""
    PROVIDER_NAME_BY_TRACE_ID.pop(trace_id, None)


def get_release_version(provider: Provider) -> str:
    """Return the current release's version when that release runs on this provider, or ''."""
    try:
        versions = json.loads((ROOT / "versions.json").read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        # The version only labels the call, so an unreadable file doesn't fail the turn.
        logger.warning("model_version_unknown", file="versions.json", error=repr(error))
        return ""
    current_version = versions.get("current", "")
    current_release = versions.get("releases", {}).get(current_version, {})
    is_released_provider = current_release.get("provider", {}).get("name") == provider.name
    return current_version if is_released_provider else ""


def is_worth_switching(error: APIError) -> bool:
    """Return whether another provider may answer the request this one failed.

    It may when the provider is overloaded (429), broken (5xx), too slow or out
    of reach, or refuses our account. A bad request would fail there too.
    """
    if isinstance(error, APIStatusError):
        return error.status_code in (*ACCOUNT_ERROR_STATUSES, 429) or error.status_code >= 500
    # A timeout is an APIConnectionError too.
    return isinstance(error, APIConnectionError)


def sign_tool_calls_for_gemini(items: list[TResponseInputItem]) -> list[TResponseInputItem]:
    """Return the history with a signature on every tool call.

    Gemini signs its own calls and rejects a history with unsigned ones, such as
    the calls a local model made before it failed. The SDK sends signatures to
    Gemini only.
    """
    signed_items: list[Any] = []
    for item in items:
        if item.get("type") == "function_call":
            provider_data = {
                "thought_signature": GEMINI_PLACEHOLDER_SIGNATURE, **item.get("provider_data", {})
            }
            item = {**item, "provider_data": provider_data}
        signed_items.append(item)
    return signed_items


class FailoverModel(Model):
    """The model of one agent run: each request goes to the first provider that answers.

    The Agents SDK calls get_response for each request and doesn't know that
    there are several providers behind it. Switching per request matters:
    rerunning the whole agent would repeat its tool calls and could create a
    second confirmation card.
    """

    def __init__(self, trace_id: str) -> None:
        self.trace_id = trace_id
        self.last_provider = order_providers(trace_id)[0]

    async def get_response(
        self,
        system_instructions: str | None,
        input: str | list[TResponseInputItem],  # the SDK passes it by name
        model_settings: ModelSettings,
        tools: list[Tool],
        output_schema: AgentOutputSchemaBase | None,
        handoffs: list[Handoff],
        tracing: ModelTracing,
        *,
        previous_response_id: str | None,
        conversation_id: str | None,
        prompt: ResponsePromptParam | None,
    ) -> ModelResponse:
        """Return the answer of the first provider that gives one."""
        if isinstance(input, list):
            input = sign_tool_calls_for_gemini(input)
        last_error: APIError | None = None
        for provider in order_providers(self.trace_id):
            model = OpenAIChatCompletionsModel(
                model=provider.model, openai_client=provider.client
            )
            try:
                response = await model.get_response(
                    system_instructions,
                    input,
                    model_settings,
                    tools,
                    output_schema,
                    handoffs,
                    tracing,
                    previous_response_id=previous_response_id,
                    conversation_id=conversation_id,
                    prompt=prompt,
                )
            except APIError as error:
                if not is_worth_switching(error):
                    raise
                provider.cool_down()
                logger.warning("provider_failed", provider=provider.name, error=repr(error))
                last_error = error
                continue
            self.last_provider = provider
            if self.trace_id:
                PROVIDER_NAME_BY_TRACE_ID[self.trace_id] = provider.name
            return response
        raise NoProviderAvailableError("every provider failed") from last_error

    def stream_response(self, *args: Any, **kwargs: Any) -> AsyncIterator[TResponseStreamEvent]:
        """Not supported: the app runs agents without streaming."""
        raise NotImplementedError("FailoverModel doesn't stream")


async def run(
    agent: Agent,
    run_input: str | list[TResponseInputItem],
    *,
    trace_id: str = "",
) -> tuple[RunResult, Provider]:
    """Run an agent; return the result and the provider that answered last."""
    model = FailoverModel(trace_id)
    result = await Runner.run(
        replace(agent, model=model), run_input, run_config=RunConfig(tracing_disabled=True)
    )
    return result, model.last_provider

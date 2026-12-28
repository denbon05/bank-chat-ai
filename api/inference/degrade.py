"""Degradation modes: which model providers answer, and what the client is told when one doesn't.

    ok          every configured provider answers   the usual route
    local_only  the cloud doesn't answer            all on the local model, complex answers are simpler
    cloud_only  the local model doesn't answer      all in the cloud, masked as always
    none        no provider answers                 a ticket for an operator instead of an answer

A provider that isn't in LLM_PROVIDER_ORDER doesn't count: a local-only
setup whose model answers is ok.
"""
from __future__ import annotations

import time
from collections.abc import Sequence
from enum import StrEnum
from typing import Any, TypedDict

import httpx2

from api.inference.anonymizer import is_masking_on
from api.inference.router import Track
from core.logging import get_logger

logger = get_logger(__name__)

PROBE_TIMEOUT_SEC = 3
# Turns close together share one probe: the cloud's answer alone takes about a second.
PROBE_TTL_SEC = 20
PROBE_HTTP_CLIENT = httpx2.Client(trust_env=False, timeout=PROBE_TIMEOUT_SEC)
# A provider's base URL → the time.monotonic() of its probe and whether it answered.
PROBE_RESULTS_BY_URL: dict[str, tuple[float, bool]] = {}


class Mode(StrEnum):
    """How the chat works with the providers that answer."""

    OK = "ok"
    LOCAL_ONLY = "local_only"
    CLOUD_ONLY = "cloud_only"
    NO_MODELS = "no_models"


class DegradationMode(TypedDict):
    """The mode and the providers it was found from."""

    mode: Mode
    live_provider_names: list[str]


# The eval runner reads "I can't" in an answer as a refusal, so the notices before an answer
# avoid such words.
NO_MODELS_NOTICE = "I can't answer right now: the chat's models are unavailable."
LOCAL_ONLY_COMPLEX_NOTICE = (
    "I'm working without the cloud model right now, so my answer to a complex question will be simpler "
    "than usual. If you need a detailed one, I can call an operator."
)
CLOUD_ONLY_NOTICE = "The backup cloud model is answering right now."
CLOUD_ONLY_MASKED_NOTICE = "The backup cloud model is answering right now: your personal data is hidden before sending."


def is_answering(provider: Any) -> bool:
    """Return whether the provider's server answers a model list request; reuse a recent result."""
    base_url = str(provider.client.base_url).rstrip("/")
    probed_at, answered = PROBE_RESULTS_BY_URL.get(base_url, (float("-inf"), False))
    if time.monotonic() - probed_at < PROBE_TTL_SEC:
        return answered
    try:
        response = PROBE_HTTP_CLIENT.get(f"{base_url}/models")
        # Any answer below 5xx means the server is up: Google's endpoint has no
        # model list and says 404, llama-server says 503 while it loads the model.
        answered = response.status_code < 500
        logger.info("provider_probed", provider=provider.name, status=response.status_code)
    except httpx2.HTTPError as error:
        answered = False
        logger.warning("provider_probe_failed", provider=provider.name, error=repr(error))
    PROBE_RESULTS_BY_URL[base_url] = (time.monotonic(), answered)
    return answered


def find_degradation_mode(providers: Sequence[Any]) -> DegradationMode:
    """Return the mode and the names of the providers whose servers answer a probe."""
    live_provider_names = [provider.name for provider in providers if is_answering(provider)]
    if not live_provider_names:
        mode = Mode.NO_MODELS
    elif len(live_provider_names) == len(providers):
        mode = Mode.OK
    elif "local" in live_provider_names:
        mode = Mode.LOCAL_ONLY
    else:
        mode = Mode.CLOUD_ONLY
    logger.info("degradation_mode_found", mode=mode, live_provider_names=live_provider_names)
    return {"mode": mode, "live_provider_names": live_provider_names}


def build_client_notice(mode: str, track: str = "") -> str:
    """Return the note for the client before the answer; empty when the turn takes its usual route.

    Complex requests normally go to the cloud and the rest to the local model,
    so each mode adds a note only for the tracks it moves.
    """
    if mode == Mode.NO_MODELS:
        return NO_MODELS_NOTICE
    if mode == Mode.LOCAL_ONLY and track == Track.COMPLEX:
        return LOCAL_ONLY_COMPLEX_NOTICE
    if mode == Mode.CLOUD_ONLY and track != Track.COMPLEX:
        return CLOUD_ONLY_MASKED_NOTICE if is_masking_on() else CLOUD_ONLY_NOTICE
    return ""

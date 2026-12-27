"""The journal of model calls in a real database, with a stub HTTP answer instead of a model."""
import asyncio
import json
from pathlib import Path

import httpx2
import pytest
from agents import Agent
from openai import AsyncOpenAI

from app.llm import run_logged
from core import db
from inference import providers

ANSWER = {
    "id": "1", "object": "chat.completion", "created": 0, "model": "stub",
    "choices": [{"index": 0, "finish_reason": "stop",
                 "message": {"role": "assistant", "content": "ok"}}],
    "usage": {"prompt_tokens": 12, "completion_tokens": 3, "total_tokens": 15},
}


def build_stub_provider() -> providers.Provider:
    """Return a provider whose server gives ANSWER to every request."""
    transport = httpx2.MockTransport(lambda request: httpx2.Response(200, json=ANSWER))
    client = AsyncOpenAI(base_url="http://stub/v1", api_key="none",
                         http_client=httpx2.AsyncClient(transport=transport))
    return providers.Provider(name="local", model="stub-model", client=client)


def test_model_call_leaves_one_row(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """The row says which provider, model and version answered the turn and for how many tokens."""
    monkeypatch.setattr(providers, "PROVIDERS", [build_stub_provider()])
    # The version is the current release's when that release runs on this provider.
    versions = {"current": "v1", "releases": {"v1": {"provider": {"name": "local"}}}}
    (tmp_path / "versions.json").write_text(json.dumps(versions), encoding="utf-8")
    monkeypatch.setattr(providers, "ROOT", tmp_path)

    asyncio.run(run_logged(Agent(name="planner"), "hi", trace_id="tr_stub"))

    rows = db.fetchall(
        "select agent, provider, model, model_version, input_tokens, output_tokens"
        " from llm_calls where trace_id = %s", ("tr_stub",),
    )
    assert rows == [{"agent": "local:planner", "provider": "local", "model": "stub-model",
                     "model_version": "v1", "input_tokens": 12, "output_tokens": 3}]

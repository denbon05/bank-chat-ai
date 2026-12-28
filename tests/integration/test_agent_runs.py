"""The journal of model calls in a real database, with a stub HTTP answer instead of a model."""
import asyncio
import json
from pathlib import Path

import pytest
from agents import Agent

from api.agents.agent_runs import run_and_record
from api.inference import providers
from core import db
from tests.integration.stubs import build_stub_provider


def test_model_call_leaves_one_row(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """The row says which provider, model and version answered the turn and for how many tokens."""
    provider = build_stub_provider("ok", input_tokens=12, output_tokens=3)
    monkeypatch.setattr(providers, "PROVIDERS", [provider])
    # The version is the current release's when that release runs on this provider.
    versions = {"current": "v1", "releases": {"v1": {"provider": {"name": "local"}}}}
    (tmp_path / "versions.json").write_text(json.dumps(versions), encoding="utf-8")
    monkeypatch.setattr(providers, "ROOT", tmp_path)

    asyncio.run(run_and_record(Agent(name="planner"), "hi", trace_id="tr_stub"))

    rows = db.fetchall(
        "select agent, provider, model, model_version, input_tokens, output_tokens"
        " from llm_calls where trace_id = %s", ("tr_stub",),
    )
    assert rows == [{"agent": "local:planner", "provider": "local", "model": "stub-model",
                     "model_version": "v1", "input_tokens": 12, "output_tokens": 3}]

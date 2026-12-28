"""The journals of the models' work: agent runs in llm_calls, tool calls in tool_calls."""
from __future__ import annotations

import json

from core import db


def record_llm_call(
    *,
    trace_id: str | None,
    agent: str,
    model: str,
    provider: str,
    model_version: str,
    input_tokens: int,
    output_tokens: int,
    latency_ms: int,
) -> None:
    """Record one agent run: who answered, for how many tokens and how fast."""
    db.execute(
        "insert into llm_calls(trace_id, agent, model, provider, model_version,"
        " input_tokens, output_tokens, latency_ms)"
        " values (%s, %s, %s, %s, %s, %s, %s, %s)",
        (trace_id, agent, model, provider, model_version, input_tokens, output_tokens, latency_ms),
    )


def record_tool_call(*, trace_id: str, tool: str, args: dict, outcome: str, latency_ms: int) -> None:
    """Record one tool call of a model with its arguments and outcome."""
    db.execute(
        "insert into tool_calls(trace_id, tool, args, outcome, latency_ms)"
        " values (%s, %s, %s, %s, %s)",
        (trace_id, tool, json.dumps(args, ensure_ascii=False)[:400], outcome, latency_ms),
    )

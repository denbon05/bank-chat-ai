"""Builds the agents and runs them; each finished run leaves a row in llm_calls."""
from __future__ import annotations

import json
import os
import re
import time
from datetime import datetime
from pathlib import Path

from agents import Agent, AgentOutputSchema, ModelSettings

from api.inference import get_release_version, run
from api.repositories import telemetry
from core import config
from core.logging import get_logger, shorten_for_log

logger = get_logger(__name__)


def build_agent(name: str, instructions: str, tools: list | None = None, output_type=None):
    """Return an agent; with output_type its answer is parsed into that pydantic model."""
    # Not a strict schema: that mode asks too much of small and local models.
    schema = AgentOutputSchema(output_type, strict_json_schema=False) if output_type else None
    return Agent(
        name=name,
        instructions=instructions,
        tools=list(tools or []),
        output_type=schema,
        model=config.MODEL_NAME,
        model_settings=ModelSettings(temperature=config.LLM_TEMPERATURE),
    )


def read_item_field(raw, key):
    return raw.get(key) if isinstance(raw, dict) else getattr(raw, key, None)


CAPTURED_RUN_COUNT = 0


def slugify(text: str) -> str:
    keep = re.sub(r"[^a-z0-9]+", "-", (text or "").lower()).strip("-")
    return keep[:40] or "call"


def save_run_texts(trace_id, agent_label, provider, task, result, latency_ms, usage) -> None:
    """Write a run with its texts to LLM_CAPTURE_DIR, if that is set."""
    # llm_calls keeps only counters, and a fine-tuning dataset needs the texts.
    out = os.environ.get("LLM_CAPTURE_DIR", "")
    if not out:
        return
    global CAPTURED_RUN_COUNT
    try:
        capture_dir = Path(out)
        capture_dir.mkdir(parents=True, exist_ok=True)
        CAPTURED_RUN_COUNT += 1
        final = result.final_output
        dump = getattr(final, "model_dump", None)
        payload = {
            "ts": datetime.now().isoformat(timespec="seconds"),
            "trace_id": trace_id,
            "agent": agent_label,
            "provider": provider.name,
            "model": provider.model,
            "input": task,
            "thread": result.to_input_list(),
            "final_output": dump() if dump and not isinstance(final, str) else final,
            "input_tokens": usage.input_tokens or 0,
            "output_tokens": usage.output_tokens or 0,
            "latency_ms": latency_ms,
        }
        name = f"{CAPTURED_RUN_COUNT:04d}_{trace_id or 'notrace'}_{slugify(agent_label)}.json"
        (capture_dir / name).write_text(
            json.dumps(payload, ensure_ascii=False, default=str), encoding="utf-8")
    except Exception as error:  # noqa: BLE001 — a failed capture must not break the turn
        logger.warning("capture_failed", agent=agent_label, error=repr(error))


async def run_and_record(agent, task, *, trace_id: str = ""):
    """Run an agent, record its provider, tokens and latency in llm_calls, and return the SDK's result."""
    t0 = time.perf_counter()
    result, provider = await run(agent, task, trace_id=trace_id)
    latency_ms = int((time.perf_counter() - t0) * 1000)

    usage = result.context_wrapper.usage
    save_run_texts(trace_id, f"{provider.name}:{agent.name}", provider, task, result, latency_ms, usage)
    telemetry.record_llm_call(
        trace_id=trace_id or None, agent=f"{provider.name}:{agent.name}", model=provider.model,
        provider=provider.name, model_version=get_release_version(provider),
        input_tokens=usage.input_tokens or 0, output_tokens=usage.output_tokens or 0, latency_ms=latency_ms,
    )
    logger.info(
        "agent_finished", agent=agent.name, provider=provider.name, latency_ms=latency_ms,
        input_tokens=usage.input_tokens, output_tokens=usage.output_tokens,
    )
    logger.debug(
        "agent_text", agent=agent.name,
        input=shorten_for_log(task if isinstance(task, str) else task[-1].get("content")),
        output=shorten_for_log(result.final_output),
    )
    return result


async def run_agent(agent, task: str, *, trace_id: str = "") -> dict:
    """Run an agent and return its report, its tool calls with their results, and the seconds it took."""
    t0 = time.perf_counter()
    result = await run_and_record(agent, task, trace_id=trace_id)

    outputs = {}
    for item in result.new_items:
        if item.type == "tool_call_output_item":
            outputs[read_item_field(item.raw_item, "call_id")] = item.output

    tools = []
    for item in result.new_items:
        if item.type != "tool_call_item":
            continue
        call_id = read_item_field(item.raw_item, "call_id")
        args = read_item_field(item.raw_item, "arguments")
        if isinstance(args, str):
            try:
                args = json.loads(args) if args.strip() else {}
            except (TypeError, ValueError):
                args = {"raw": args[:80]}
        output = outputs.get(call_id)
        if isinstance(output, str):
            try:
                output = json.loads(output)
            except (TypeError, ValueError):
                pass
        tools.append(
            {
                "tool": item.tool_name or read_item_field(item.raw_item, "name"),
                "args": args or {},
                "result": output,
            }
        )

    report = result.final_output
    if not isinstance(report, str):
        report = json.dumps(report, ensure_ascii=False, default=str)
    return {"report": report, "tools": tools, "seconds": time.perf_counter() - t0}

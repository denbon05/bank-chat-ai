"""Prints the tokens, the latency and the cost of the recent agent runs, per model."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from core import config, db  # config loads .env, as the api does
from scripts.markdown_table import format_markdown_table


def find_percentile(values: list[float], percent: int) -> float:
    """The value at this percent of the sorted list, rounded down; 0 without values."""
    ordered = sorted(values)
    return ordered[int(percent / 100 * (len(ordered) - 1))] if ordered else 0.0


def calculate_tokens_cost(*, provider: str, input_tokens: float, output_tokens: float) -> float:
    """What the tokens cost, USD: the cloud's input and output prices, or the local price of a token."""
    if provider == "cloud":
        return (input_tokens * config.LLM_CLOUD_PRICE_IN_USD_PER_1M
                + output_tokens * config.LLM_CLOUD_PRICE_OUT_USD_PER_1M) / 1e6
    return (input_tokens + output_tokens) * config.LLM_LOCAL_PRICE_USD_PER_1M / 1e6


def report(hours: float) -> None:
    """Print the agent runs of the last hours per provider and model: count, tokens, latency, cost."""
    # A row of llm_calls is one agent run, which may make several model requests.
    call_rows = db.fetchall(
        "select provider, model, coalesce(input_tokens, 0) as input_tokens,"
        " coalesce(output_tokens, 0) as output_tokens, latency_ms from llm_calls"
        " where ts > now() - make_interval(secs => %s * 3600)",
        (hours,),
    )
    if not call_rows:
        print(f"no agent runs in the last {hours:g} h")
        return
    call_rows_by_model: dict[tuple[str, str], list[dict]] = {}
    for call_row in call_rows:
        call_rows_by_model.setdefault((call_row["provider"], call_row["model"]), []).append(call_row)

    print(f"agent runs of the last {hours:g} h\n")
    table_rows = []
    total_cost = 0.0
    for (provider, model), model_call_rows in sorted(call_rows_by_model.items()):
        input_tokens = sum(call_row["input_tokens"] for call_row in model_call_rows)
        output_tokens = sum(call_row["output_tokens"] for call_row in model_call_rows)
        latencies_ms = [call_row["latency_ms"] for call_row in model_call_rows
                        if call_row["latency_ms"] is not None]
        cost = calculate_tokens_cost(
            provider=provider, input_tokens=input_tokens, output_tokens=output_tokens)
        total_cost += cost
        table_rows.append([provider, model, str(len(model_call_rows)), str(input_tokens), str(output_tokens),
                           f"{find_percentile(latencies_ms, 50):.0f}",
                           f"{find_percentile(latencies_ms, 95):.0f}", f"{cost:.4f}"])
    header = ["provider", "model", "agent runs", "in tokens", "out tokens", "p50, ms", "p95, ms", "cost, USD"]
    print("\n".join(format_markdown_table(header, table_rows, text_column_count=2)))
    print(f"\ntotal cost: {total_cost:.4f} USD")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--hours", type=float, default=24, help="how far to look back; a day by default")
    report(parser.parse_args().hours)


if __name__ == "__main__":
    main()

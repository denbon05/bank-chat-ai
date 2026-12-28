"""Measures a model provider: time to the first token (TTFT), tokens per second and the server's memory."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import subprocess
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import httpx2 as httpx
import psutil
from dotenv import load_dotenv
from openai import AsyncOpenAI
from openai.types.chat import ChatCompletionMessageParam

from api.inference.providers import use_google_key_header

load_dotenv(ROOT / ".env")

if sys.stdout.encoding and sys.stdout.encoding.lower() not in ("utf-8", "utf8"):
    # The encoding of a Windows console may have no "→" and "×", and printing them would fail.
    sys.stdout.reconfigure(encoding="utf-8")  # pyright: ignore[reportAttributeAccessIssue]

GEN_TEMPERATURE = 0.1
GEN_MAX_TOKENS = 512

SERVER_PROC_NAMES = {"llama-server", "llama-server.exe", "ollama", "ollama.exe",
                     "LM Studio", "LM Studio.exe", "llama.cpp", "vllm"}

BENCH_DIR = ROOT / "runs" / "bench"


def _provider_config(cloud: bool) -> tuple[str, str, str, str]:
    """Return the base URL, API key, model and name of the measured provider."""
    if cloud:
        return (
            os.environ.get("LLM_CLOUD_BASE_URL", ""),
            os.environ.get("LLM_CLOUD_API_KEY", "none"),
            os.environ.get("LLM_CLOUD_MODEL", ""),
            "cloud",
        )
    return (
        os.environ.get("LLM_LOCAL_BASE_URL", os.environ.get("LLM_BASE_URL", "")),
        os.environ.get("LLM_LOCAL_API_KEY", "none"),
        os.environ.get("LLM_LOCAL_MODEL", os.environ.get("LLM_MODEL", "")),
        "local",
    )


def fmt(x: float | None, nd=2) -> str:
    return f"{x:.{nd}f}" if x is not None else "—"


def percentile(values: list[float], p: int) -> float:
    ordered = sorted(values)
    idx = int(p / 100 * (len(ordered) - 1))
    return ordered[idx]


async def measure_request(client: AsyncOpenAI, model: str, messages: list[ChatCompletionMessageParam]) -> dict:
    t0 = time.perf_counter()
    ttft_s = None
    chunks = 0
    usage_tokens = None
    stream = await client.chat.completions.create(
        model=model,
        messages=messages,
        temperature=GEN_TEMPERATURE,
        max_tokens=GEN_MAX_TOKENS,
        stream=True,
        stream_options={"include_usage": True},
    )
    async for chunk in stream:
        if chunk.usage:
            usage_tokens = chunk.usage.completion_tokens
        if not chunk.choices:
            continue
        delta = chunk.choices[0].delta
        # A reasoning model streams its reasoning first, in reasoning_content.
        text = delta.content or getattr(delta, "reasoning_content", None)
        if not text:
            continue
        if ttft_s is None:
            ttft_s = time.perf_counter() - t0
        chunks += 1
    t_end = time.perf_counter()
    # A chunk can hold several tokens: usage has the exact number, and without it
    # the number of chunks is an estimate.
    out_tokens = usage_tokens or chunks
    if out_tokens == 0 or ttft_s is None:
        return {"ttft_s": ttft_s, "tok_s": None, "out_tokens": out_tokens}
    return {"ttft_s": ttft_s, "tok_s": out_tokens / (t_end - t0), "out_tokens": out_tokens}


def _num_gb(value) -> float | None:
    """Return a GPU tool's memory value in GB, or None if it isn't a number."""
    if isinstance(value, (int, float)):
        num = float(value)
        # A number without a unit: rocm-smi gives bytes, and megabytes are never this large.
        return num / 1024 ** 3 if num > 10 ** 7 else num / 1024
    m = re.match(r"^([\d.]+)\s*(mib|mb|gb|b)?", str(value).strip().lower())
    if not m:
        return None
    num, unit = float(m.group(1)), m.group(2) or ""
    if unit in ("", "b"):
        return num / 1024 ** 3
    if unit in ("mib", "mb"):
        return num / 1024
    return num


def _vram_json_gb(out: str) -> float | None:
    """Return the first used-memory value in the JSON of rocm-smi or amd-smi, in GB."""
    data = json.loads(out)

    def walk(node):
        if isinstance(node, dict):
            for key, val in node.items():
                kl = str(key).lower()
                if "used" in kl and ("vram" in kl or "memory" in kl):
                    num = _num_gb(val)
                    if num is not None:
                        return num
                num = walk(val)
                if num is not None:
                    return num
        elif isinstance(node, list):
            for item in node:
                num = walk(item)
                if num is not None:
                    return num
        return None

    return walk(data)


# NVIDIA's tool, then AMD's two: the first that answers is this machine's.
VRAM_PROBES = [
    (["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
     lambda out: int(out.strip().splitlines()[0]) / 1024),
    (["rocm-smi", "--showmeminfo", "vram", "--json"], _vram_json_gb),
    (["amd-smi", "metric", "--vram-used", "--json"], _vram_json_gb),
]


def _run_probe(cmd: list[str], parse) -> float | None:
    """Return the GPU memory the tool reports, in GB, or None if it is missing or fails."""
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=5, check=False)
        if out.returncode != 0 or not out.stdout.strip():
            return None
        return parse(out.stdout)
    except (OSError, subprocess.TimeoutExpired, ValueError, TypeError,
            KeyError, IndexError):
        return None


def probe_memory() -> dict:
    """Return the RAM of the model servers and the used GPU memory (VRAM), in GB."""
    ram_gb = 0.0
    for proc in psutil.process_iter(["name", "cmdline", "memory_info"]):
        try:
            # The embedding server is a llama-server too, but not the one measured.
            if proc.info["name"] in SERVER_PROC_NAMES and "--embedding" not in (proc.info["cmdline"] or []):
                ram_gb += proc.info["memory_info"].rss / (1024 ** 3)
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    vram_gb = None
    for cmd, parse in VRAM_PROBES:
        vram_gb = _run_probe(cmd, parse)
        if vram_gb is not None:
            break
    return {"ram_gb": ram_gb, "vram_gb": vram_gb}


def load_suite() -> tuple[str, list[str]]:
    suite = json.loads((ROOT / "scripts" / "bench_prompts.json").read_text(encoding="utf-8"))
    return suite["system"], suite["prompts"]


def build_messages(system: str, prompt: str) -> list[ChatCompletionMessageParam]:
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": prompt},
    ]


@dataclass
class Record:
    client: int
    turn: int
    prompt: str = ""
    ttft_s: float | None = None
    tok_s: float | None = None
    out_tokens: int = 0


@dataclass
class Result:
    records: list[Record] = field(default_factory=list)
    memory: list[dict] = field(default_factory=list)


async def run_client(client: AsyncOpenAI, model: str, system: str, prompts: list[str],
                     client_id: int, turns: int, result: Result) -> None:
    for turn in range(1, turns + 1):
        prompt = prompts[(client_id + turn - 1) % len(prompts)]
        rec = Record(client=client_id, turn=turn, prompt=prompt)
        m = await measure_request(client, model, build_messages(system, prompt))
        rec.ttft_s, rec.tok_s, rec.out_tokens = m["ttft_s"], m["tok_s"], m["out_tokens"]
        result.records.append(rec)
        state = "ok" if rec.tok_s else "FAIL"
        print(f"  client {client_id} turn {turn}: ttft={fmt(rec.ttft_s, 3)}s  "
              f"{fmt(rec.tok_s)} tokens/s  ({state})")


async def main_async(args: argparse.Namespace) -> int:
    base_url, api_key, model, provider_name = _provider_config(args.cloud)
    if not base_url or not model:
        print("no provider in .env: set LLM_LOCAL_* (or LLM_CLOUD_* for --cloud)")
        return 1

    system, prompts = load_suite()
    client = AsyncOpenAI(
        base_url=base_url, api_key=api_key or "none", timeout=300,
        http_client=httpx.AsyncClient(
            trust_env=False, timeout=300, event_hooks={"request": [use_google_key_header]}
        ),
    )
    result = Result()

    print(f"endpoint: {base_url}   model: {model}   clients: {args.clients}   turns: {args.turns}")
    if args.warmup:
        print("warm-up (not measured)…")
        await measure_request(client, model, build_messages(system, prompts[0]))

    result.memory.append(probe_memory())
    print("measuring:")
    t0 = time.perf_counter()
    await asyncio.gather(*(run_client(client, model, system, prompts, i, args.turns, result)
                           for i in range(1, args.clients + 1)))
    wall = time.perf_counter() - t0
    result.memory.append(probe_memory())

    ttfts = [r.ttft_s for r in result.records if r.ttft_s is not None]
    tokss = [r.tok_s for r in result.records if r.tok_s is not None]
    ram = max((m.get("ram_gb") or 0) for m in result.memory)
    vram = max((m.get("vram_gb") or 0) for m in result.memory)

    artifact = {
        "label": args.label,
        "provider": provider_name,
        # The host only: the rest of a cloud address can hold the account's project id.
        "endpoint": urlsplit(base_url).netloc,
        "model": model,
        "date": datetime.now().isoformat(timespec="seconds"),
        "clients": args.clients,
        "turns": args.turns,
        "ttft_p50_s": percentile(ttfts, 50) if ttfts else None,
        "ttft_p95_s": percentile(ttfts, 95) if ttfts else None,
        "tok_s_avg": sum(tokss) / len(tokss) if tokss else None,
        "wall_s": wall,
        "ram_gb": ram or None,
        "vram_gb": vram,
        "records": [vars(r) for r in result.records],
    }
    BENCH_DIR.mkdir(parents=True, exist_ok=True)
    out_file = BENCH_DIR / f"{args.label}.json"
    out_file.write_text(json.dumps(artifact, ensure_ascii=False, indent=2), encoding="utf-8")

    print()
    print(f"label: {args.label} → {out_file.relative_to(ROOT)}")
    print("| metric | value |")
    print("|---|---|")
    print(f"| provider | {provider_name} ({model}) |")
    print(f"| clients × turns | {args.clients} × {args.turns} |")
    print(f"| TTFT p50, s | {fmt(artifact['ttft_p50_s'], 3)} |")
    print(f"| TTFT p95, s | {fmt(artifact['ttft_p95_s'], 3)} |")
    print(f"| tokens/s, average of the requests | {fmt(artifact['tok_s_avg'])} |")
    print(f"| time from start to end, s | {fmt(wall)} |")
    print(f"| RAM of the server, GB | {fmt(ram or None)} |")
    print(f"| VRAM, GB | {fmt(vram or None)} |")
    return 0


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--clients", type=int, default=1, help="clients that ask at the same time")
    parser.add_argument("--turns", type=int, default=2, help="requests of each client")
    parser.add_argument("--warmup", type=int, default=1, help="send one request before the measuring; 0 turns it off")
    parser.add_argument("--label", default="run", help="name of the result file in runs/bench")
    parser.add_argument("--cloud", action="store_true",
                        help="measure the cloud provider, LLM_CLOUD_*, instead of the local one")
    args = parser.parse_args()
    raise SystemExit(asyncio.run(main_async(args)))


if __name__ == "__main__":
    main()

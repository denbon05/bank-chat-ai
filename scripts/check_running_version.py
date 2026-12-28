"""Checks that what runs is the released version, the current one in versions.json."""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from collections.abc import Coroutine
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import httpx2 as httpx

from core import db  # its config loads .env, as the api does
from evals import stack_client
from evals.run_evals import hash_layer_components, read_llama_server_settings, run_smoke_evals
from scripts.release import compute_file_sha256, resolve_from_root

VERSIONS_FILE = ROOT / "versions.json"
FAILED_CHECK_NAMES: list[str] = []


def report_check_result(name: str, *, passed: bool, detail: str = "") -> None:
    """Print one line with the check's result, and remember the check if it failed."""
    print(f"[{'ok ' if passed else 'FAIL'}] {name} {detail}")
    if not passed:
        FAILED_CHECK_NAMES.append(name)


def describe_setting_mismatches(*, proven: dict, live: dict) -> list[str]:
    """Return a line for every live setting that differs from the one the release's run had."""

    def comparable(name: str, value: object) -> object:
        # One file may be given to the server by a relative or an absolute path.
        return resolve_from_root(str(value)) if name == "server_model_file" and value else value

    return [f"{name}: {proven.get(name)} in the run, {live_value} now"
            for name, live_value in live.items()
            if comparable(name, proven.get(name)) != comparable(name, live_value)]


async def read_api_settings() -> dict:
    """Return how the running api chooses the model of a turn."""
    async with stack_client.build_http_client() as http_client:
        return await stack_client.get_model_settings(http_client)


def check_settings_match_release_run(name: str, settings_request: Coroutine[Any, Any, dict], *,
                                     proven: dict, run: str) -> None:
    """Check that the settings are now the ones the release's run had."""
    try:
        live_settings = asyncio.run(settings_request)
    except (httpx.HTTPError, ValueError) as error:
        report_check_result(name, passed=False, detail=f"can't read the running settings: {error!r}")
        return
    mismatches = describe_setting_mismatches(proven=proven, live=live_settings)
    report_check_result(name, passed=not mismatches, detail="; ".join(mismatches) or f"as in {run}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-smoke-evals", action="store_true",
                        help="leave out the smoke evals, for a quick check")
    args = parser.parse_args()

    versions = json.loads(VERSIONS_FILE.read_text(encoding="utf-8"))
    current = versions["current"]
    release = versions["releases"][current]
    model_name = release["model"]
    model = versions["models"][model_name]
    print(f"released version: {current} ({model_name}, rev {release['git_rev']})\n")

    model_path = resolve_from_root(model["path"])
    if model_path.exists():
        report_check_result("sha256_matches", passed=compute_file_sha256(model_path) == model["sha256"],
                            detail=model_path.name)
    else:
        report_check_result("model_file_exists", passed=False, detail=str(model_path))

    # The release's run is its proof: its manifest holds the prompts, the tools and the
    # settings that passed the gate.
    run = release["run"]
    manifest = json.loads((ROOT / run / "manifest.json").read_text(encoding="utf-8"))
    check_settings_match_release_run(
        "prompts_and_tools_match_run", hash_layer_components(), proven=manifest["layer"], run=run)
    # What the model server reports: its file, context and templates. A flag that changes
    # none of it, such as the thread count, passes unseen.
    server_url = os.environ.get("LLM_LOCAL_BASE_URL", "").rstrip("/").removesuffix("/v1")
    check_settings_match_release_run(
        "model_server_matches_run", read_llama_server_settings(server_url),
        proven=manifest["inference"], run=run)
    # The providers, their models, the routing and the masking.
    check_settings_match_release_run(
        "api_matches_run", read_api_settings(), proven=manifest["inference"], run=run)

    if not args.skip_smoke_evals:
        report_check_result("smoke_evals", passed=asyncio.run(run_smoke_evals()) == 0)

    # A call is labelled with the current version only when the release's own provider
    # answered it, so the newest call must have the label.
    last = db.fetchone("select model_version, provider from llm_calls order by id desc limit 1")
    if last is None:
        report_check_result("llm_calls_model_version", passed=False,
                            detail="llm_calls is empty: run the smoke evals")
    else:
        report_check_result(
            "llm_calls_model_version", passed=last["model_version"] == current,
            detail=f"llm_calls: {last['model_version'] or '(empty)'} from {last['provider']}, current {current}")

    print()
    if FAILED_CHECK_NAMES:
        print(f"failed checks: {len(FAILED_CHECK_NAMES)}, so {current} is not confirmed as the running version")
        raise SystemExit(1)
    print(f"the running version is {current}, as released")
    raise SystemExit(0)


if __name__ == "__main__":
    main()

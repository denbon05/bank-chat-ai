"""Checks that the version named current in versions.json is the one that answers."""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import httpx2 as httpx

from core import config  # noqa: F401 — loads .env, as the backend does
from evals.run_evals import read_llama_server_settings, run_smoke_evals
from scripts.release import compute_file_sha256, resolve_from_root

VERSIONS_FILE = ROOT / "versions.json"
FAILED_CHECK_NAMES: list[str] = []


def report_check_result(name: str, *, passed: bool, detail: str = "") -> None:
    """Print one line with the check's result, and remember the check if it failed."""
    print(f"[{'ok ' if passed else 'FAIL'}] {name} {detail}")
    if not passed:
        FAILED_CHECK_NAMES.append(name)


def is_same_server_setting(*, name: str, proven_value: object, live_value: object) -> bool:
    """Return whether a server setting is the one the release's run had."""
    if name == "server_model_file" and proven_value and live_value:
        # One file may be given to the server by a relative or an absolute path.
        return resolve_from_root(str(proven_value)) == resolve_from_root(str(live_value))
    return proven_value == live_value


def check_server_settings_match_release_run(*, server_url: str, release: dict) -> None:
    """Check that the server runs with the settings the release's run had.

    A flag that changes nothing the server reports, such as the thread count,
    passes unseen; the smoke evals check behavior.
    """
    # The release's run is its proof: the run's manifest holds the settings of
    # the server that passed the gate, as that server reported them.
    run_manifest_path = ROOT / release.get("run", "") / "manifest.json"
    try:
        run_manifest = json.loads(run_manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        report_check_result("server_settings_match_run", passed=False,
                            detail=f"can't read the manifest of the release's run, "
                                   f"{run_manifest_path}: {error!r}")
        return
    proven_settings = run_manifest.get("inference", {})

    # The same reader the runner used, asked now: what the running server
    # reports about its build, model file, context, templates, LoRA adapters
    # and sampling defaults.
    try:
        live_settings = asyncio.run(read_llama_server_settings(server_url))
    except (httpx.HTTPError, ValueError) as error:
        report_check_result("server_settings_match_run", passed=False,
                            detail=f"{server_url} doesn't report its settings "
                                   f"(it isn't running or isn't llama.cpp): {error!r}")
        return

    # Every setting that differs, with both values, so the line says what
    # changed: another llama.cpp build, another file, other flags.
    mismatches = [
        f"{name}: {proven_settings.get(name)} in the run, {live_value} on the server"
        for name, live_value in live_settings.items()
        if not is_same_server_setting(
            name=name, proven_value=proven_settings.get(name), live_value=live_value)
    ]
    report_check_result("server_settings_match_run", passed=not mismatches,
                        detail="; ".join(mismatches) or f"as in {release['run']}")

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-smoke-evals", action="store_true",
                        help="leave out the smoke evals, for a quick check")
    args = parser.parse_args()

    data = json.loads(VERSIONS_FILE.read_text(encoding="utf-8"))
    current = data.get("current", "")
    if not current:
        print("versions.json has no current version: release one with scripts/release.py")
        raise SystemExit(1)
    release = data["releases"][current]
    print(f"current: {current} ({release.get('model')}, rev {release.get('git_rev')})\n")

    if release.get("model") == "cloud-baseline":
        print("a cloud version has no model file to check:")
        print("its proof is the gate its run passed and llm_calls.provider = cloud")
    else:
        model_key = release["model"]
        model = data.get("models", {}).get(model_key, {})
        path_str = model.get("path") or os.environ.get("LLM_LOCAL_MODEL_PATH", "")
        path = Path(path_str)
        if not path.exists():
            report_check_result("model_file_exists", passed=False, detail=str(path))
        else:
            report_check_result("sha256_matches", passed=compute_file_sha256(path) == model.get("sha256"),
                                detail=path.name)

        base_url = os.environ.get("LLM_LOCAL_BASE_URL", "").rstrip("/")
        try:
            with httpx.Client(trust_env=False, timeout=10) as client:
                r = client.get(f"{base_url}/models")
                ids = [m.get("id", "") for m in r.json().get("data", [])]
            report_check_result(
                "server_serves_model",
                passed=any(model_key in i or release["provider"]["model"] in i for i in ids),
                detail=f"{base_url} → {ids[:4]}")
        except Exception as error:  # noqa: BLE001 — a server that doesn't answer is a result too
            report_check_result("server_serves_model", passed=False, detail=repr(error)[:80])

        # Our check: the server's settings, the flags that change them included.
        check_server_settings_match_release_run(
            server_url=base_url.removesuffix("/v1"), release=release)

    # POST-QA: when a check above failed, print the two below as skipped and
    # stop: the version is already unconfirmed, and the smoke evals take half
    # a minute. Keep the checks above together, they explain each other.
    if not args.skip_smoke_evals:
        report_check_result("smoke_evals", passed=asyncio.run(run_smoke_evals()) == 0)

    # A call is labelled with the current version only when the release's own provider
    # answered it, so the newest call must have the label.
    from core import db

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
        print(f"check_version: failed checks: {len(FAILED_CHECK_NAMES)}, the version is not confirmed")
        raise SystemExit(1)
    print(f"check_version: released {current} = running {current}")
    raise SystemExit(0)


if __name__ == "__main__":
    main()

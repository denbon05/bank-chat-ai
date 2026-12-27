"""Makes an earlier version current again, commits the switch and runs the smoke evals."""
from __future__ import annotations

import argparse
import asyncio
import json
import subprocess
from datetime import datetime
from pathlib import Path

from evals.run_evals import run_smoke_evals

ROOT = Path(__file__).resolve().parent.parent
VERSIONS_FILE = ROOT / "versions.json"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("version", help="the version to go back to")
    args = parser.parse_args()

    data = json.loads(VERSIONS_FILE.read_text(encoding="utf-8"))
    target = data.get("releases", {}).get(args.version)
    if target is None:
        print(f"no version {args.version}, there are: {', '.join(data.get('releases', {}))}")
        raise SystemExit(1)
    previous = data.get("current", "")
    if args.version == previous:
        print(f"{args.version} is already current")
        raise SystemExit(0)

    # POST-QA: roll back the whole release, its tag's code and prompts too. Now
    # only the model and its launch flags change, while the code stays at HEAD.
    data["current"] = args.version
    data.setdefault("_rollbacks", []).append({
        "date": datetime.now().isoformat(timespec="seconds"),
        "from": previous,
        "to": args.version,
    })
    VERSIONS_FILE.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"current: {previous} → {args.version}")

    # Committed like a release: an uncommitted change would block the next one.
    try:
        commit = subprocess.run(
            ["git", "commit", "-m", f"rollback {previous} → {args.version}",
             "--", str(VERSIONS_FILE.relative_to(ROOT))],
            capture_output=True, text=True, cwd=ROOT, check=False,
        )
        committed = commit.returncode == 0
    except OSError:
        committed = False
    if not committed:
        print("versions.json is written, but the commit failed: commit it before the next release")

    if target.get("model") == "cloud-baseline":
        print("restart the api with LLM_PROVIDER_ORDER=cloud,local, then run make verify")
    else:
        print("restart the local server: python -m scripts.launch_local --check")
        print("and the api with LLM_PROVIDER_ORDER=local,cloud, then run make verify")

    # POST-QA: run these smoke evals after the restart, by restarting here: now
    # they reach the server of the version being rolled back from. Until then
    # `launch_local --check` after the restart confirms the rollback.
    print("confirming with the smoke evals…")
    if asyncio.run(run_smoke_evals()) == 0:
        print(f"the rollback to {args.version} is confirmed")
        raise SystemExit(0)
    print("smoke evals failed: the rollback is not confirmed, find out why the earlier version fails")
    raise SystemExit(1)


if __name__ == "__main__":
    main()

"""Releases a version: adds it to versions.json, commits it with the run that proves it, and tags it."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shlex
import subprocess
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from core import config  # noqa: F401 — loads .env, as the backend does
from evals.check_run import check_thresholds

VERSIONS_FILE = ROOT / "versions.json"
RUNS_LAST = ROOT / "runs" / "last"


def git_rev() -> str:
    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                             capture_output=True, text=True, cwd=ROOT, timeout=5, check=False)
    except (OSError, subprocess.SubprocessError):
        return "nogit"  # git isn't installed or doesn't answer
    return out.stdout.strip() or "nogit"


def git_dirty() -> bool:
    """Return whether anything outside runs/ is uncommitted."""
    # Not runs/: the release's own commit adds the run.
    out = subprocess.run(["git", "status", "--porcelain", "--", ".", ":(exclude)runs"],
                         capture_output=True, text=True, cwd=ROOT, check=False)
    return bool(out.stdout.strip())


def run_of_last() -> str:
    """Return the folder of the run that runs/last is a copy of, or ''."""
    try:
        name = json.loads((RUNS_LAST / "manifest.json").read_text(encoding="utf-8")).get("run", "")
    except (OSError, ValueError):
        return ""
    return f"runs/{name}" if name and (ROOT / "runs" / name).is_dir() else ""


def is_ignored_by_git(path: str) -> bool:
    """Return whether git ignores the path."""
    # Exit code 0: ignored, 1: not ignored, 128: no git at all.
    check_ignore = subprocess.run(["git", "check-ignore", "--quiet", path], cwd=ROOT, check=False)
    return check_ignore.returncode == 0


def check_run_for_release(*, run_dir: Path, head_rev: str) -> tuple[bool, str]:
    """Return whether the run may prove a release, and a line that says why.

    The run must pass the gate and be taken on the commit being released.
    """
    try:
        manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
        metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))["metrics"]
    except (OSError, ValueError, KeyError, TypeError):
        return False, "can't read runs/last: record a run first, make eval LABEL=<label>"
    # A run on uncommitted code carries "<rev>-dirty", so it fails here too.
    run_rev = manifest.get("git_rev", "")
    if run_rev != head_rev:
        return False, (f"the run was taken on {run_rev or '?'}, but HEAD is {head_rev}: "
                       "record a new run, make eval LABEL=<label>")
    if "outcome_pass" not in metrics:
        return False, "no outcome_pass in metrics.json: record a new run, make eval LABEL=<label>"
    gate_result = check_thresholds(run_dir)
    if gate_result["verdict"] != "pass":
        failed_lines = [line for line in gate_result["lines"] if line.startswith("FAIL")]
        return False, f"the run didn't pass the gate, see its report.md: {'; '.join(failed_lines)}"
    return True, (f"the run {manifest.get('run', '?')} passed the gate on {head_rev}: "
                  f"outcome_pass {metrics['outcome_pass']}")


def resolve_from_root(path: str | Path) -> Path:
    """Return the absolute path; a relative one counts from the repository root."""
    return (ROOT / path).resolve()


def describe_local_run_problem(*, model_path: Path, run_dir: Path) -> str:
    """Return why the run can't prove a release of the local model file, or ''."""
    try:
        manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return "can't read runs/last/manifest.json: record a new run, make eval LABEL=<label>"
    head = (manifest.get("provider") or {}).get("name", "")
    routing = (manifest.get("inference") or {}).get("routing_mode", "off")
    if head != "local" and routing not in ("rule", "prompt"):
        return (f"the run was answered by the first provider, {head or '?'}, without routing, and a local "
                "version needs a run of the local model: export LLM_PROVIDER_ORDER=local, restart "
                "the api, make eval LABEL=<label>")
    # The run proves the file its server had loaded: a release of another file
    # would borrow a proof that was never made for it.
    served_file = (manifest.get("inference") or {}).get("server_model_file") or ""
    if not served_file:
        return ("the run's manifest names no model file, which only llama-server reports: "
                "record a run on llama-server")
    if resolve_from_root(served_file) != resolve_from_root(model_path):
        return (f"the run was taken on {served_file}, but the release is of {model_path}: "
                "record a run on the released file")
    return ""


def compute_file_sha256(path: Path) -> str:
    """Return the file's sha256 in hex."""
    with path.open("rb") as model_file:
        # file_digest reads the file in chunks: a GGUF weighs gigabytes.
        return hashlib.file_digest(model_file, "sha256").hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("version", help="for example v0.2")
    parser.add_argument("--local", action="store_true",
                        help="release the local model, with its file's sha256 and its launch flags")
    parser.add_argument("--status", default="candidate", help="baseline | candidate | stable")
    parser.add_argument("--notes", default="", help="what is new, for versions.json and the commit message")
    parser.add_argument("--launch-args", default="",
                        help="llama-server flags on top of the usual ones, as one string: "
                             '--launch-args="--threads 8"')
    parser.add_argument("--model-source", default="",
                        help="where the model file comes from: hf://<repository>@<tag or commit>")
    args = parser.parse_args()

    ok, why = check_run_for_release(run_dir=RUNS_LAST, head_rev=git_rev())
    print(why)
    if not ok:
        print("the release is blocked, no tag is set")
        raise SystemExit(1)
    if git_dirty():
        print("there are uncommitted changes: commit them first, a version names its commit")
        raise SystemExit(1)
    run = run_of_last()
    if not run:
        print("runs/last/manifest.json names no run folder: record a new run, make eval LABEL=<label>")
        raise SystemExit(1)
    # A run without a label is a draft that git ignores: the release commit
    # couldn't include it, and the release would name a run nobody else has.
    if is_ignored_by_git(run):
        print(f"{run} is a draft: git ignores a run without a label, so the release can't commit it. "
              "Record a run with one, make eval LABEL=<label>")
        raise SystemExit(1)
    model_path_setting = os.environ.get("LLM_LOCAL_MODEL_PATH", "")
    if args.local:
        if not model_path_setting or not Path(model_path_setting).exists():
            print("LLM_LOCAL_MODEL_PATH is not set or names no file, so there is no sha256 to record")
            raise SystemExit(1)
        if problem := describe_local_run_problem(model_path=Path(model_path_setting), run_dir=RUNS_LAST):
            print(problem)
            raise SystemExit(1)

    data = json.loads(VERSIONS_FILE.read_text(encoding="utf-8"))
    # POST-QA: record ROUTING_MODE and LLM_PROVIDER_ORDER, so that verify and
    # rollback restore how turns are routed; now only --notes names them.
    release: dict = {
        "date": datetime.now().isoformat(timespec="seconds"),
        "git_rev": git_rev(),
        "run": run,
        "status": args.status,
        "notes": args.notes,
    }

    if args.local:
        path = Path(model_path_setting)
        digest = compute_file_sha256(path)
        key = os.environ.get("LLM_LOCAL_MODEL", "local")
        # Releases share the record of their model: overwriting it with another
        # file would leave the earlier release with a checksum it can't pass.
        released_model = data.get("models", {}).get(key)
        if released_model and released_model.get("sha256") != digest:
            print(f"the model {key} is already released with another file ({released_model.get('file')}): "
                  "give this file its own name in LLM_LOCAL_MODEL")
            raise SystemExit(1)
        data.setdefault("models", {})[key] = {
            "file": path.name,
            "sha256": digest,
            "bytes": path.stat().st_size,
            "path": str(path),
            "source": args.model_source,
        }
        release["model"] = key
        release["launch"] = {
            "cmd": "llama-server",
            "args": shlex.split(args.launch_args),
            "note": "args: llama-server flags on top of the usual ones in scripts/launch_local.py "
                    "(--launch-args)",
        }
        release["provider"] = {"name": "local", "model": os.environ.get("LLM_LOCAL_MODEL", "")}
    else:
        release["model"] = "cloud-baseline"
        release["provider"] = {
            "name": "cloud",
            "model": os.environ.get("LLM_CLOUD_MODEL", ""),
        }

    data["releases"][args.version] = release
    # POST-QA: make only a stable release current; a candidate becomes current by its own command.
    data["current"] = args.version
    VERSIONS_FILE.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    # The run that proves the release goes into its commit. The commit moves HEAD, so
    # the next release needs a new run.
    subprocess.run(["git", "add", str(VERSIONS_FILE.relative_to(ROOT)), run], cwd=ROOT, check=False)
    commit = subprocess.run(
        ["git", "commit", "-m", f"release {args.version}: {args.notes or release['model']}"],
        capture_output=True, text=True, cwd=ROOT, check=False,
    )
    if commit.returncode == 0:
        subprocess.run(["git", "tag", args.version], cwd=ROOT, check=False)
        print(f"released {args.version}: tagged and made current")
    else:
        print(f"versions.json is written, but the commit failed: {commit.stderr.strip()[:120]}")
        print(f"commit versions.json and {run} yourself, then tag that commit: git tag {args.version}")
    raise SystemExit(0)


if __name__ == "__main__":
    main()

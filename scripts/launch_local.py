"""Starts the local model server with the model and the flags of a released version."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import httpx2 as httpx

# The import loads .env, which has the stack, the context and the port.
from core import config  # noqa: F401
from scripts import check_version

VERSIONS_FILE = ROOT / "versions.json"


def wait_models(base_url: str, timeout_s: int = 120) -> bool:
    """Wait until the server answers on /v1/models; return False when the time runs out."""
    deadline = time.monotonic() + timeout_s
    last_answer = ""
    while time.monotonic() < deadline:
        try:
            with httpx.Client(trust_env=False, timeout=3) as client:
                r = client.get(f"{base_url.rstrip('/')}/models")
            if r.status_code == 200:
                return True
            last_answer = f"HTTP {r.status_code}"
        except httpx.HTTPError as error:
            last_answer = repr(error)
        time.sleep(2)
    print(f"the last answer of {base_url}: {last_answer}")
    return False


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("version", nargs="?", default=None, help="the current version by default")
    parser.add_argument("--check", action="store_true",
                        help="run check_version after the start and stop the server if it fails")
    args = parser.parse_args()

    data = json.loads(VERSIONS_FILE.read_text(encoding="utf-8"))
    version = args.version or data.get("current", "")
    release = data.get("releases", {}).get(version)
    if not release:
        print(f"version {version or '(empty)'} isn't in versions.json")
        raise SystemExit(1)
    if release.get("model") == "cloud-baseline":
        print(f"{version} is a cloud version: there is no local server to start")
        raise SystemExit(0)

    stack = os.environ.get("LLM_LOCAL_STACK", "llama.cpp")
    if stack.lower() == "vllm":
        print("launch (vllm): this script doesn't start vLLM, start the server yourself")
        raise SystemExit(0)

    model = data["models"][release["model"]]
    path = model.get("path") or os.environ.get("LLM_LOCAL_MODEL_PATH", "")
    if not path or not Path(path).exists():
        print(f"no GGUF at {path}: check versions.json and LLM_LOCAL_MODEL_PATH")
        raise SystemExit(1)

    base_url = os.environ.get("LLM_LOCAL_BASE_URL", "http://127.0.0.1:8081/v1")
    if stack == "llama.cpp":
        # The context and the port come from this machine's .env, not from the release.
        # check_version still expects the context of the release's run.
        port = base_url.rsplit(":", 1)[-1].split("/")[0] or "8081"
        if not port.isdigit():
            port = "8081"
        cmd = [
            "llama-server",
            "-m", path,
            "-c", os.environ.get("LLM_LOCAL_CTX", "16384"),
            "-ngl", "99", "-fa", "on",
            "--host", "127.0.0.1", "--port", port,
            "--parallel", "1", "--jinja",
            "--alias", release["model"],
            *release.get("launch", {}).get("args", []),
        ]
        print("launch (llama.cpp):", " ".join(cmd))
        proc = subprocess.Popen(cmd)
    elif stack == "ollama":
        print("launch (ollama): write a Modelfile with FROM " + path)
        print("  ollama create <name> -f Modelfile && ollama serve")
        raise SystemExit(0)
    else:  # lmstudio
        print("launch (lmstudio): load the model in LM Studio and start its server;")
        print(f"  file: {path}")
        raise SystemExit(0)

    print(f"waiting for {base_url}/models …")
    if not wait_models(base_url):
        print("the server didn't start in time")
        proc.terminate()
        raise SystemExit(1)
    print(f"the server is up (pid {proc.pid})")

    # The script stays in the foreground with its server, like the other
    # services: Ctrl-C and make down stop the server too.
    try:
        if args.check:
            sys.argv = ["check_version"]
            try:
                check_version.main()
            except SystemExit as check_exit:
                if check_exit.code:
                    # A server whose version isn't confirmed gets no traffic.
                    print("the version is not confirmed: the server is stopped")
                    proc.terminate()
                    proc.wait()
                    raise
        raise SystemExit(proc.wait())
    except KeyboardInterrupt:
        # Ctrl-C in a terminal reaches the server as well; an interrupt sent to
        # this process alone doesn't, so the server is stopped here too.
        proc.terminate()
        proc.wait()


if __name__ == "__main__":
    main()

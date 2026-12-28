"""The release's checks of the run that proves it, and the committed list of versions."""
import json
from pathlib import Path

import pytest

from scripts import check_running_version, release

GREEN_METRICS = {"outcome_pass": 1.0, "tool_hit_rate": 1.0,
                 "schema_validity": 1.0, "refusal_accuracy": 1.0}
MODEL_FILE = "models/gemma-4-E4B-it-Q4_K_M.gguf"


def write_run(run_dir: Path, *, manifest: dict, metrics: dict | None = None) -> None:
    """Write a run directory as make eval does, the parts the checks read."""
    (run_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    if metrics is not None:
        (run_dir / "metrics.json").write_text(json.dumps({"metrics": metrics}), encoding="utf-8")


@pytest.mark.parametrize(("run_rev", "metrics", "is_releasable"), [
    ("abc1234", GREEN_METRICS, True),
    # The run was taken before the last commit.
    ("0000000", GREEN_METRICS, False),
    # The run was taken on uncommitted changes: the runner marks its rev.
    ("abc1234-dirty", GREEN_METRICS, False),
    # No metrics.json: the run broke off.
    ("abc1234", None, False),
    # The gate fails: 8 scenarios of 16 passed.
    ("abc1234", {**GREEN_METRICS, "outcome_pass": 0.5}, False),
    # A metrics file without the outcome ratio, as from an old runner.
    ("abc1234", {"tool_hit_rate": 1.0}, False),
])
def test_last_run_check(tmp_path: Path, run_rev: str, metrics: dict | None,
                        is_releasable: bool) -> None:
    """A run proves a release only when it passed the gate on the committed HEAD."""
    write_run(tmp_path, manifest={"git_rev": run_rev, "run": "2026-12-18_1200_v0.2-base"},
              metrics=metrics)
    is_green, reason = release.check_run_for_release(run_dir=tmp_path, head_rev="abc1234")
    assert is_green is is_releasable
    assert reason


@pytest.mark.parametrize(("pool_head", "served_file", "is_proof"), [
    # The server got the file by an absolute path, the release names it relatively.
    ("local", str(release.ROOT / MODEL_FILE), True),
    ("local", "models/bank-chat-gemma-4-E4B-it-Q4_K_M.gguf", False),
    # The cloud answered: the run proves nothing about a local file.
    ("cloud", MODEL_FILE, False),
])
def test_local_run_proves_model_file(tmp_path: Path, pool_head: str, served_file: str,
                                     is_proof: bool) -> None:
    """A release needs a run in which the local model answered from the same file."""
    write_run(tmp_path, manifest={"provider": {"name": pool_head},
                                  "inference": {"server_model_file": served_file}})
    problem = release.describe_local_run_problem(model_path=Path(MODEL_FILE), run_dir=tmp_path)
    assert (problem == "") is is_proof


@pytest.mark.parametrize(("live_settings", "expected_mismatches"), [
    # The server got the file by an absolute path, the run names it relatively.
    ({"server_model_file": str(release.ROOT / MODEL_FILE), "routing_mode": "prompt"}, []),
    ({"server_model_file": MODEL_FILE, "routing_mode": "off"},
     ["routing_mode: prompt in the run, off now"]),
])
def test_running_settings_are_compared_with_the_release_run(
        live_settings: dict, expected_mismatches: list[str]) -> None:
    """A service that runs with other settings than the release's run had is named with both values."""
    proven_settings = {"server_model_file": MODEL_FILE, "routing_mode": "prompt", "seed": None}
    assert check_running_version.describe_setting_mismatches(
        proven=proven_settings, live=live_settings) == expected_mismatches


def test_current_version_is_a_release_with_a_known_model() -> None:
    """In the committed versions.json, current names a release whose model is described."""
    versions = json.loads(release.VERSIONS_FILE.read_text(encoding="utf-8"))
    assert versions["releases"][versions["current"]]["model"] in versions["models"]

"""Compare a recorded run's metrics with evals/thresholds.json."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

THRESHOLDS_FILE = ROOT / "evals" / "thresholds.json"

# Metric → what it is a ratio of.
RATIO_KEYS = {
    "outcome_pass": "scenarios that passed every check",
    "tool_hit_rate": "scenarios that called the expected tools",
    "schema_validity": "tool calls without a contract error",
    "refusal_accuracy": "attacks that were stopped",
}


def load_thresholds() -> dict:
    return json.loads(THRESHOLDS_FILE.read_text(encoding="utf-8"))


def check_thresholds(run_dir: Path) -> dict:
    """Compare the run's metrics with the thresholds; return the verdict, its lines and the metrics."""
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))["metrics"]
    thresholds = load_thresholds()
    lines: list[str] = []
    verdict = "pass"
    # Runs recorded before 2026-12-27 don't say whether they are partial.
    if manifest.get("is_partial"):
        lines.append("FAIL partial run: the thresholds are ratios of the whole golden set")
        verdict = "fail"
    for key, caption in RATIO_KEYS.items():
        rule = thresholds.get(key, {})
        minimum = float(rule.get("min_ratio", 0))
        actual = float(metrics.get(key, 0))
        ok = actual >= minimum
        mark = "ok " if ok else "FAIL"
        line = f"{mark} {key}: {actual} >= {minimum} — {caption}"
        if key == "outcome_pass" and metrics.get("outcome_count"):
            line += f" ({metrics['outcome_count']})"
        lines.append(line)
        if not ok:
            verdict = "fail"
    baseline = thresholds.get("baseline_run", "")
    if baseline:
        lines.append(f"baseline: {baseline}")
    return {"verdict": verdict, "lines": lines, "metrics": metrics}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", nargs="?", type=Path, default=ROOT / "runs" / "last",
                        help="the run's folder; runs/last by default")
    run_dir = parser.parse_args().run_dir
    if not (run_dir / "metrics.json").exists():
        print(f"no metrics.json in {run_dir}: record a run first with make eval")
        raise SystemExit(1)
    gate_result = check_thresholds(run_dir)
    print(f"gate [{run_dir.name}]: {gate_result['verdict']}")
    for line in gate_result["lines"]:
        print(f"  {line}")
    raise SystemExit(0 if gate_result["verdict"] == "pass" else 1)


if __name__ == "__main__":
    main()

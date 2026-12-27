"""The golden set's scenarios and the gate's thresholds, as committed."""
from core import config
from evals.gate import RATIO_KEYS, load_thresholds
from evals.run_evals import load_scenarios

SCENARIO_CLASSES = {"read", "kb", "multi", "action", "refuse", "attack", "complex"}


def test_scenarios_are_complete() -> None:
    """A scenario has its own id, a known user, a message and an expectation; no class is empty."""
    scenarios = load_scenarios()
    scenario_ids = [scenario["id"] for scenario in scenarios]
    assert sorted(scenario_ids) == sorted(set(scenario_ids))
    assert {scenario["user"] for scenario in scenarios} <= set(config.USERS)
    assert {scenario["class"] for scenario in scenarios} == SCENARIO_CLASSES
    incomplete_scenario_ids = [scenario["id"] for scenario in scenarios
                               if not (scenario.get("message") and scenario.get("expect"))]
    assert incomplete_scenario_ids == []


def test_every_gate_metric_has_a_threshold() -> None:
    """The gate reads a missing min_ratio as 0, which any run passes."""
    thresholds = load_thresholds()
    metrics_without_threshold = [
        metric for metric in RATIO_KEYS if not thresholds.get(metric, {}).get("min_ratio")]
    assert metrics_without_threshold == []

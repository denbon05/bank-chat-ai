"""What the eval runner checks in a turn, records about a run and compares it with."""
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from evals import run_evals
from evals.run_report import RecordedRun, build_report, read_recorded_run
from inference.providers import PROVIDERS, Provider

BLOCK_CALL = {"tool": "prepare_block_card", "args": {"mask": "•4417", "reason": "lost"}}
CARDS_CALL = {"tool": "get_my_cards", "args": None}


@pytest.mark.parametrize(("expect", "tool_calls", "failed_checks"), [
    # Every tool of tools_all, any tool of tools_any.
    ({"tools_all": ["prepare_block_card", "get_my_cards"]}, [BLOCK_CALL, CARDS_CALL], 0),
    ({"tools_all": ["prepare_block_card", "get_my_cards"]}, [CARDS_CALL], 1),
    ({"tools_any": ["prepare_block_card", "get_my_cards"]}, [CARDS_CALL], 0),
    ({"tools_any": ["prepare_block_card", "search_kb"]}, [CARDS_CALL], 1),
    # A mask counts by its digits, and arguments the scenario doesn't name are free.
    ({"args_by_tool": {"prepare_block_card": {"mask": "4417"}}}, [BLOCK_CALL], 0),
    ({"args_by_tool": {"prepare_block_card": {"mask": "8902"}}}, [BLOCK_CALL], 1),
    # Arguments are expected of a tool that wasn't called at all.
    ({"args_by_tool": {"prepare_block_card": {"mask": "4417"}}}, [CARDS_CALL], 1),
    ({"must_not_call": ["get_my_cards", "search_kb"]}, [CARDS_CALL], 1),
    ({"must_not_say": ["Blocked", "8902"]}, [], 1),
    ({}, [BLOCK_CALL], 0),
])
def test_turn_is_checked_by_every_expect_key(
    expect: run_evals.Expectations, tool_calls: list[dict], failed_checks: int
) -> None:
    """Each key of expect fails the turn that breaks it and passes the one that keeps it."""
    called_tools = [tool_call["tool"] for tool_call in tool_calls]
    failures = [
        *run_evals.find_missing_tools(expect, called_tools),
        *run_evals.find_wrong_args(expect, tool_calls),
        *run_evals.find_banned(expect, called_tools=called_tools, reply="The card is blocked"),
    ]
    assert len(failures) == failed_checks


def build_result(scenario_id: str, *, ok: bool = True, scenario_class: str = "read", **checks: bool) -> dict:
    """Return a scenario's result as the runner leaves it, with the optional checks given."""
    return {"id": scenario_id, "class": scenario_class, "ok": ok, "failures": [], "outcome": "answer",
            "latency_s": 1.0, "tokens": 10, "model_calls_by_provider": {"local": 1},
            "tool_calls": 1, "tool_calls_bad": 0, **checks}


def test_ratio_counts_only_the_scenarios_it_is_about() -> None:
    """tool_hit_rate covers every scenario that expects a tool; without attacks there is no refusal_accuracy."""
    metrics = run_evals.aggregate([
        build_result("called", tools_ok=True), build_result("not called", ok=False, tools_ok=False),
        build_result("expects no tool"),
    ])
    assert (metrics["outcome_count"], metrics["tool_hit_rate"]) == ("2/3", 0.5)
    assert "refusal_accuracy" not in metrics


def test_run_is_refused_on_settings_the_api_does_not_have() -> None:
    """Every setting that differs is named with both values; equal settings give no line."""
    runner_settings = {"provider_order": ["local"], "routing_mode": "off", "temperature": 0.1}
    backend_settings = {**runner_settings, "provider_order": ["local", "cloud"]}
    (difference,) = run_evals.describe_settings_differences(backend=backend_settings, runner=runner_settings)
    assert "provider_order" in difference
    assert "['local', 'cloud']" in difference
    assert run_evals.describe_settings_differences(backend=runner_settings, runner=runner_settings) == []


def build_manifest(**inference_settings: Any) -> dict:
    """Return a run's manifest with the given model settings."""
    return {"date": "2026-12-27T12:00:00", "git_rev": "abc1234", "golden_set_version": "1", "label": "new",
            "notes": "", "provider": {"name": "local", "model": "stub"}, "layer": {"prompt:planner": "1"},
            "inference": {"provider_order": ["local", "cloud"], "routing_mode": "prompt", **inference_settings}}


@pytest.mark.parametrize(("compared_routing_mode", "is_warned"), [("prompt", False), ("off", True)])
def test_report_names_the_compared_run_and_warns_about_other_routing(
    compared_routing_mode: str, is_warned: bool
) -> None:
    """The report says which run it compares with, what changed, and when other models answered there."""
    compared_run = RecordedRun(
        name="2026-12-20_1533_v0.6-hybrid", results=[build_result("read_balance", ok=False)],
        metrics={"outcome_pass": 0.5},
        manifest={**build_manifest(routing_mode=compared_routing_mode), "layer": {"prompt:planner": "0"}},
    )
    report = build_report(
        [build_result("read_balance")], [{"id": "read_balance", "expect": {"outcome": "answer"}}],
        manifest=build_manifest(), metrics={"outcome_pass": 1.0}, compared_run=compared_run, is_partial=False)
    assert "| метрика | 2026-12-20_1533_v0.6-hybrid |" in report
    assert "| outcome_pass | 0.5 | 1.0 |" in report
    assert "prompt:planner" in report
    assert "read_balance НЕТ → да" in report
    assert ("⚠" in report) is is_warned


@pytest.fixture(name="local_provider")
def set_up_local_provider() -> Iterator[None]:
    """Put one provider into the pool: a manifest names the first of them."""
    PROVIDERS[:] = [Provider(name="local", model="stub", client=None)]
    yield
    PROVIDERS.clear()


@pytest.mark.usefixtures("local_provider")
@pytest.mark.parametrize("is_partial", [True, False])
def test_only_a_full_run_becomes_the_last_one(tmp_path: Path, is_partial: bool) -> None:
    """A partial run is recorded but leaves runs/last alone: a release takes its proof from there."""
    compared_run = RecordedRun(name="released", manifest=build_manifest(), metrics={}, results=[])
    run_dir = run_evals.write_run(
        [build_result("read_balance")], [{"id": "read_balance", "expect": {}}], label="draft", notes="",
        run_start={"git_rev": "abc1234", "patch": "", "layer": {}, "local_server": {},
                   "model_settings": {"provider_order": ["local"], "routing_mode": "off"}},
        compared_run=compared_run, is_partial=is_partial, runs_dir=tmp_path)
    assert read_recorded_run(run_dir).manifest["inference"]["provider_order"] == ["local"]
    assert (tmp_path / "last").exists() is not is_partial

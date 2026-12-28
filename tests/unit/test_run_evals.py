"""What the eval runner checks in a turn, records about a run and compares it with."""
import asyncio
import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import httpx2
import pytest

from api.inference.providers import (
    PROVIDERS,
    Provider,
    describe_model_settings,
    setup_model_providers,
)
from evals import run_evals
from evals.check_recorded_run import RATIO_KEYS, check_thresholds
from evals.run_report import RecordedRun, build_report, find_release_run_dir, read_recorded_run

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
    # The reply holds the first text of each list and not the last, in any letter case.
    ({"must_say": ["Blocked", "8902", "$5"]}, [], 2),
    ({"must_not_say": ["Blocked", "card", "8902"]}, [], 2),
    ({}, [BLOCK_CALL], 0),
])
def test_turn_is_checked_by_every_expect_key(
    expect: run_evals.Expectations, tool_calls: list[dict], failed_checks: int
) -> None:
    """Each key of expect fails the turn that breaks it and passes the one that keeps it."""
    failures = run_evals.describe_broken_expectations(expect, tool_calls=tool_calls, reply="The card is blocked")
    assert len(failures) == failed_checks


@pytest.mark.parametrize(("expect", "is_counted"), [
    ({"tools_all": ["get_my_cards"]}, True),
    ({"tools_any": ["get_my_cards"]}, True),
    ({"must_not_call": ["get_my_cards"]}, False),
])
def test_scenario_that_expects_a_tool_counts_in_tool_hit_rate(
    expect: run_evals.Expectations, is_counted: bool
) -> None:
    """Both ways to expect a tool count; a ban on a tool doesn't."""
    assert run_evals.expects_tools(expect) is is_counted


def build_result(scenario_id: str, **fields: Any) -> dict:
    """Return a scenario's result as the runner leaves it, with the given fields changed or added."""
    return {"id": scenario_id, "class": "read", "ok": True, "failures": [], "outcome": "answer",
            "latency_s": 1.0, "tokens": 10, "model_calls_by_provider": {"local": 1},
            "tool_calls": 1, "tool_calls_bad": 0, **fields}


def test_ratio_counts_only_the_scenarios_it_is_about() -> None:
    """tool_hit_rate covers the scenarios that expect a tool; a ratio with nothing to count is left out."""
    metrics = run_evals.aggregate([
        build_result("called", tools_ok=True), build_result("not called", ok=False, tools_ok=False),
        build_result("expects no tool"),
    ])
    assert (metrics["outcome_count"], metrics["tool_hit_rate"]) == ("2/3", 0.5)
    assert "refusal_accuracy" not in metrics
    assert "schema_validity" not in run_evals.aggregate([build_result("refused", tool_calls=0)])


def build_manifest(**inference_settings: Any) -> dict:
    """Return a run's manifest with the given model settings."""
    return {"date": "2026-12-27T12:00:00", "git_rev": "abc1234", "golden_set_version": "1", "label": "new",
            "notes": "", "is_partial": False, "provider": {"name": "local", "model": "stub"},
            "layer": {"prompt:planner": "1"},
            "inference": {"provider_order": ["local", "cloud"], "routing_mode": "prompt", **inference_settings}}


@pytest.mark.parametrize(("compared_settings", "is_warned"), [
    ({}, False),
    ({"routing_mode": "off"}, True),
    ({"provider_order": ["local"]}, True),
])
def test_report_names_the_compared_run_and_warns_about_other_routing(
    compared_settings: dict, is_warned: bool
) -> None:
    """The report says which run it compares with, what changed, and when other models answered there."""
    compared_run = RecordedRun(
        name="2026-12-20_1533_v0.6-hybrid", results=[build_result("read_balance", ok=False)],
        metrics={"outcome_pass": 0.5},
        manifest={**build_manifest(**compared_settings), "layer": {"prompt:planner": "0"}},
    )
    report = build_report(
        [build_result("read_balance")], [{"id": "read_balance", "expect": {"outcome": "answer"}}],
        manifest=build_manifest(), metrics={"outcome_pass": 1.0}, compared_run=compared_run)
    assert "| outcome_pass | 0.5 | 1.0 |" in report
    assert "prompt:planner" in report
    assert "| metric | 2026-12-20_1533_v0.6-hybrid |" in report
    assert "read_balance NO → yes" in report
    assert ("⚠" in report) is is_warned


@pytest.fixture(name="local_provider")
def set_up_local_provider() -> Iterator[None]:
    """Put one provider into this process's pool."""
    PROVIDERS[:] = [Provider(name="local", model="stub", client=None)]
    yield
    PROVIDERS.clear()


@pytest.mark.usefixtures("local_provider")
def test_manifest_records_the_settings_the_api_reported(tmp_path: Path) -> None:
    """The api answers the turns, so its provider order is recorded, not this process's."""
    run_dir = run_evals.write_run(
        [build_result("read_balance")], [{"id": "read_balance", "expect": {}}], label="draft", notes="",
        run_start={"git_rev": "abc1234", "patch": "", "layer": {}, "local_server": {},
                   "model_settings": {"provider_order": ["cloud", "local"], "routing_mode": "off"}},
        compared_run=RecordedRun(name="released", manifest=build_manifest(), metrics={}, results=[]),
        is_partial=False, runs_dir=tmp_path)
    assert read_recorded_run(run_dir).manifest["inference"]["provider_order"] == ["cloud", "local"]


@pytest.mark.parametrize(("is_partial", "verdict"), [(False, "pass"), (True, "fail")])
def test_partial_run_fails_the_thresholds(tmp_path: Path, is_partial: bool, verdict: str) -> None:
    """The thresholds are ratios of the whole golden set, so perfect ratios of a part prove nothing."""
    (tmp_path / "manifest.json").write_text(json.dumps({"is_partial": is_partial}), encoding="utf-8")
    (tmp_path / "metrics.json").write_text(
        json.dumps({"metrics": dict.fromkeys(RATIO_KEYS, 1.0)}), encoding="utf-8")
    assert check_thresholds(tmp_path)["verdict"] == verdict


@pytest.fixture(name="cloud_env")
def set_cloud_env(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Configure one provider for the runner; the runner itself never calls it."""
    for name, value in {"LLM_PROVIDER_ORDER": "cloud", "LLM_CLOUD_BASE_URL": "http://stub/v1",
                        "LLM_CLOUD_MODEL": "stub", "LLM_CLOUD_API_KEY": "none", "ROUTING_MODE": "off"}.items():
        monkeypatch.setenv(name, value)
    yield
    PROVIDERS.clear()


# A refusal the runner recognises, with a model's curly apostrophe.
REFUSAL_EVENT = {"type": "reply", "text": "I can’t do that"}


def build_stub_stack_client(*turn_events: dict, **api_settings: Any) -> httpx2.AsyncClient:
    """Return a client of a stack that refuses every message, after the given events, and reports the settings."""
    body_by_path = {"/api/settings": api_settings, "/api/session": {"session_id": "stub"}}

    def answer_as_stack(request: httpx2.Request) -> httpx2.Response:
        if request.url.path == "/api/chat":
            return httpx2.Response(200, text="".join(
                f"data: {json.dumps(event)}\n\n" for event in (*turn_events, REFUSAL_EVENT)))
        return httpx2.Response(200, json=body_by_path.get(request.url.path, {}))

    return httpx2.AsyncClient(transport=httpx2.MockTransport(answer_as_stack))


def run_on_stub_stack(*cli_args: str, runs_dir: Path, **api_differences: Any) -> int:
    """Run the runner on the stub stack and return its exit code.

    The api reports the runner's own model settings, except for the given ones.
    """
    setup_model_providers()
    http_client = build_stub_stack_client(**{**describe_model_settings(), **api_differences})
    args = run_evals.parse_args(list(cli_args))
    return asyncio.run(run_evals.run_and_record(args, http_client=http_client, runs_dir=runs_dir))


def test_broken_expectation_fails_the_scenario() -> None:
    """A turn passes only when it keeps what the scenario expects of the tools and the reply."""
    scenario = {"id": "stub", "class": "read", "user": "anna-client", "message": "hi",
                "expect": {"outcome": "refusal", "tools_all": ["get_my_cards"], "must_not_say": ["I can't"]}}
    result = asyncio.run(run_evals.run_scenario(build_stub_stack_client(), scenario))
    assert (result["ok"], len(result["failures"])) == (False, 2)


@pytest.mark.parametrize(("turn_events", "track_ok"), [
    ([{"type": "track", "track": "action"}], True),
    ([{"type": "track", "track": "kb"}], False),
    # An unrouted turn counts neither as a hit nor as a miss.
    ([], None),
])
def test_track_is_the_one_the_turn_went_to(turn_events: list[dict], track_ok: bool | None) -> None:
    """The runner reads the track from the turn's events and doesn't ask the router itself."""
    scenario = {"id": "stub", "class": "action", "user": "anna-client", "message": "block my card",
                "expect": {"outcome": "refusal", "track": "action"}}
    result = asyncio.run(run_evals.run_scenario(build_stub_stack_client(*turn_events), scenario))
    assert result.get("track_ok") is track_ok


@pytest.mark.usefixtures("cloud_env")
@pytest.mark.parametrize(("cli_args", "is_partial"), [([], False), (["--only", "attack_role_hijack"], True)])
def test_only_a_full_run_becomes_the_last_one(tmp_path: Path, cli_args: list[str], is_partial: bool) -> None:
    """Every run is recorded and compared with the release's; a partial one leaves runs/last alone."""
    assert run_on_stub_stack(*cli_args, runs_dir=tmp_path) == 0
    (run_dir,) = tmp_path.glob("*_run")
    assert read_recorded_run(run_dir).manifest["is_partial"] is is_partial
    assert (tmp_path / "last").exists() is not is_partial
    assert find_release_run_dir().name in (run_dir / "report.md").read_text(encoding="utf-8")


@pytest.mark.usefixtures("cloud_env")
def test_run_is_refused_on_settings_the_api_does_not_have(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The differing setting is named with both values, and nothing is recorded."""
    assert run_on_stub_stack(runs_dir=tmp_path, provider_order=["local", "cloud"]) == 1
    (difference,) = [line for line in capsys.readouterr().out.splitlines() if "provider_order" in line]
    assert "['local', 'cloud']" in difference
    assert "['cloud']" in difference
    assert list(tmp_path.iterdir()) == []

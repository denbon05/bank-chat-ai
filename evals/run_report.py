"""A recorded run, and the report that compares a new run with it."""
from __future__ import annotations

import json
from pathlib import Path
from typing import NamedTuple

ROOT = Path(__file__).resolve().parent.parent

# I18N: every line of the report is Russian.


class RecordedRun(NamedTuple):
    """What a run's folder holds."""

    name: str
    manifest: dict
    metrics: dict
    results: list[dict]


def read_recorded_run(run_dir: Path) -> RecordedRun:
    """Return the run of a folder; raise OSError, ValueError or KeyError when a part is missing."""
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    scores = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    # runs/last is a copy: its manifest names the run it was copied from.
    name = manifest.get("run") or run_dir.name
    return RecordedRun(name=name, manifest=manifest, metrics=scores["metrics"], results=scores["results"])


def find_release_run_dir() -> Path:
    """Return the folder of the run that proves the current release."""
    versions = json.loads((ROOT / "versions.json").read_text(encoding="utf-8"))
    return ROOT / versions["releases"][versions["current"]]["run"]


def describe_layer_changes(*, compared: dict, current: dict) -> str:
    """The components and settings that differ between two run manifests, as one line."""
    if "layer" not in compared:
        return "неизвестно: в прогоне для сравнения нет хешей слоя"
    changes = [name for name in sorted(compared["layer"].keys() | current["layer"].keys())
               if compared["layer"].get(name) != current["layer"].get(name)]

    def settings_of(manifest: dict) -> dict:
        return {
            # Runs recorded before 2026-12-27 have it under the old name.
            "golden_set_version": manifest.get("golden_set_version") or manifest.get("battery_version"),
            "model": manifest["provider"].get("model"),
            **manifest["inference"],
        }

    compared_settings = settings_of(compared)
    changes += [f"{key} {compared_settings.get(key)} → {value}"
                for key, value in settings_of(current).items() if compared_settings.get(key) != value]
    return ", ".join(changes) or "ничего"


def describe_routing_difference(*, compared: dict, current: dict) -> str:
    """Return a warning when other models answered the turns of the two runs, or ''."""

    def describe_routing(manifest: dict) -> str:
        inference = manifest["inference"]
        return f"{','.join(inference.get('provider_order', []))}, ROUTING_MODE={inference.get('routing_mode')}"

    compared_routing, current_routing = describe_routing(compared), describe_routing(current)
    if compared_routing == current_routing:
        return ""
    return (f"⚠ прогоны сняты с разными провайдерами ({compared_routing} → {current_routing}): "
            "разница в метриках не говорит об изменении кода")


def describe_status_changes(*, compared_results: list[dict], results: list[dict]) -> str:
    """The scenarios that passed in one run and failed in the other, as one line."""
    passed_before = {compared_result["id"]: compared_result["ok"] for compared_result in compared_results}

    def verdict(ok: bool) -> str:
        return "да" if ok else "НЕТ"

    changes = [f"{result['id']} {verdict(passed_before[result['id']])} → {verdict(result['ok'])}"
               for result in results
               if result["id"] in passed_before and passed_before[result["id"]] != result["ok"]]
    return "; ".join(changes) or "нет"


def build_report(results: list[dict], scenarios: list[dict], *, manifest: dict, metrics: dict,
                 compared_run: RecordedRun, is_partial: bool) -> str:
    """Return the run's report: what changed since the compared run, a row per scenario, the metrics."""
    provider = manifest["provider"]
    routing_warning = describe_routing_difference(compared=compared_run.manifest, current=manifest)
    # The track column only for a routed run: with ROUTING_MODE=off no result has a track.
    is_routed = any("track" in result for result in results)
    lines = [
        f"# Прогон {manifest['label']} — {manifest['date']}",
        "",
        (f"провайдер: `{provider['model']}` ({provider['name']})"
         f" · rev {manifest['git_rev']} · golden set {manifest['golden_set_version']}"
         + (" · код прогона: uncommitted.patch" if manifest["git_rev"].endswith("-dirty") else "")),
        "",
        # Reviewers read the report, not the manifest, so the run's reason goes here too.
        *([f"заметки: {manifest['notes']}", ""] if manifest["notes"] else []),
        *([f"частичный прогон, сценариев: {len(results)}", ""] if is_partial else []),
        # What changed in the layer, and which scenarios it fixed or broke even
        # when the totals stay the same.
        f"сравнение с прогоном: {compared_run.name}",
        *([routing_warning] if routing_warning else []),
        f"изменилось в слое: {describe_layer_changes(compared=compared_run.manifest, current=manifest)}",
        f"сценарии сменили статус: {describe_status_changes(compared_results=compared_run.results, results=results)}",
        "",
        "| сценарий | класс |" + (" трек |" if is_routed else "") + " ожидался исход | исход | прошёл | причины провала |",
        "|---|---|" + ("---|" if is_routed else "") + "---|---|---|---|",
    ]
    expect_by_scenario = {scenario["id"]: scenario["expect"] for scenario in scenarios}
    for result in results:
        expect = expect_by_scenario[result["id"]]
        expected_outcomes = expect.get("outcome_any") or ([expect["outcome"]] if "outcome" in expect else [])
        track_cell = ""
        if is_routed:
            # A wrong track shows the expected one beside it; routing doesn't fail a scenario.
            track = result.get("track", "—")
            if "track" in expect and track != expect["track"]:
                track += f" (ожидался {expect['track']})"
            track_cell = f" {track} |"
        lines.append(f"| {result['id']} | {result['class']} |{track_cell} {' или '.join(expected_outcomes) or '—'} | "
                     f"{result['outcome']} | {'да' if result['ok'] else 'НЕТ'} | "
                     f"{'; '.join(result['failures'])[:120]} |")
    lines += ["", f"| метрика | {compared_run.name} | этот прогон |", "|---|---|---|"]
    lines += [f"| {name} | {compared_run.metrics.get(name, '—')} | {value} |" for name, value in metrics.items()]
    return "\n".join(lines) + "\n"

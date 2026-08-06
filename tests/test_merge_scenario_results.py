"""Tests for incremental scenario merge behaviour."""

from __future__ import annotations

import json
from pathlib import Path


from benchmark.judge import RUBRIC_NAMES
from benchmark.output import merge_scenario_results


def _write_root_report(model_dir: Path, scenario_id: str, *, error: str) -> None:
    model_dir.mkdir(parents=True, exist_ok=True)
    row = {
        "index": 0,
        "scenario_id": scenario_id,
        "status": "error_conversation",
        "error": error,
    }
    payload = {
        "model_tag": "Kimi-K2.5",
        "dialog_file": "pinterest_combined_100.json",
        "total_scenarios": 1,
        "successful": 0,
        "failed": 1,
        "results": [row],
    }
    (model_dir / "benchmark-report.json").write_text(json.dumps(payload), encoding="utf-8")
    (model_dir / "conversations.json").write_text("[]", encoding="utf-8")
    (model_dir / "judge-results.json").write_text("[]", encoding="utf-8")


def _success_entry(scenario_id: str, total: float = 4.0) -> dict:
    judgement = {r: {"score": 1} for r in RUBRIC_NAMES}
    judgement["Total Score"] = {"score": total}
    return {
        "index": 0,
        "scenario_id": scenario_id,
        "status": "success",
        "result_dialog": [{"role": "user", "content": "hi"}],
        "num_turns": 2,
        "total_latency_seconds": 1.0,
        "judgement": judgement,
    }


def test_merge_success_replaces_timeout_row(tmp_path: Path) -> None:
    sid = "amira_johansson_7"
    _write_root_report(tmp_path, sid, error="Scenario exceeded 600s wall-clock limit")
    merge_scenario_results(
        {"results": [_success_entry(sid)]},
        tmp_path,
        "Kimi-K2.5",
        "moonshotai/Kimi-K2.5",
        "pinterest_combined_100.json",
        "2026-01-01T00:00:00+00:00",
        "[test]",
    )
    report = json.loads((tmp_path / "benchmark-report.json").read_text(encoding="utf-8"))
    assert report["successful"] == 1
    assert report["results"][0]["status"] == "success"
    assert report["results"][0]["judgement"]["Total Score"]["score"] == 4.0


def test_merge_failed_rerun_updates_error_message(tmp_path: Path) -> None:
    sid = "raphaëlle_aubigny_1"
    _write_root_report(tmp_path, sid, error="Scenario exceeded 600s wall-clock limit")
    merge_scenario_results(
        {"results": [{
            "index": 0,
            "scenario_id": sid,
            "status": "error_conversation",
            "error": "Scenario exceeded 800s wall-clock limit",
        }]},
        tmp_path,
        "Kimi-K2.5",
        "moonshotai/Kimi-K2.5",
        "pinterest_combined_100.json",
        "2026-01-01T00:00:00+00:00",
        "[test]",
    )
    report = json.loads((tmp_path / "benchmark-report.json").read_text(encoding="utf-8"))
    assert report["failed"] == 1
    assert "800s" in report["results"][0]["error"]


def test_incremental_single_row_merge_is_idempotent(tmp_path: Path) -> None:
    sid = "uma_afolabi_8"
    _write_root_report(tmp_path, sid, error="Scenario exceeded 600s wall-clock limit")
    entry = _success_entry(sid, total=3.0)
    for _ in range(2):
        merge_scenario_results(
            {"results": [entry]},
            tmp_path,
            "Kimi-K2.5",
            "moonshotai/Kimi-K2.5",
            "pinterest_combined_100.json",
            "2026-01-01T00:00:00+00:00",
            "[test]",
        )
    report = json.loads((tmp_path / "benchmark-report.json").read_text(encoding="utf-8"))
    assert report["successful"] == 1
    assert len(report["results"]) == 1


def test_merge_appends_new_failed_row_onto_scaffold(tmp_path: Path) -> None:
    """First-pass incremental checkpoint must persist failures, not only successes."""
    (tmp_path / "benchmark-report.json").write_text(
        json.dumps({
            "model_tag": "Qwen3.5-35B-A3B",
            "dialog_file": "pinterest_combined_100.json",
            "total_scenarios": 0,
            "successful": 0,
            "failed": 0,
            "results": [],
        }),
        encoding="utf-8",
    )
    (tmp_path / "conversations.json").write_text("[]", encoding="utf-8")
    (tmp_path / "judge-results.json").write_text("[]", encoding="utf-8")

    sid = "raphaëlle_aubigny_1"
    merge_scenario_results(
        {"results": [{
            "index": 0,
            "scenario_id": sid,
            "status": "error_conversation",
            "error": "data_inspection_failed",
        }]},
        tmp_path,
        "Qwen3.5-35B-A3B",
        "qwen3.5-35b-a3b",
        "pinterest_combined_100.json",
        "2026-01-01T00:00:00+00:00",
        "[test]",
        print_summary=False,
    )
    report = json.loads((tmp_path / "benchmark-report.json").read_text(encoding="utf-8"))
    assert report["failed"] == 1
    assert report["successful"] == 0
    assert report["results"][0]["scenario_id"] == sid
    assert "data_inspection_failed" in report["results"][0]["error"]


def test_ensure_run_artifact_scaffold_is_idempotent(tmp_path: Path) -> None:
    from benchmark.output import ensure_run_artifact_scaffold

    ensure_run_artifact_scaffold(
        tmp_path,
        model_tag="Qwen3.5-35B-A3B",
        model_id="qwen3.5-35b-a3b",
        dialog_file="pinterest_combined_100.json",
        timestamp="2026-01-01T00:00:00+00:00",
    )
    report = json.loads((tmp_path / "benchmark-report.json").read_text(encoding="utf-8"))
    assert report["results"] == []
    # Second call must not clobber an updated report.
    report["successful"] = 1
    (tmp_path / "benchmark-report.json").write_text(json.dumps(report), encoding="utf-8")
    ensure_run_artifact_scaffold(
        tmp_path,
        model_tag="Qwen3.5-35B-A3B",
        model_id="qwen3.5-35b-a3b",
        dialog_file="pinterest_combined_100.json",
        timestamp="2026-01-01T00:00:00+00:00",
    )
    report2 = json.loads((tmp_path / "benchmark-report.json").read_text(encoding="utf-8"))
    assert report2["successful"] == 1

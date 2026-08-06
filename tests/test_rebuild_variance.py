"""Tests for scripts/rebuild_variance.py — the disk-side variance rebuilder.

Verifies the same "best-run survives crashed runs" invariant as
test_run_benchmark_integration.py, but exercised through the on-disk path
(read run-N/benchmark-report.json, write variance-report.json + best-run.txt).
"""
from __future__ import annotations

import json
from pathlib import Path

import rebuild_variance as rv


def _write_run(model_dir: Path, run_num: int, total_score: float | None) -> None:
    """Write run-N/benchmark-report.json. If total_score is None, simulate a crash
    by writing only a run-error.json marker (no benchmark-report.json)."""
    run_dir = model_dir / f"run-{run_num}"
    run_dir.mkdir(parents=True, exist_ok=True)
    if total_score is None:
        (run_dir / "run-error.json").write_text(
            json.dumps({"run_index": run_num, "error_type": "RuntimeError",
                        "error_message": "simulated"}),
            encoding="utf-8",
        )
        return
    report = {
        "model_tag": "FakeModel",
        "model_id": "FakeModel",
        "judge_llm": "openai:gpt-4.1",
        "dialog_file": "fake_dialogs.json",
        "dialog_hash": "abc",
        "total_scenarios": 1,
        "successful": 1,
        "failed": 0,
        "results": [
            {
                "index": 0,
                "scenario_id": "s1",
                "status": "success",
                "result_dialog": [],
                "judgement": {
                    "Intent Understanding & User Guidance": {"score": 1, "justification": "j"},
                    "Total Score": {"score": total_score},
                },
            },
        ],
    }
    (run_dir / "benchmark-report.json").write_text(
        json.dumps(report), encoding="utf-8"
    )


def test_rebuild_one_skips_crashed_run_and_picks_correct_best(tmp_path, capsys):
    """3 runs on disk: run-1 (score 3), run-2 (crashed, no report), run-3 (score 5).
    Best should be run-3, NOT run-2 (which is the old-bug result).
    """
    model_dir = tmp_path / "FakeModel"
    _write_run(model_dir, 1, total_score=3.0)
    _write_run(model_dir, 2, total_score=None)  # crash: no benchmark-report.json
    _write_run(model_dir, 3, total_score=5.0)

    ok = rv.rebuild_one(model_dir)
    assert ok is True

    variance = json.loads((model_dir / "variance-report.json").read_text(encoding="utf-8"))
    assert variance["num_runs"] == 2  # only 2 surviving reports aggregated
    pr = variance["per_run"]
    assert pr["run_indices"] == [1, 3]
    assert pr["run_total_scores"] == [3.0, 5.0]
    assert pr["best_run_index"] == 1     # index into surviving list
    assert pr["best_run_num"] == 3       # original run number
    # Schema parity with run_benchmark.py live path:
    assert pr["runs_attempted"] == 3   # 3 run-N/ dirs on disk
    assert pr["runs_completed"] == 2
    assert pr["runs_failed"] == 1
    # Invariant: runs_failed = runs_attempted - runs_completed
    assert pr["runs_failed"] == pr["runs_attempted"] - pr["runs_completed"]
    assert variance["metadata"]["best_run"] == "run-3"
    assert variance["metadata"]["num_runs"] == 2  # rebuilt counts only surviving

    best_txt = (model_dir / "best-run.txt").read_text(encoding="utf-8").strip()
    assert best_txt == "run-3"


def test_rebuild_one_handles_out_of_order_run_dirs(tmp_path):
    """Only run-2 and run-5 exist on disk; best-run identifier must reflect the
    real directory names, not the sorted index."""
    model_dir = tmp_path / "FakeModel"
    _write_run(model_dir, 2, total_score=2.0)
    _write_run(model_dir, 5, total_score=9.0)

    assert rv.rebuild_one(model_dir) is True

    variance = json.loads((model_dir / "variance-report.json").read_text(encoding="utf-8"))
    assert variance["per_run"]["run_indices"] == [2, 5]
    assert variance["per_run"]["best_run_num"] == 5
    assert variance["metadata"]["best_run"] == "run-5"
    assert (model_dir / "best-run.txt").read_text(encoding="utf-8").strip() == "run-5"


def test_rebuild_one_propagates_agent_base_url_from_report(tmp_path):
    model_dir = tmp_path / "FakeModel"
    _write_run(model_dir, 1, total_score=3.0)
    report_path = model_dir / "run-1" / "benchmark-report.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    report["agent_base_url"] = "https://example.inference.ml.azure.com/v1"
    report_path.write_text(json.dumps(report), encoding="utf-8")
    _write_run(model_dir, 2, total_score=5.0)

    assert rv.rebuild_one(model_dir) is True
    variance = json.loads((model_dir / "variance-report.json").read_text(encoding="utf-8"))
    assert variance["metadata"]["agent_base_url"] == (
        "https://example.inference.ml.azure.com/v1"
    )


def test_rebuild_one_returns_false_when_no_run_dirs(tmp_path, capsys):
    model_dir = tmp_path / "Empty"
    model_dir.mkdir()
    assert rv.rebuild_one(model_dir) is False

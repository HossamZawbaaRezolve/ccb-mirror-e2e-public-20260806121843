"""Tests for scripts/rejudge_run_nulls.py fallback stamp handling."""

from __future__ import annotations

import json
from pathlib import Path

import rejudge_run_nulls as rejudge


def _fallback_row(
    *,
    sid: str = "s-1",
    stamp: str = "medium",
    judgement: dict | None = None,
) -> dict:
    return {
        "index": 1,
        "scenario_id": sid,
        "status": "success",
        "result_dialog": [{"role": "user", "content": "hi"}],
        "judgement": judgement or {"rubric1": {"score": 1, "justification": "x"}},
        "judgement_error": None,
        "judgement_reasoning_effort_fallback": stamp,
    }


_REPORT = "benchmark-report-gpt-5.2-high.json"


def _write_report(run_dir: Path, rows: list[dict]) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "timestamp": "20260101_000000",
        "model_tag": "ModelA",
        "model_id": "ModelA",
        "judge_llm": "openai:gpt-4.1",
        "dialog_file": "test.json",
        "total_scenarios": len(rows),
        "successful": len(rows),
        "failed": 0,
        "results": rows,
    }
    (run_dir / _REPORT).write_text(
        json.dumps(report), encoding="utf-8",
    )


def _rejudge(run_dir: Path, monkeypatch, judge_out: dict) -> tuple[int, int]:
    monkeypatch.setattr(rejudge, "judge_conversation", lambda *a, **k: judge_out)
    return rejudge.rejudge_dir(
        run_dir,
        judge_endpoint="http://example.test",
        judge_token="token",
        judge_llm="openai:gpt-5.2",
        reasoning_effort="high",
        report_name=_REPORT,
        retry_fallback=True,
        workers=1,
    )


def _reload_row(run_dir: Path) -> dict:
    saved = json.loads((run_dir / _REPORT).read_text(encoding="utf-8"))
    return saved["results"][0]


def test_retry_fallback_error_preserves_stamp(tmp_path: Path, monkeypatch) -> None:
    run_dir = tmp_path / "ModelA" / "run-1"
    row = _fallback_row()
    orig_judgement = row["judgement"]
    _write_report(run_dir, [row])

    fixed, attempted = _rejudge(
        run_dir, monkeypatch, {"error": "API failure", "judgement": None},
    )

    assert attempted == 1
    assert fixed == 0
    saved_row = _reload_row(run_dir)
    assert saved_row["judgement_reasoning_effort_fallback"] == "medium"
    assert saved_row["judgement"] == orig_judgement
    assert saved_row["judgement_error"] == "API failure"


def test_retry_fallback_success_clears_stamp(tmp_path: Path, monkeypatch) -> None:
    run_dir = tmp_path / "ModelA" / "run-1"
    new_judgement = {"rubric1": {"score": 0, "justification": "new"}}
    _write_report(run_dir, [_fallback_row()])

    fixed, attempted = _rejudge(
        run_dir, monkeypatch, {"judgement": new_judgement, "error": None},
    )

    assert attempted == 1
    assert fixed == 1
    saved_row = _reload_row(run_dir)
    assert "judgement_reasoning_effort_fallback" not in saved_row
    assert saved_row["judgement"] == new_judgement
    assert saved_row["judgement_error"] is None


def test_retry_fallback_success_updates_stamp(tmp_path: Path, monkeypatch) -> None:
    run_dir = tmp_path / "ModelA" / "run-1"
    new_judgement = {"rubric1": {"score": 0, "justification": "new"}}
    _write_report(run_dir, [_fallback_row(stamp="medium")])

    fixed, attempted = _rejudge(
        run_dir,
        monkeypatch,
        {
            "judgement": new_judgement,
            "error": None,
            "reasoning_effort_fallback": "medium",
        },
    )

    assert attempted == 1
    assert fixed == 1
    saved_row = _reload_row(run_dir)
    assert saved_row["judgement_reasoning_effort_fallback"] == "medium"
    assert saved_row["judgement"] == new_judgement


def test_rejudge_run_nulls_recovers_error_judge(tmp_path: Path, monkeypatch) -> None:
    run_dir = tmp_path / "ModelA" / "run-1"
    row = {
        "index": 0,
        "scenario_id": "s1",
        "status": "error_judge",
        "result_dialog": [{"role": "user", "content": "hi"}],
        "num_turns": 2,
        "total_latency_seconds": 1.0,
        "judgement": None,
        "error": "judgement missing",
    }
    report = {
        "timestamp": "20260101_000000",
        "model_tag": "ModelA",
        "model_id": "ModelA",
        "judge_llm": "openai:gpt-4.1",
        "dialog_file": "test.json",
        "total_scenarios": 1,
        "successful": 0,
        "failed": 1,
        "results": [row],
    }
    run_dir.mkdir(parents=True)
    (run_dir / "benchmark-report.json").write_text(json.dumps(report), encoding="utf-8")

    monkeypatch.setattr(
        rejudge,
        "judge_conversation",
        lambda *a, **k: {"judgement": {"Total Score": {"score": 3.0}}, "error": None},
    )
    fixed, attempted = rejudge.rejudge_dir(
        run_dir,
        judge_endpoint="http://example.test",
        judge_token="token",
        judge_llm="openai:gpt-5.2",
        report_name="benchmark-report.json",
        workers=1,
    )
    assert attempted == 1
    assert fixed == 1
    saved = json.loads((run_dir / "benchmark-report.json").read_text(encoding="utf-8"))
    assert saved["results"][0]["status"] == "success"
    assert saved["results"][0]["judgement"] is not None
    assert "error" not in saved["results"][0]

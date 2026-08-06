"""Integration tests for ``run_single_model`` with collaborators mocked."""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

import benchmark.run_benchmark as rb


# ── Test helpers ────────────────────────────────────────────────────────────

def _make_args(*, output_subdir: str = "out") -> argparse.Namespace:
    return argparse.Namespace(
        dialogs="dvc-data/data/amazon_jeans_sample_20.json",
        model="FakeModel",
        models=None,
        max_workers=None,
        output_dir=output_subdir,
        limit=None,
        max_turns=4,
        skip_judge=True,
        judge_endpoint="",
        judge_llm="",
        judge_reasoning_effort="",
        build_index=False,
        mock=True,
        include_tool_messages=False,
        response_format="list",
        env_file=".env",
        rejudge_nulls=False,
        scenarios=None,
        runs=1,
        only_run=None,
    )


@dataclass
class _LLM:
    model: str = "stub"
    base_url: str = "http://stub"
    api_key: str = "stub-key"
    max_tokens: int | None = None
    native_tools: bool = True


def _stub_app_config():
    return MagicMock(llm=_LLM())


def _success_report(scenario_id: str, total_score: float, intent_score: int = 1) -> dict:
    return {
        "total": 1,
        "success": 1,
        "failed": 0,
        "results": [
            {
                "index": 0,
                "scenario_id": scenario_id,
                "status": "success",
                "total_latency_seconds": 0.1,
                "result_dialog": [{"role": "user", "content": "hi"}],
                "judgement": {
                    "Intent Understanding & User Guidance": {"score": intent_score, "justification": "j"},
                    "Total Score": {"score": total_score},
                },
            },
        ],
    }


@pytest.fixture
def stubs(tmp_path, monkeypatch):
    """Stub every collaborator of ``run_single_model`` and expose the mocks."""
    monkeypatch.setattr(rb, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(rb, "resolve_model", lambda key: ("FakeModel", "FakeModel"))
    monkeypatch.setattr(rb, "RAGRefiner", MagicMock(return_value=MagicMock()))
    monkeypatch.setattr(rb, "PureLLMAssistantAgent", MagicMock(return_value=MagicMock()))
    monkeypatch.setattr(rb, "ToolTraceLogger", MagicMock(return_value=MagicMock()))
    monkeypatch.setattr(rb, "CustomerEmulationAgent", MagicMock(return_value=MagicMock()))
    monkeypatch.setattr(rb, "_judge_env", lambda key: "")

    write_outputs = MagicMock()
    merge_outputs = MagicMock(wraps=rb.merge_scenario_results)
    monkeypatch.setattr(rb, "write_model_outputs", write_outputs)
    monkeypatch.setattr(rb, "merge_scenario_results", merge_outputs)

    return SimpleNamespace(
        tmp_path=tmp_path,
        monkeypatch=monkeypatch,
        write_outputs=write_outputs,
        merge_outputs=merge_outputs,
    )


def _invoke(args: argparse.Namespace,
            *,
            dialogs: list[dict] | None = None,
            dialog_hash: str = "abc") -> dict:
    return rb.run_single_model(
        "FakeModel",
        config=_stub_app_config(),
        search_tool=MagicMock(),
        dialogs=dialogs if dialogs is not None else [{"scenario_id": "s1"}],
        args=args,
        timestamp="2026-05-28T00:00:00Z",
        dialog_hash=dialog_hash,
    )


# ── Single-run paths ────────────────────────────────────────────────────────

def test_single_run_mock_mode_writes_conversations_and_full_output(stubs):
    synthetic_report = {
        "total": 1, "success": 1, "failed": 0,
        "results": [
            {"index": 0, "scenario_id": "s1", "status": "success",
             "total_latency_seconds": 0.1,
             "result_dialog": [{"role": "user", "content": "hi"}],
             "judgement": {"Total Score": {"score": 4.2}}},
        ],
    }
    rb_kwargs: dict = {}

    def _fake(**kwargs):
        rb_kwargs.update(kwargs)
        return synthetic_report

    stubs.monkeypatch.setattr(rb, "run_benchmark", _fake)

    dialogs = [{"scenario_id": "s1"}]
    result = _invoke(_make_args(), dialogs=dialogs, dialog_hash="deadbeef")

    # Return shape.
    assert result["model_tag"] == "FakeModel"
    assert result["report"] is synthetic_report
    assert result["output_dir"] == stubs.tmp_path / "out" / "FakeModel"

    # Per-scenario loop invocation.
    assert rb_kwargs["dialogs"] == dialogs
    assert rb_kwargs["skip_judge"] is True
    assert rb_kwargs["max_turns"] == 4

    # conversations.json reflects successful results.
    conv = json.loads((result["output_dir"] / "conversations.json").read_text(encoding="utf-8"))
    assert conv == [{"index": 0, "scenario_id": "s1",
                     "result_dialog": [{"role": "user", "content": "hi"}]}]

    stubs.merge_outputs.assert_called_once()
    full = json.loads(
        (result["output_dir"] / "benchmark-report.json").read_text(encoding="utf-8")
    )
    assert full["model_tag"] == "FakeModel"
    assert full["total_scenarios"] == 1
    assert full["successful"] == 1
    assert full["dialog_hash"] == "deadbeef"

    assert not (result["output_dir"] / ".lock").exists()


def test_scenario_filter_routes_through_merge_not_write(stubs):
    """--scenarios merges incrementally per scenario and once at batch end."""
    entry = {
        "index": 0, "scenario_id": "s1", "status": "success",
        "total_latency_seconds": 0.1,
        "result_dialog": [], "judgement": None,
    }
    stubs.monkeypatch.setattr(rb, "run_benchmark", lambda **kw: {
        "total": 1, "success": 1, "failed": 0,
        "results": [entry],
    })

    args = _make_args()
    args.scenarios = "s1"
    _invoke(args, dialogs=[{"scenario_id": "s1"}, {"scenario_id": "s2"}])

    assert stubs.merge_outputs.call_count >= 1
    stubs.write_outputs.assert_not_called()


# ── Multi-run paths ─────────────────────────────────────────────────────────

def test_multirun_with_one_crash_preserves_run_identity_and_aggregates(stubs):
    """3 runs, run-2 crashes: variance/best-run preserve original run numbers."""
    side_effects = [
        _success_report("s1", total_score=3.0, intent_score=0),
        RuntimeError("simulated judge timeout"),
        _success_report("s1", total_score=5.0, intent_score=1),
    ]

    def _fake(**_kwargs):
        eff = side_effects.pop(0)
        if isinstance(eff, Exception):
            raise eff
        return eff

    stubs.monkeypatch.setattr(rb, "run_benchmark", _fake)

    args = _make_args()
    args.runs = 3
    result = _invoke(args)
    out_dir = result["output_dir"]

    # Per-run directories.
    for rn in ("run-1", "run-2", "run-3"):
        assert (out_dir / rn).is_dir()

    # Crash marker only on run-2.
    err = json.loads((out_dir / "run-2" / "run-error.json").read_text(encoding="utf-8"))
    assert err["run_index"] == 2
    assert err["error_type"] == "RuntimeError"
    assert err["error_message"] == "simulated judge timeout"
    assert err["model_tag"] == "FakeModel"
    assert not (out_dir / "run-1" / "run-error.json").exists()
    assert not (out_dir / "run-3" / "run-error.json").exists()

    # Surviving runs wrote conversations.json.
    for rn in ("run-1", "run-3"):
        conv = json.loads((out_dir / rn / "conversations.json").read_text(encoding="utf-8"))
        assert conv == [{"index": 0, "scenario_id": "s1",
                         "result_dialog": [{"role": "user", "content": "hi"}]}]

    # write_model_outputs called exactly once per surviving run.
    assert stubs.write_outputs.call_count == 2
    assert sorted(c.args[0]["run_index"] for c in stubs.write_outputs.call_args_list) == [1, 3]

    # Variance report aggregates only the 2 surviving runs, preserving identity.
    variance = json.loads((out_dir / "variance-report.json").read_text(encoding="utf-8"))
    assert variance["num_runs"] == 2
    pr = variance["per_run"]
    assert pr["runs_completed"] == 2
    assert pr["runs_failed"] == 1
    assert pr["runs_attempted"] == 3
    # Invariant shared with scripts/rebuild_variance.py:
    assert pr["runs_failed"] == pr["runs_attempted"] - pr["runs_completed"]
    assert pr["run_total_scores"] == [3.0, 5.0]
    assert pr["run_indices"] == [1, 3]      # original run numbers
    assert pr["best_run_index"] == 1         # index into surviving list
    assert pr["best_run_num"] == 3           # original run number
    assert variance["metadata"]["num_runs"] == 3
    assert variance["metadata"]["best_run"] == "run-3"

    # best-run.txt matches metadata.
    assert (out_dir / "best-run.txt").read_text(encoding="utf-8").strip() == "run-3"

    # Returned dict points at run-3 (highest total score).
    assert result["best_run"] == "run-3"
    assert result["num_runs"] == 3
    assert result["report"]["results"][0]["judgement"]["Total Score"]["score"] == 5.0
    assert not (out_dir / ".lock").exists()


def test_multirun_all_crash_writes_marker_and_no_variance(stubs):
    def _always_crash(**_kwargs):
        raise RuntimeError("dead")

    stubs.monkeypatch.setattr(rb, "run_benchmark", _always_crash)

    args = _make_args()
    args.runs = 2
    result = _invoke(args)
    out_dir = result["output_dir"]

    assert (out_dir / "ALL-RUNS-FAILED.txt").exists()
    assert not (out_dir / "variance-report.json").exists()
    assert not (out_dir / "best-run.txt").exists()
    assert result["best_run"] is None
    assert result["num_runs"] == 0
    assert not (out_dir / ".lock").exists()


# ── --only-run paths ────────────────────────────────────────────────────────

def test_only_run_executes_single_run_and_skips_aggregation(stubs):
    """--only-run N runs only run-N and skips aggregation."""
    calls = {"n": 0}

    def _fake(**_kwargs):
        calls["n"] += 1
        return _success_report("s1", total_score=4.0)

    stubs.monkeypatch.setattr(rb, "run_benchmark", _fake)

    args = _make_args()
    args.runs = 5
    args.only_run = 3
    result = _invoke(args)
    out_dir = result["output_dir"]

    # Exactly one run executed; only run-3 dir created.
    assert calls["n"] == 1
    assert (out_dir / "run-3").is_dir()
    for skipped in ("run-1", "run-2", "run-4", "run-5"):
        assert not (out_dir / skipped).exists()

    # Aggregation artifacts NOT produced — that's rebuild_variance.py's job.
    assert not (out_dir / "variance-report.json").exists()
    assert not (out_dir / "best-run.txt").exists()

    # Return shape from the only-run branch.
    assert result["best_run"] == "run-3"
    assert result["num_runs"] == 1
    assert result["report"]["results"][0]["judgement"]["Total Score"]["score"] == 4.0

    # Per-run lock variant used + cleaned up; default lock never created.
    assert not (out_dir / ".lock.run-3").exists()
    assert not (out_dir / ".lock").exists()

    # run-3's outputs persisted exactly once.
    stubs.write_outputs.assert_called_once()
    assert stubs.write_outputs.call_args.args[0]["run_index"] == 3


def test_only_run_out_of_range_raises_and_cleans_lock(stubs):
    stubs.monkeypatch.setattr(rb, "run_benchmark", MagicMock())

    args = _make_args()
    args.runs = 3
    args.only_run = 7

    with pytest.raises(SystemExit, match="out of range"):
        _invoke(args)

    # Lock cleaned up even on validation failure (try/finally covers SystemExit).
    out_dir = stubs.tmp_path / "out" / "FakeModel"
    assert not (out_dir / ".lock.run-7").exists()


# ── Resume path ─────────────────────────────────────────────────────────────

def test_multirun_resume_reuses_existing_benchmark_report(stubs):
    """Existing run-N/benchmark-report.json is loaded, not re-executed."""
    # Pre-seed run-1 as if a prior invocation completed it.
    out_dir = stubs.tmp_path / "out" / "FakeModel"
    (out_dir / "run-1").mkdir(parents=True)
    prior = {
        "model_tag": "FakeModel", "model_id": "FakeModel",
        "total_scenarios": 1, "successful": 1, "failed": 0,
        "results": [
            {"index": 0, "scenario_id": "s1", "status": "success",
             "result_dialog": [{"role": "user", "content": "prior"}],
             "judgement": {
                 "Intent Understanding & User Guidance": {"score": 1, "justification": "j"},
                 "Total Score": {"score": 2.0},
             }},
        ],
    }
    (out_dir / "run-1" / "benchmark-report.json").write_text(
        json.dumps(prior), encoding="utf-8"
    )

    # run-2 is fresh and scores higher; run-1 must NOT be re-executed.
    executed: list[int] = []

    def _fake(**_kwargs):
        executed.append(len(executed) + 1)
        return _success_report("s1", total_score=4.0)

    stubs.monkeypatch.setattr(rb, "run_benchmark", _fake)

    args = _make_args()
    args.runs = 2
    result = _invoke(args)

    # Only one fresh run executed — run-1 was resumed.
    assert len(executed) == 1

    # write_model_outputs called only for the hot-executed run.
    assert stubs.write_outputs.call_count == 1
    assert stubs.write_outputs.call_args.args[0]["run_index"] == 2

    # Prior benchmark-report.json untouched.
    reloaded = json.loads(
        (out_dir / "run-1" / "benchmark-report.json").read_text(encoding="utf-8")
    )
    assert reloaded["results"][0]["result_dialog"] == [{"role": "user", "content": "prior"}]
    assert reloaded["results"][0]["judgement"]["Total Score"]["score"] == 2.0

    # Variance spans BOTH runs (resumed + fresh) with correct identity.
    variance = json.loads((out_dir / "variance-report.json").read_text(encoding="utf-8"))
    pr = variance["per_run"]
    assert variance["num_runs"] == 2
    assert pr["run_indices"] == [1, 2]
    assert pr["run_total_scores"] == [2.0, 4.0]
    assert pr["runs_completed"] == 2
    assert pr["runs_failed"] == 0
    assert pr["best_run_num"] == 2
    assert result["best_run"] == "run-2"
    assert not (out_dir / ".lock").exists()


def test_multirun_partial_resume_executes_remaining_scenarios(stubs):
    """A partial run-1 checkpoint resumes instead of being skipped or wiped."""
    out_dir = stubs.tmp_path / "out" / "FakeModel"
    run1 = out_dir / "run-1"
    run1.mkdir(parents=True)
    prior = {
        "model_tag": "FakeModel",
        "model_id": "FakeModel",
        "total_scenarios": 2,
        "successful": 1,
        "failed": 0,
        "results": [
            {
                "index": 0,
                "scenario_id": "s1",
                "status": "success",
                "result_dialog": [{"role": "user", "content": "prior"}],
                "judgement": {"Total Score": {"score": 2.0}},
            },
        ],
    }
    (run1 / "benchmark-report.json").write_text(json.dumps(prior), encoding="utf-8")
    (run1 / "tool-traces.jsonl").write_text('{"tool_name":"catalog_search"}\n', encoding="utf-8")

    executed: list[Path | None] = []

    def _fake(**kwargs):
        executed.append(kwargs.get("checkpoint_dir"))
        return {
            "total": 2,
            "success": 2,
            "failed": 0,
            "results": prior["results"] + [
                {
                    "index": 1,
                    "scenario_id": "s2",
                    "status": "success",
                    "result_dialog": [{"role": "user", "content": "new"}],
                    "judgement": {"Total Score": {"score": 4.0}},
                },
            ],
        }

    stubs.monkeypatch.setattr(rb, "run_benchmark", _fake)

    args = _make_args()
    args.runs = 2
    result = _invoke(args, dialogs=[{"scenario_id": "s1"}, {"scenario_id": "s2"}])
    out_dir = result["output_dir"]

    assert len(executed) == 2
    assert executed[0] == run1
    assert executed[1] == out_dir / "run-2"
    assert (run1 / "tool-traces.jsonl").read_text(encoding="utf-8") != ""
    assert stubs.write_outputs.call_count == 2

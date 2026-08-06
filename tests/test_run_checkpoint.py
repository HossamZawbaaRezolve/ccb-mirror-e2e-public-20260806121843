"""End-to-end tests for per-scenario checkpoint + resume."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock, patch


from benchmark.conversation import run_benchmark
from benchmark.output import (
    _atomic_write_json,
    is_resumable_success,
    is_run_report_complete,
    load_run_report,
    row_needs_judge_recovery,
    write_run_checkpoint,
)


def test_atomic_write_json_produces_valid_file(tmp_path: Path) -> None:
    target = tmp_path / "nested" / "report.json"
    payload = {"ok": True, "n": 3}
    _atomic_write_json(target, payload)
    assert target.is_file()
    assert json.loads(target.read_text(encoding="utf-8")) == payload
    assert not list(tmp_path.rglob("*.tmp"))


def test_is_resumable_success_requires_judgement_when_judging() -> None:
    judgeable = [
        {"role": "user", "content": "Need jeans"},
        {"role": "assistant", "content": "Here are some options."},
    ]
    judged = {
        "scenario_id": "s1",
        "status": "success",
        "num_turns": 3,
        "result_dialog": judgeable,
        "judgement": {"Total Score": {"score": 4.0}},
    }
    missing = {
        "scenario_id": "s2",
        "status": "success",
        "num_turns": 3,
        "result_dialog": judgeable,
        "judgement": None,
    }
    # Non-judgeable dialog — generation finishes with judgement=None; resume
    # must treat that as permanently done (same rule as conversation.py).
    non_judgeable = {
        "scenario_id": "s3",
        "status": "success",
        "num_turns": 1,
        "result_dialog": [
            {"role": "system", "content": "you are a bot"},
            {"role": "assistant", "content": ""},
        ],
        "judgement": None,
    }
    # Tool-call turns are inlined by judge prep → judgeable → not finished
    # until scored (must not resume-loop as "done").
    toolish = {
        "scenario_id": "s4",
        "status": "success",
        "result_dialog": [
            {"role": "user", "content": "find jeans"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [{"function": {"name": "search", "arguments": "{}"}}],
            },
            {"role": "tool", "content": "[]"},
        ],
        "judgement": None,
    }
    # success + null judgement without a dialog cannot prove non-judgeable.
    no_dialog = {
        "scenario_id": "s5",
        "status": "success",
        "num_turns": 1,
        "judgement": None,
    }

    assert is_resumable_success(judged, skip_judge=False) is True
    assert is_resumable_success(missing, skip_judge=False) is False
    assert is_resumable_success(missing, skip_judge=True) is True
    assert is_resumable_success(non_judgeable, skip_judge=False) is True
    assert is_resumable_success(toolish, skip_judge=False) is False
    assert is_resumable_success(no_dialog, skip_judge=False) is False
    assert row_needs_judge_recovery(missing) is True
    assert row_needs_judge_recovery(non_judgeable) is False
    assert row_needs_judge_recovery(toolish) is True
    assert row_needs_judge_recovery(no_dialog) is False


def test_run_benchmark_checkpoint_and_resume_skips_success(tmp_path: Path) -> None:
    run_dir = tmp_path / "Model" / "run-1"
    run_dir.mkdir(parents=True)

    dialogs = [
        {"scenario_id": "s1", "result_dialog": [{"role": "user", "content": "hi"}]},
        {"scenario_id": "s2", "result_dialog": [{"role": "user", "content": "bye"}]},
    ]
    checkpoint_meta = {
        "timestamp": "t",
        "model_tag": "Model",
        "model_id": "Model",
        "dialog_file": "dialogs.json",
        "dialog_hash": "abc",
        "judge_llm": "openai:gpt-5.2",
        "run_index": 1,
        "num_runs": 2,
    }

    conv_payload = {
        "result_dialog": [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "hello"},
        ],
        "turn_details": [],
        "num_turns": 2,
        "total_latency_seconds": 1.0,
    }
    judgement = {"judgement": {"Total Score": {"score": 5.0}}, "error": None}

    call_log: list[str] = []

    def fake_conv(**_kwargs):
        return conv_payload

    def fake_judge(_messages, **_kwargs):
        sid = "s1" if len(call_log) == 0 else "s2"
        call_log.append(sid)
        return judgement

    assistant = MagicMock()
    customer = MagicMock()

    with patch("benchmark.conversation.run_conversation", side_effect=fake_conv):
        with patch("benchmark.conversation.judge_conversation", side_effect=fake_judge):
            first = run_benchmark(
                assistant=assistant,
                customer=customer,
                dialogs=dialogs,
                checkpoint_dir=run_dir,
                checkpoint_meta=checkpoint_meta,
                project_root=tmp_path,
            )

    assert first["success"] == 2
    assert call_log == ["s1", "s2"]
    report = load_run_report(run_dir / "benchmark-report.json")
    assert report is not None
    assert report.get("checkpoint") is True
    assert len(report["results"]) == 2
    assert (run_dir / "conversations.json").is_file()
    assert (run_dir / "judge-results.json").is_file()

    call_log.clear()
    with patch("benchmark.conversation.run_conversation", side_effect=fake_conv):
        with patch("benchmark.conversation.judge_conversation", side_effect=fake_judge):
            second = run_benchmark(
                assistant=assistant,
                customer=customer,
                dialogs=dialogs,
                checkpoint_dir=run_dir,
                checkpoint_meta=checkpoint_meta,
                project_root=tmp_path,
            )

    assert second["success"] == 2
    assert call_log == []
    assert len(second["results"]) == 2


def test_run_benchmark_retries_error_judge_on_resume(tmp_path: Path) -> None:
    run_dir = tmp_path / "Model" / "run-1"
    run_dir.mkdir(parents=True)

    write_run_checkpoint(
        {
            **{
                "timestamp": "t",
                "model_tag": "Model",
                "model_id": "Model",
                "dialog_file": "dialogs.json",
                "dialog_hash": "abc",
                "judge_llm": "openai:gpt-5.2",
                "run_index": 1,
                "num_runs": 2,
            },
            "total_scenarios": 1,
            "successful": 0,
            "failed": 1,
            "checkpoint": True,
            "checkpoint_scenarios": 1,
            "results": [
                {
                    "index": 0,
                    "scenario_id": "s1",
                    "status": "error_judge",
                    "result_dialog": [{"role": "user", "content": "hi"}],
                    "num_turns": 2,
                    "judgement": None,
                    "error": "judgement missing",
                },
            ],
        },
        run_dir,
        project_root=tmp_path,
    )

    dialogs = [{"scenario_id": "s1", "result_dialog": [{"role": "user", "content": "hi"}]}]
    checkpoint_meta = {
        "timestamp": "t",
        "model_tag": "Model",
        "model_id": "Model",
        "dialog_file": "dialogs.json",
        "dialog_hash": "abc",
        "judge_llm": "openai:gpt-5.2",
        "run_index": 1,
        "num_runs": 2,
    }

    conv_payload = {
        "result_dialog": [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "hello"},
        ],
        "turn_details": [],
        "num_turns": 2,
        "total_latency_seconds": 1.0,
    }
    judge_calls = 0

    with patch("benchmark.conversation.run_conversation", return_value=conv_payload):
        with patch(
            "benchmark.conversation.judge_conversation",
            return_value={"judgement": {"Total Score": {"score": 4.0}}, "error": None},
        ) as judge_mock:
            report = run_benchmark(
                assistant=MagicMock(),
                customer=MagicMock(),
                dialogs=dialogs,
                checkpoint_dir=run_dir,
                checkpoint_meta=checkpoint_meta,
                project_root=tmp_path,
            )
            judge_calls = judge_mock.call_count

    assert judge_calls == 1
    assert report["success"] == 1
    assert report["results"][0]["status"] == "success"


def test_row_needs_judge_recovery_includes_error_judge() -> None:
    assert row_needs_judge_recovery({
        "status": "error_judge",
        "result_dialog": [{"role": "user", "content": "hi"}],
    })
    assert not row_needs_judge_recovery({
        "status": "success",
        "num_turns": 3,
        "result_dialog": [{"role": "user", "content": "hi"}],
        "judgement": {"Total Score": {"score": 4.0}},
    })


def test_row_needs_judge_recovery_uses_judgeable_dialog_not_num_turns() -> None:
    dialog = [
        {"role": "user", "content": "Need jeans"},
        {"role": "assistant", "content": "Here are some options."},
    ]
    assert row_needs_judge_recovery({
        "status": "success",
        "num_turns": 1,
        "result_dialog": dialog,
        "judgement": None,
    })
    assert not row_needs_judge_recovery({
        "status": "success",
        "num_turns": 1,
        "result_dialog": [
            {"role": "user", "content": "Need jeans"},
            {"role": "assistant", "content": ""},
        ],
        "judgement": None,
    })


def test_is_run_report_complete_requires_resumable_success() -> None:
    dialogs = [{"scenario_id": "s1"}, {"scenario_id": "s2"}]
    incomplete = {
        "results": [
            {"scenario_id": "s1", "status": "success", "num_turns": 2, "judgement": {"x": 1}},
            {"scenario_id": "s2", "status": "error_judge", "num_turns": 2, "judgement": None},
        ],
    }
    complete = {
        "results": [
            {"scenario_id": "s1", "status": "success", "num_turns": 2, "judgement": {"x": 1}},
            {"scenario_id": "s2", "status": "success", "num_turns": 2, "judgement": {"x": 1}},
        ],
    }
    assert not is_run_report_complete(incomplete, dialogs)
    assert is_run_report_complete(complete, dialogs)


def test_opening_user_messages_ignores_later_golden_turns() -> None:
    from benchmark.conversation import _opening_user_messages

    multi = [
        {"role": "user", "content": "opener"},
        {"role": "assistant", "content": "legacy golden assistant line"},
        {"role": "user", "content": "legacy follow-up"},
    ]
    assert _opening_user_messages(multi) == [{"role": "user", "content": "opener"}]

"""Conversation loop — multi-turn exchange between customer emulation and assistant."""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any, Callable

from llm537.agent_runtime import PureLLMAssistantAgent
from benchmark.customer import CustomerEmulationAgent, END_MARKER, CustomerDialogMode
from benchmark.judge import judge_conversation

MAX_TURNS = 10


def _tprint(*args: Any, **kwargs: Any) -> None:
    """Thread-safe print — imported by other modules too."""
    import threading
    _tprint._lock = getattr(_tprint, "_lock", threading.Lock())  # type: ignore[attr-defined]
    with _tprint._lock:  # type: ignore[attr-defined]
        print(*args, **kwargs)


SCENARIO_TIMEOUT = int(os.getenv("SCENARIO_TIMEOUT", "300"))  # max wall-clock seconds per scenario (override via env)


class ScenarioTimeoutError(Exception):
    """Raised when a scenario exceeds the wall-clock time limit."""


def _opening_user_messages(golden_messages: list[dict[str, Any]]) -> list[dict[str, str]]:
    """First user turn only — used for v3 CSV seed dialogs."""
    for m in golden_messages:
        if m.get("role") == "user":
            content = (m.get("content") or "").strip()
            if content:
                return [{"role": "user", "content": content}]
    return []


def run_conversation(
    customer: CustomerEmulationAgent,
    assistant: PureLLMAssistantAgent,
    golden_messages: list[dict[str, str]],
    max_turns: int = MAX_TURNS,
    include_tool_messages: bool = False,
    scenario_timeout: float = SCENARIO_TIMEOUT,
    scenario_narrative: str = "",
    customer_dialog_mode: CustomerDialogMode = "golden",
) -> dict[str, Any]:
    """Run a multi-turn conversation between customer emulation and assistant agent.

    ``customer_dialog_mode``:
      - ``golden`` (default, v2): full ``golden_messages`` in the customer system prompt.
      - ``seed`` (v3 CSV seeds): opening user line + ``scenario_narrative`` only.
    """
    prompt_messages = (
        _opening_user_messages(golden_messages)
        if customer_dialog_mode == "seed"
        else golden_messages
    )
    system_prompt = customer.build_system_prompt(
        prompt_messages,
        scenario_narrative,
        dialog_mode=customer_dialog_mode,
    )
    conversation: list[dict[str, Any]] = []
    turn_details: list[dict[str, Any]] = []
    total_latency = 0.0
    wall_start = time.perf_counter()

    opening_msg: str | None = None

    for turn in range(max_turns):
        if time.perf_counter() - wall_start > scenario_timeout:
            raise ScenarioTimeoutError(
                f"Scenario exceeded {scenario_timeout}s wall-clock limit"
            )
        # --- Customer turn ---
        if turn == 0 and golden_messages and golden_messages[0]["role"] == "user":
            customer_msg = golden_messages[0]["content"]
            opening_msg = customer_msg
        else:
            customer_view = [
                m for m in conversation
                if m.get("role") in ("user", "assistant") and not m.get("tool_calls")
            ]
            customer_msg = customer.generate_turn(system_prompt, customer_view)
            if END_MARKER in customer_msg:
                break
            # Guard: if the customer LLM "resets" by repeating the opening
            # message verbatim, re-prompt once with an explicit nudge
            # appended to the system prompt (avoids consecutive same-role
            # messages in the chat history).
            # If it still repeats, end the conversation gracefully.
            if opening_msg and customer_msg.strip() == opening_msg.strip():
                nudge = (
                    "\n\nCRITICAL: You just repeated your very first question "
                    "word-for-word. That is not allowed. Read the assistant's "
                    "last reply and respond to it naturally — ask a follow-up, "
                    "narrow your preferences, or end the conversation with "
                    "#END_OF_DIALOGUE if the goal cannot be met."
                )
                customer_msg = customer.generate_turn(
                    system_prompt + nudge,
                    customer_view,
                )
                if END_MARKER in customer_msg:
                    break
                if customer_msg.strip() == opening_msg.strip():
                    break  # still looping — end conversation
        conversation.append({"role": "user", "content": customer_msg})

        # --- Assistant turn ---
        t0 = time.perf_counter()
        agent_output = assistant.run(
            user_query=customer_msg,
            conversation_history=conversation[:-1],
        )
        latency = time.perf_counter() - t0
        total_latency += latency

        assistant_msg = agent_output["assistant_message"]
        if include_tool_messages:
            conversation.extend(agent_output.get("tool_messages", []))
        conversation.append({"role": "assistant", "content": assistant_msg})

        turn_details.append({
            "turn": turn + 1,
            "user": customer_msg,
            "assistant": assistant_msg,
            "refinement_summary": agent_output.get("refinement_summary", ""),
            "search_result_count": len(agent_output.get("top_results", [])),
            "latency_seconds": round(latency, 3),
        })

    return {
        "result_dialog": conversation,
        "turn_details": turn_details,
        "num_turns": len(turn_details),
        "total_latency_seconds": round(total_latency, 3),
    }


def run_benchmark(
    assistant: PureLLMAssistantAgent,
    customer: CustomerEmulationAgent,
    dialogs: list[dict[str, Any]],
    max_turns: int = MAX_TURNS,
    judge_endpoint: str = "",
    judge_token: str = "",
    judge_llm: str = "",
    judge_reasoning_effort: str = "",
    skip_judge: bool = False,
    include_tool_messages: bool = False,
    scenario_timeout: float | None = None,
    log_prefix: str = "",
    checkpoint_dir: Path | None = None,
    checkpoint_meta: dict[str, Any] | None = None,
    project_root: Path | None = None,
    on_scenario_complete: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Run full benchmark: conversation generation + judgement scoring."""
    timeout = SCENARIO_TIMEOUT if scenario_timeout is None else scenario_timeout
    prefix = f"{log_prefix} " if log_prefix else ""

    prior_results: list[dict[str, Any]] = []
    if checkpoint_dir is not None:
        from benchmark.output import is_resumable_success, load_run_report

        prior = load_run_report(checkpoint_dir / "benchmark-report.json")
        if prior:
            prior_results = [
                r for r in prior.get("results", [])
                if is_resumable_success(r, skip_judge=skip_judge)
            ]
    skip_ids = {r["scenario_id"] for r in prior_results}
    results: list[dict[str, Any]] = list(prior_results)

    for i, dialog in enumerate(dialogs):
        scenario_id = dialog.get("scenario_id", f"unknown_{dialog.get('index', 0)}")
        if scenario_id in skip_ids:
            _tprint(f"{prefix}[{i + 1}/{len(dialogs)}] Scenario: {scenario_id} (resume: skip)")
            continue

        _tprint(f"{prefix}[{i + 1}/{len(dialogs)}] Scenario: {scenario_id}")

        golden_messages = dialog["result_dialog"]
        scenario_narrative = dialog.get("scenario_narrative", "")
        customer_dialog_mode: CustomerDialogMode = (
            "seed" if dialog.get("seed_dialog_bootstrap") else "golden"
        )
        # Tag tool-trace events with the active scenario for resume-safe logs.
        if hasattr(assistant, "trace_context"):
            assistant.trace_context = {"scenario_id": scenario_id}

        # --- Generate conversation ---
        try:
            conv = run_conversation(
                customer=customer,
                assistant=assistant,
                golden_messages=golden_messages,
                max_turns=max_turns,
                include_tool_messages=include_tool_messages,
                scenario_timeout=timeout,
                scenario_narrative=scenario_narrative,
                customer_dialog_mode=customer_dialog_mode,
            )
            _tprint(f"{prefix}  Generated {conv['num_turns']} turns in {conv['total_latency_seconds']}s")
        except Exception as exc:
            _tprint(f"{prefix}  FAILED (conversation): {exc}")
            entry = {
                "index": i,
                "scenario_id": scenario_id,
                "status": "error_conversation",
                "error": str(exc),
            }
            results = [r for r in results if r.get("scenario_id") != scenario_id]
            results.append(entry)
            if checkpoint_dir is not None and checkpoint_meta is not None:
                _checkpoint_run(
                    results, dialogs, checkpoint_dir, checkpoint_meta, project_root=project_root,
                )
            if on_scenario_complete is not None:
                on_scenario_complete(entry)
            continue

        # --- Judge ---
        judgement_data: dict[str, Any] = {"judgement": None, "error": None}
        from benchmark.judge import has_judgeable_dialog

        has_valid_dialog = has_judgeable_dialog(conv["result_dialog"])
        if not skip_judge and has_valid_dialog:
            try:
                judgement_data = judge_conversation(
                    conv["result_dialog"],
                    endpoint=judge_endpoint,
                    token=judge_token,
                    llm=judge_llm,
                    reasoning_effort=judge_reasoning_effort,
                )
                if judgement_data["error"]:
                    _tprint(f"{prefix}  Judge warning: {judgement_data['error']}")
                else:
                    _tprint(f"{prefix}  Judged OK")
            except Exception as exc:
                judgement_data = {"judgement": None, "error": str(exc)}
                _tprint(f"{prefix}  Judge error: {exc}")

        judged_ok = (
            skip_judge
            or not has_valid_dialog
            or judgement_data["judgement"] is not None
        )
        if judged_ok:
            status = "success"
            error_msg = None
        else:
            status = "error_judge"
            error_msg = judgement_data["error"] or "judgement missing"

        entry = {
            "index": i,
            "scenario_id": scenario_id,
            "status": status,
            "result_dialog": conv["result_dialog"],
            "turn_details": conv["turn_details"],
            "num_turns": conv["num_turns"],
            "total_latency_seconds": conv["total_latency_seconds"],
            "judgement": judgement_data["judgement"],
            "judgement_error": judgement_data["error"],
        }
        if error_msg is not None:
            entry["error"] = error_msg
        results = [r for r in results if r.get("scenario_id") != scenario_id]
        results.append(entry)
        if checkpoint_dir is not None and checkpoint_meta is not None:
            _checkpoint_run(
                results, dialogs, checkpoint_dir, checkpoint_meta, project_root=project_root,
            )
        if on_scenario_complete is not None:
            on_scenario_complete(entry)

    num_success = sum(1 for r in results if r.get("status") == "success")
    num_failed = sum(1 for r in results if r.get("status") != "success")
    return {
        "total": len(dialogs),
        "success": num_success,
        "failed": num_failed,
        "results": results,
    }


def _checkpoint_run(
    results: list[dict[str, Any]],
    dialogs: list[dict[str, Any]],
    checkpoint_dir: Path,
    checkpoint_meta: dict[str, Any],
    *,
    project_root: Path | None,
) -> None:
    from benchmark.output import write_run_checkpoint

    num_success = sum(1 for r in results if r.get("status") == "success")
    num_failed = sum(1 for r in results if r.get("status") != "success")
    full_output = {
        **checkpoint_meta,
        "total_scenarios": len(dialogs),
        "successful": num_success,
        "failed": num_failed,
        "results": results,
        "checkpoint": True,
        "checkpoint_scenarios": len(results),
    }
    write_run_checkpoint(full_output, checkpoint_dir, project_root=project_root)

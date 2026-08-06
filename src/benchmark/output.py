"""Output helpers — summary building, file writing, merge/rejudge modes."""

from __future__ import annotations

import json
import os
import unicodedata
from pathlib import Path
from typing import Any

from benchmark.conversation import _tprint
from benchmark.judge import judge_conversation


def build_summary(
    report: dict[str, Any],
    model_tag: str,
    dialog_file: str,
    output_dir: Path,
    project_root: Path | None = None,
) -> str:
    """Build a human-readable summary table from the benchmark report."""
    results = report["results"]
    successful = [r for r in results if r["status"] == "success"]

    all_scores: dict[str, list[float]] = {}
    judged_count = 0
    for r in successful:
        j = r.get("judgement")
        if not j:
            continue
        judged_count += 1
        if isinstance(j, dict):
            for key, val in j.items():
                if isinstance(val, (int, float)):
                    all_scores.setdefault(key, []).append(float(val))
                elif isinstance(val, dict) and "score" in val:
                    all_scores.setdefault(key, []).append(float(val["score"]))

    avg_latency = 0.0
    if successful:
        avg_latency = sum(r["total_latency_seconds"] for r in successful) / len(successful)

    lines = [
        "=" * 65,
        "  Conversational Commerce Benchmark — Run Summary",
        "=" * 65,
        f"  Model           : {model_tag}",
        f"  Dialog file     : {dialog_file}",
        f"  Total scenarios : {report['total']}",
        f"  Successful      : {report['success']}",
        f"  Failed          : {report['failed']}",
        f"  Judged          : {judged_count}",
        f"  Avg latency     : {avg_latency:.2f}s per conversation",
        "-" * 65,
    ]

    if all_scores:
        lines.append("  Judge Scores (averages):")
        for rubric, scores in sorted(all_scores.items()):
            avg = sum(scores) / len(scores)
            lines.append(f"    {rubric:30s} : {avg:.2f}  (n={len(scores)})")
    else:
        lines.append("  Judge Scores: (none available)")

    try:
        display_dir = output_dir.relative_to(project_root) if project_root else output_dir
    except ValueError:
        display_dir = output_dir
    lines.extend([
        "-" * 65,
        f"  Outputs in      : {display_dir}",
        "=" * 65,
    ])
    return "\n".join(lines)


def is_resumable_success(result: dict[str, Any], *, skip_judge: bool = False) -> bool:
    """True when a prior result should be skipped on checkpoint resume.

    Matches ``conversation.run_benchmark`` finish rules: ``success`` + no
    judgement is permanently done only when the dialog is not judgeable.
    Missing ``result_dialog`` cannot prove that — treat as not resumable.
    """
    if result.get("status") != "success" or not result.get("scenario_id"):
        return False
    if skip_judge:
        return True
    if result.get("judgement") is not None:
        return True
    dialog = result.get("result_dialog")
    if not dialog:
        return False
    from benchmark.judge import has_judgeable_dialog

    return not has_judgeable_dialog(dialog)


def row_needs_judge_recovery(result: dict[str, Any]) -> bool:
    """True when a scored dialog exists but judgement is missing or failed."""
    if not result.get("result_dialog"):
        return False
    if result.get("status") == "error_judge":
        return True
    if result.get("status") != "success" or result.get("judgement") is not None:
        return False
    from benchmark.judge import has_judgeable_dialog

    return has_judgeable_dialog(result["result_dialog"])


def is_run_report_complete(
    report: dict[str, Any],
    dialogs: list[dict[str, Any]],
    *,
    skip_judge: bool = False,
) -> bool:
    """True when every scenario is present and resumably successful."""
    expected = {d.get("scenario_id") for d in dialogs if d.get("scenario_id")}
    if not expected:
        return False
    by_id = {
        r.get("scenario_id"): r
        for r in report.get("results", [])
        if r.get("scenario_id")
    }
    if expected - by_id.keys():
        return False
    return all(
        is_resumable_success(by_id[sid], skip_judge=skip_judge)
        for sid in expected
    )


def load_run_report(report_path: Path) -> dict[str, Any] | None:
    if not report_path.is_file():
        return None
    try:
        return json.loads(report_path.read_text(encoding="utf-8-sig"))
    except (json.JSONDecodeError, OSError):
        return None


def _atomic_write_text(path: Path, content: str) -> None:
    """Write via temp file + replace so readers never see a partial JSON file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    try:
        tmp.write_text(content, encoding="utf-8")
        tmp.replace(path)
    finally:
        if tmp.exists():
            tmp.unlink(missing_ok=True)


def _atomic_write_json(path: Path, payload: Any) -> None:
    _atomic_write_text(path, json.dumps(payload, indent=2, ensure_ascii=False) + "\n")


def _persist_run_outputs(
    full_output: dict[str, Any],
    output_dir: Path,
    *,
    project_root: Path | None = None,
) -> str:
    """Write benchmark-report.json, judge-results.json, conversations.json, summary.txt."""
    results = full_output["results"]
    model_tag = full_output["model_tag"]
    dialog_file = full_output.get("dialog_file", "unknown")

    report_path = output_dir / "benchmark-report.json"
    _atomic_write_json(report_path, full_output)

    judge_results = [
        {
            "index": r["index"],
            "scenario_id": r["scenario_id"],
            "judgement": r.get("judgement"),
            "judgement_error": r.get("judgement_error"),
        }
        for r in results
        if r["status"] == "success"
    ]
    judge_path = output_dir / "judge-results.json"
    _atomic_write_json(judge_path, judge_results)

    conversations = [
        {
            "index": r["index"],
            "scenario_id": r["scenario_id"],
            "result_dialog": r["result_dialog"],
        }
        for r in results
        if r["status"] == "success"
    ]
    conv_path = output_dir / "conversations.json"
    _atomic_write_json(conv_path, conversations)

    report_for_summary = {
        "total": full_output["total_scenarios"],
        "success": full_output["successful"],
        "failed": full_output["failed"],
        "results": results,
    }
    summary = build_summary(report_for_summary, model_tag, dialog_file, output_dir,
                            project_root=project_root)
    summary_path = output_dir / "summary.txt"
    _atomic_write_text(summary_path, summary + "\n")
    return summary


def write_run_checkpoint(
    full_output: dict[str, Any],
    output_dir: Path,
    *,
    project_root: Path | None = None,
) -> None:
    """Persist per-scenario checkpoint without printing the summary table."""
    _persist_run_outputs(full_output, output_dir, project_root=project_root)


def write_model_outputs(
    full_output: dict[str, Any],
    output_dir: Path,
    project_root: Path | None = None,
) -> None:
    """Persist benchmark-report.json, judge-results.json, and summary.txt."""
    summary = _persist_run_outputs(full_output, output_dir, project_root=project_root)
    print(f"\n{summary}", flush=True)


def write_model_outputs_quiet(
    full_output: dict[str, Any],
    output_dir: Path,
    project_root: Path | None = None,
) -> None:
    """Persist run outputs without printing the summary table."""
    _persist_run_outputs(full_output, output_dir, project_root=project_root)


def _scenario_merge_key(scenario_id: str) -> str:
    normalized = unicodedata.normalize("NFKD", scenario_id)
    ascii_only = normalized.encode("ascii", "ignore").decode("ascii")
    return ascii_only.casefold()


def _merge_failed_rerun_row(existing: dict[str, Any], rerun: dict[str, Any]) -> dict[str, Any]:
    """Keep the canonical scenario_id/index but record the latest rerun attempt."""
    updated = dict(existing)
    for key in (
        "status",
        "error",
        "judgement_error",
        "judgement",
        "num_turns",
        "total_latency_seconds",
        "turn_details",
        "result_dialog",
    ):
        if key in rerun:
            updated[key] = rerun[key]
    return updated


def ensure_run_artifact_scaffold(
    output_dir: Path,
    *,
    model_tag: str,
    model_id: str,
    dialog_file: str,
    timestamp: str,
    dialog_hash: str = "",
    agent_base_url: str = "",
    judge_llm: str | None = None,
    judge_reasoning_effort: str | None = None,
) -> None:
    """Create empty run artifacts so incremental merges can checkpoint mid-batch."""
    output_dir.mkdir(parents=True, exist_ok=True)
    report_path = output_dir / "benchmark-report.json"
    # Companion files may be missing even when a report already exists (e.g.
    # copied/partial artifacts); create them so incremental merges don't crash.
    for companion in ("conversations.json", "judge-results.json"):
        companion_path = output_dir / companion
        if not companion_path.exists():
            _atomic_write_json(companion_path, [])
    if report_path.exists():
        return
    seed = {
        "timestamp": timestamp,
        "model_tag": model_tag,
        "model_id": model_id,
        "agent_base_url": agent_base_url,
        "dialog_file": dialog_file,
        "dialog_hash": dialog_hash,
        "total_scenarios": 0,
        "successful": 0,
        "failed": 0,
        "results": [],
        "judge_llm": judge_llm,
        "judge_reasoning_effort": judge_reasoning_effort or None,
    }
    _atomic_write_json(report_path, seed)


def merge_scenario_results(
    report: dict[str, Any],
    output_dir: Path,
    model_tag: str,
    model_id: str,
    dialog_file: str,
    timestamp: str,
    prefix: str,
    project_root: Path | None = None,
    *,
    print_summary: bool = True,
) -> None:
    """Merge re-run scenario results into benchmark-report.json, conversations.json,
    and judge-results.json, then regenerate summary.txt.

    Matching is strictly by scenario_id (NFKD/casefold normalized). Positional
    fallback is intentionally avoided — it previously caused unrelated entries
    to be overwritten on single-scenario re-runs.
    """
    rerun_by_sid = {r["scenario_id"]: r for r in report["results"]}
    rerun_by_merge_key = {_scenario_merge_key(r["scenario_id"]): r for r in report["results"]}
    rerun_sids = set(rerun_by_sid.keys())
    replaced = 0

    # ── Merge into benchmark-report.json ─────────────────────────────────
    report_path = output_dir / "benchmark-report.json"
    existing = json.loads(report_path.read_text(encoding="utf-8-sig"))
    merged_results = []
    merged_report_sids: set[str] = set()
    for r in existing["results"]:
        sid = r["scenario_id"]
        merge_key = _scenario_merge_key(sid)
        new_r = rerun_by_merge_key.get(merge_key)
        if new_r is not None:
            if new_r["status"] == "success":
                merged_results.append(new_r)
                replaced += 1
            else:
                merged_results.append(_merge_failed_rerun_row(r, new_r))
                replaced += 1
        else:
            merged_results.append(r)
        merged_report_sids.add(merge_key)
    # Append scenarios not yet in the report (first-pass incremental checkpoint,
    # or recovery of rows that were never written). Include failures so a kill
    # mid-batch still leaves a resumable report on disk.
    for r in report["results"]:
        mk = _scenario_merge_key(r["scenario_id"])
        if mk not in merged_report_sids:
            merged_results.append(r)
            replaced += 1
            merged_report_sids.add(mk)

    # Report row order = canonical. Reorder conv/judge to match + re-stamp index
    # so a recovery rerun can't leave the 3 files divergently ordered (audit_runs).
    canonical_order = {
        _scenario_merge_key(r["scenario_id"]): i for i, r in enumerate(merged_results)
    }

    def _canonical_pos(entry: dict[str, Any]) -> int:
        return canonical_order.get(_scenario_merge_key(entry["scenario_id"]), len(canonical_order))

    for i, r in enumerate(merged_results):
        r["index"] = i
    existing["results"] = merged_results
    existing["timestamp"] = timestamp
    existing["total_scenarios"] = len(merged_results)
    existing["successful"] = sum(1 for r in merged_results if r["status"] == "success")
    existing["failed"] = sum(1 for r in merged_results if r["status"] != "success")
    _atomic_write_json(report_path, existing)
    _tprint(f"{prefix} Merged {replaced}/{len(rerun_sids)} scenarios into benchmark-report.json")

    # ── Merge into conversations.json ────────────────────────────────────
    conv_path = output_dir / "conversations.json"
    existing_convos = json.loads(conv_path.read_text(encoding="utf-8-sig"))
    merged_convos = []
    merged_conv_sids: set[str] = set()
    for c in existing_convos:
        sid = c["scenario_id"]
        merge_key = _scenario_merge_key(sid)
        new_r = rerun_by_merge_key.get(merge_key)
        if new_r is not None:
            if new_r["status"] == "success":
                merged_convos.append({
                    "index": new_r["index"],
                    "scenario_id": sid,
                    "result_dialog": new_r["result_dialog"],
                })
                merged_conv_sids.add(_scenario_merge_key(sid))
            else:
                merged_convos.append(c)
                merged_conv_sids.add(_scenario_merge_key(sid))
        else:
            merged_convos.append(c)
            merged_conv_sids.add(_scenario_merge_key(sid))
    # Append new scenarios that weren't in the original (e.g. previously failed)
    for r in report["results"]:
        mk = _scenario_merge_key(r["scenario_id"])
        if mk not in merged_conv_sids and r["status"] == "success":
            merged_convos.append({
                "index": r["index"],
                "scenario_id": r["scenario_id"],
                "result_dialog": r["result_dialog"],
            })
    merged_convos.sort(key=_canonical_pos)
    for c in merged_convos:
        c["index"] = _canonical_pos(c)
    _atomic_write_json(conv_path, merged_convos)

    # ── Merge into judge-results.json ────────────────────────────────────
    judge_path = output_dir / "judge-results.json"
    existing_judges = json.loads(judge_path.read_text(encoding="utf-8-sig"))
    merged_judges = []
    merged_judge_sids: set[str] = set()
    for j in existing_judges:
        sid = j["scenario_id"]
        merge_key = _scenario_merge_key(sid)
        new_r = rerun_by_merge_key.get(merge_key)
        if new_r is not None:
            if new_r["status"] == "success":
                merged_judges.append({
                    "index": new_r["index"],
                    "scenario_id": sid,
                    "judgement": new_r.get("judgement"),
                    "judgement_error": new_r.get("judgement_error"),
                })
                merged_judge_sids.add(_scenario_merge_key(sid))
            else:
                merged_judges.append(j)
                merged_judge_sids.add(_scenario_merge_key(sid))
        else:
            merged_judges.append(j)
            merged_judge_sids.add(_scenario_merge_key(sid))
    # Append new scenarios that weren't in the original (e.g. previously failed)
    for r in report["results"]:
        mk = _scenario_merge_key(r["scenario_id"])
        if mk not in merged_judge_sids and r["status"] == "success" and r.get("judgement"):
            merged_judges.append({
                "index": r["index"],
                "scenario_id": r["scenario_id"],
                "judgement": r.get("judgement"),
                "judgement_error": r.get("judgement_error"),
            })
    merged_judges.sort(key=_canonical_pos)
    for j in merged_judges:
        j["index"] = _canonical_pos(j)
    _atomic_write_json(judge_path, merged_judges)

    # ── Regenerate summary.txt ───────────────────────────────────────────
    merged_report = {
        "total": existing["total_scenarios"],
        "success": existing["successful"],
        "failed": existing["failed"],
        "results": merged_results,
    }
    summary = build_summary(merged_report, model_tag, dialog_file, output_dir,
                            project_root=project_root)
    summary_path = output_dir / "summary.txt"
    _atomic_write_text(summary_path, summary + "\n")
    if print_summary:
        _tprint(f"\n{summary}")


def rejudge_nulls(
    model_keys: list[str],
    output_base: Path,
    judge_endpoint: str,
    judge_token: str,
    judge_llm: str,
    reasoning_effort: str = "",
) -> None:
    """Re-judge scenarios whose judgement is null in existing benchmark reports."""
    from benchmark.models import resolve_model

    for model_key in model_keys:
        model_tag, _ = resolve_model(model_key)
        output_dir = output_base / model_tag
        report_path = output_dir / "benchmark-report.json"

        if not report_path.exists():
            print(f"[{model_tag}] No benchmark-report.json found at {report_path}")
            continue

        with report_path.open("r", encoding="utf-8") as f:
            full_output = json.load(f)

        results = full_output["results"]
        null_results = [
            r for r in results
            if r["status"] == "success" and not r.get("judgement") and r.get("result_dialog")
        ]

        if not null_results:
            print(f"[{model_tag}] No null judgements — nothing to do")
            continue

        print(f"[{model_tag}] Re-judging {len(null_results)} scenario(s) with null judgement ...")
        fixed = 0
        for r in null_results:
            scenario_id = r["scenario_id"]
            print(f"  [{scenario_id}] Judging ...")
            jdata = judge_conversation(
                r["result_dialog"],
                endpoint=judge_endpoint,
                token=judge_token,
                llm=judge_llm,
                reasoning_effort=reasoning_effort,
            )
            if jdata["error"]:
                print(f"  [{scenario_id}] Judge warning: {jdata['error']}")
            else:
                r["judgement"] = jdata["judgement"]
                r["judgement_error"] = None
                print(f"  [{scenario_id}] Judged OK")
                fixed += 1

        print(f"[{model_tag}] Fixed {fixed}/{len(null_results)} null judgement(s)")
        full_output["judge_llm"] = judge_llm
        full_output["judge_reasoning_effort"] = reasoning_effort or None
        write_model_outputs(full_output, output_dir)

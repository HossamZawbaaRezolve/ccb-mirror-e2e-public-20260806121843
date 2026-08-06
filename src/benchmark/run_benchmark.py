"""End-to-end benchmark runner for the conversational-commerce pipeline.

Orchestrates the full benchmark flow:
  1. Load/build txtai index from product feed
  2. Load golden dialog scenarios (hard-20 subset)
  3. Run multi-turn conversation loop:
    - Customer emulation agent (follows golden-dialog intent/flow)
    - Assistant agent (PureLLMAssistantAgent with open-source retrieval)
  4. Capture generated conversations + tool traces
  5. Call Judgement v2 endpoint for 5-rubric scoring (with grounding)
  6. Produce final outputs: conversations JSON, tool traces JSONL,
     judge results JSON, and a summary table

Usage:
    python -m benchmark.run_benchmark \\
        --dialogs dvc-data/data/amazon_jeans_sample_20.json \\
        --model Qwen3-30B \\
        --limit 5

See docs/benchmark-run-guide.md for full documentation.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from llm537.agent_runtime import PureLLMAssistantAgent, ToolTraceLogger
from benchmark.aggregate import (
    aggregate_multirun,
    apply_top1_comparisons_to_dirs,
    run_total_score,
    scenario_ids_from_dialogs,
)
from benchmark.conversation import MAX_TURNS, SCENARIO_TIMEOUT, _tprint, run_benchmark
from benchmark.customer import CustomerEmulationAgent
from benchmark.judge import _judge_env
from benchmark.models import MODEL_REGISTRY, resolve_model
from benchmark.output import (
    ensure_run_artifact_scaffold,
    is_resumable_success,
    is_run_report_complete,
    load_run_report,
    merge_scenario_results,
    rejudge_nulls,
    write_model_outputs,
)
from llm537.catalog_schema import load_products
from llm537.config import AppConfig
from llm537.rag_refinement import RAGRefiner
from llm537.search_tool import CatalogSearchTool
from llm537.txtai_index import build_txtai_index, load_txtai_index

# ── Helpers ──────────────────────────────────────────────────────────────────


def load_dialogs(path: Path, limit: int | None = None) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        dialogs = json.load(f)
    if limit is not None:
        dialogs = dialogs[:limit]
    return dialogs


def ensure_index(config: AppConfig) -> None:
    """Build the txtai index if it doesn't already exist on disk."""
    if config.paths.index_path.exists() and config.paths.metadata_path.exists():
        print(f"  Index found at {config.paths.index_path}")
        return
    print("  Index not found — building from product feed ...")
    products = load_products(config.paths.feed_json_path)
    settings = build_txtai_index(products, config)
    print(f"  Index built: {settings['feed_size']} products indexed")


# ── CLI ──────────────────────────────────────────────────────────────────────


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="End-to-end benchmark runner for conversational commerce"
    )
    parser.add_argument(
        "--dialogs",
        type=str,
        default="dvc-data/data/amazon_jeans_sample_20.json",
        help="Golden dialogs JSON file (relative to project root)",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help=f"Single model key or raw model id. Registry keys: {list(MODEL_REGISTRY.keys())}",
    )
    parser.add_argument(
        "--models",
        type=str,
        default=None,
        help="Comma-separated model keys to run in parallel (e.g. 'gpt-oss-20B,Qwen3-30B,Kimi-K2.5')",
    )
    parser.add_argument(
        "--max-workers",
        type=int,
        default=None,
        help="Max parallel model runs (default: number of models)",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="dvc-data/artifacts",
        help="Base output directory (relative to project root)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Max number of dialog scenarios to process",
    )
    parser.add_argument(
        "--max-turns",
        type=int,
        default=MAX_TURNS,
        help=f"Max conversation turns per scenario (default: {MAX_TURNS})",
    )
    parser.add_argument(
        "--skip-judge",
        action="store_true",
        help="Skip Judgement v2 scoring (conversations only)",
    )
    parser.add_argument(
        "--judge-endpoint",
        type=str,
        default="",
        help="Judgement v2 API endpoint (default: from JUDGE_ENDPOINT env var)",
    )
    parser.add_argument(
        "--judge-llm",
        type=str,
        default="",
        help="LLM model for judge evaluation",
    )
    parser.add_argument(
        "--judge-reasoning-effort",
        type=str,
        default="",
        help="Reasoning effort for judge API (e.g. low, medium, high)",
    )
    parser.add_argument(
        "--build-index",
        action="store_true",
        help="Force rebuild of txtai index even if it exists",
    )
    parser.add_argument(
        "--mock",
        action="store_true",
        help="Force mock/heuristic RAG refinement (no LLM reranking)",
    )
    parser.add_argument(
        "--include-tool-messages",
        action="store_true",
        help="Include role=tool messages (tool calls + results) in conversation output",
    )
    parser.add_argument(
        "--response-format",
        type=str,
        choices=["list", "markdown"],
        default="list",
        help="RAG refinement response format: 'list' (structured JSON) or 'markdown' (Rezolve QP-style product cards)",
    )
    parser.add_argument(
        "--system-prompt-file",
        type=str,
        default=None,
        help="Path to a full assistant system prompt file (overrides Aion DVC prompts and the "
             "built-in PURE_LLM_SYSTEM_PROMPT). Relative paths resolve from the project root.",
    )
    parser.add_argument(
        "--env-file",
        type=str,
        default=".env",
        help="Path to dotenv file",
    )
    parser.add_argument(
        "--rejudge-nulls",
        action="store_true",
        help="Re-judge scenarios with null judgement in existing output files, then exit",
    )
    parser.add_argument(
        "--scenarios",
        type=str,
        default=None,
        help="Comma-separated scenario IDs to re-run (e.g. 'gisela_ribeiro_3,ivan_mlinar_5'). "
             "Only these scenarios are run and their results are merged into existing output files.",
    )
    parser.add_argument(
        "--runs",
        type=int,
        default=1,
        help="Number of runs per scenario (default: 1). When >1, runs each scenario N times "
             "and reports mean/std per rubric. Use for variance testing.",
    )
    parser.add_argument(
        "--only-run",
        type=int,
        default=None,
        help="In multi-run mode, execute ONLY the given 1-indexed run (e.g. --runs 5 --only-run 3 "
             "writes only run-3/). Use to parallelise the 5 runs across processes. Skips lock + "
             "variance-report aggregation; run scripts/rebuild_variance.py afterwards.",
    )
    return parser.parse_args()


def resolve_assistant_system_prompt(
    *,
    system_prompt_file: str | None,
    model_tag: str,
    project_root: Path,
) -> str:
    """Resolve the assistant system prompt for a model run.

    Precedence:
      1. ``--system-prompt-file`` (experiment / override)
      2. Aion-Custom-Prompts DVC files under ``dvc-data/aion_prompts/``
      3. Empty string → ``PureLLMAssistantAgent`` falls back to ``PURE_LLM_SYSTEM_PROMPT``
    """
    if system_prompt_file:
        path = Path(system_prompt_file)
        if not path.is_absolute():
            path = project_root / path
        if not path.is_file():
            raise FileNotFoundError(f"System prompt file not found: {path}")
        text = path.read_text(encoding="utf-8")
        if not text.strip():
            raise ValueError(f"System prompt file is empty: {path}")
        return text

    aion_prompts_dir = project_root / "dvc-data" / "aion_prompts"
    if model_tag == "Aion-Custom-Prompts" and aion_prompts_dir.exists():
        parts: list[str] = []
        for fname in ("system_prompt.txt", "tools_format.txt", "developer_prompt.txt"):
            fpath = aion_prompts_dir / fname
            if fpath.exists():
                parts.append(fpath.read_text(encoding="utf-8").strip())
        if parts:
            return "\n\n".join(parts)

    return ""


# ── Multi-run aggregation ────────────────────────────────────────────────────

def _aggregate_multirun(
    reports: list[dict[str, Any]],
    dialogs: list[dict[str, Any]],
) -> dict[str, Any]:
    """Thin shim — delegates to ``benchmark.aggregate.aggregate_multirun``.

    Kept so existing tests / callers that pass ``dialogs`` (rather than a
    pre-extracted scenario-id list) keep working unchanged. Cross-model paired
    bootstrap CIs (``variance-report.json::comparisons``) are appended later
    by ``apply_top1_comparisons_to_dirs`` once every model in the cohort has
    finished — see ``main()``.
    """
    return aggregate_multirun(reports, scenario_ids_from_dialogs(dialogs))


# ── Per-model runner ─────────────────────────────────────────────────────────


def _ensure_openai_v1_suffix(url: str) -> str:
    """Append ``/v1`` when an OpenAI-compatible base URL omits it."""
    if url.rstrip("/").endswith("/v1"):
        return url
    return f"{url.rstrip('/')}/v1"


def resolve_llm_endpoint(
    model_tag: str,
    model_id: str,
    *,
    default_base_url: str | None,
    default_api_key: str | None,
) -> tuple[str | None, str | None]:
    """Resolve (base_url, api_key) for ``model_id`` from provider-prefix env vars.

    Pure helper extracted from ``run_single_model`` so the routing table is
    unit-testable in isolation. Branches are mutually exclusive (``elif``); the
    ``rezolve:`` / ``rezolve-azure:`` branches require their own URL env vars
    and raise rather than silently inheriting ``default_base_url`` (which is the
    agent LLM endpoint — a wrong target for Rezolve hosts).
    """
    base_url = default_base_url
    api_key = default_api_key
    if model_tag in ("Aion", "Aion-Custom-Prompts"):
        base_url = os.getenv("AION_BASE_URL") or os.getenv("AION_ENDPOINT") or "https://llms.testflight-aion.xyz/v1"
        if base_url:
            base_url = _ensure_openai_v1_suffix(base_url)
        api_key = os.getenv("AION_API_KEY", api_key)
    elif model_id.startswith("nebius:"):
        base_url = os.getenv("NEBIUS_BASE_URL", "https://api.studio.nebius.ai/v1/")
        api_key = os.getenv("NEBIUS_API_KEY", api_key)
    elif model_id.startswith("deepinfra:"):
        base_url = os.getenv("DEEPINFRA_BASE_URL", "https://api.deepinfra.com/v1/openai")
        api_key = os.getenv("DEEPINFRA_API_KEY", api_key)
    elif model_id.startswith("dashscope:"):
        base_url = os.getenv("DASHSCOPE_BASE_URL", "https://dashscope-intl.aliyuncs.com/compatible-mode/v1")
        api_key = os.getenv("DASHSCOPE_API_KEY", api_key)
    elif model_id.startswith("siliconflow:"):
        base_url = os.getenv("SILICONFLOW_BASE_URL", "https://api.siliconflow.com/v1")
        api_key = os.getenv("SILICONFLOW_API_KEY", api_key)
    elif model_id.startswith("rezolve-azure:"):
        # Distinct from rezolve: so garden vs Azure ML cannot silently share
        # REZOLVE_MODEL_GARDEN_URL via an out-of-band env swap.
        bp_url = os.getenv("REZOLVE_AZURE_ML_URL")
        if not bp_url:
            raise RuntimeError(
                f"REZOLVE_AZURE_ML_URL must be set for rezolve-azure:* models "
                f"(model_id={model_id!r}); refusing to fall back to the garden "
                f"or agent base URL."
            )
        base_url = _ensure_openai_v1_suffix(bp_url)
        api_key = os.getenv("REZOLVE_AZURE_ML_API_KEY") or os.getenv("Primary_API_Key")
        if not api_key:
            raise RuntimeError(
                f"REZOLVE_AZURE_ML_API_KEY (or Primary_API_Key) must be set for "
                f"rezolve-azure:* models (model_id={model_id!r}); refusing to "
                f"fall back to the agent API key."
            )
    elif model_id.startswith("rezolve:"):
        bp_url = os.getenv("REZOLVE_MODEL_GARDEN_URL")
        if not bp_url:
            raise RuntimeError(
                f"REZOLVE_MODEL_GARDEN_URL must be set for rezolve:* models "
                f"(model_id={model_id!r}); refusing to fall back to the agent "
                f"base URL."
            )
        base_url = _ensure_openai_v1_suffix(bp_url)
        api_key = os.getenv("REZOLVE_MODEL_GARDEN_API_KEY", api_key)
    return base_url, api_key


# Only the V1 rezolve conversational deployments lack the tools API; the
# v2-preview tool-calls despite the "conversational" substring. Allowlist, not
# substring match.
_BP_CONVERSATIONAL_ONLY = {
    "rezolve-general-conversational-m-v1",
    "rezolve-general-conversational-l-v1",
}


def resolve_model_tuning(model_id: str, actual_model: str) -> tuple[int | None, bool]:
    """Return (max_tokens, native_tools). Shared by the runner and recovery
    scripts so per-model config can't drift between them."""
    max_tokens: int | None = None
    native_tools = True
    if model_id.startswith("rezolve:") and "kimi" in actual_model.lower():
        max_tokens = 16384
    if model_id.startswith("rezolve:") and actual_model.lower() in _BP_CONVERSATIONAL_ONLY:
        native_tools = False
        max_tokens = max_tokens or 1024
    return max_tokens, native_tools


def run_single_model(
    model_key: str,
    *,
    config: AppConfig,
    search_tool: CatalogSearchTool,
    dialogs: list[dict[str, Any]],
    args: argparse.Namespace,
    timestamp: str,
    dialog_hash: str = "",
) -> dict[str, Any]:
    """Run the full benchmark pipeline for a single model.

    Parallel cohort runs share one CatalogSearchTool; catalog search is
    serialized internally because txtai's SQLite index is not thread-safe.
    """
    model_tag, model_id = resolve_model(model_key)
    actual_model = model_id.split(":", 1)[-1] if ":" in model_id else model_id

    llm_base_url, llm_api_key = resolve_llm_endpoint(
        model_tag,
        model_id,
        default_base_url=config.llm.base_url,
        default_api_key=config.llm.api_key,
    )

    max_tokens, native_tools = resolve_model_tuning(model_id, actual_model)

    llm_config = replace(
        config.llm,
        model=actual_model,
        base_url=llm_base_url,
        api_key=llm_api_key,
        max_tokens=max_tokens,
        native_tools=native_tools,
    )

    output_dir = PROJECT_ROOT / args.output_dir / model_tag
    output_dir.mkdir(parents=True, exist_ok=True)

    only_run = getattr(args, "only_run", None)

    # Launch-lock: PID file so launch_detached.ps1 refuses concurrent launches of the same model.
    # Per-run lock in --only-run mode (5 parallel run-processes share the model dir).
    if only_run is not None:
        lock_path = output_dir / f".lock.run-{only_run}"
    else:
        lock_path = output_dir / ".lock"
    # Surface write errors (e.g. PermissionError) — a stale/locked PID file
    # is exactly the kind of state a human needs to notice.
    lock_path.write_text(str(os.getpid()), encoding="utf-8")

    # try/finally so the lock is removed even if RAGRefiner / agents / etc.
    # raise during setup — otherwise launch_detached.ps1 refuses the next launch.
    try:
        prefix = f"[{model_tag}]"
        _tprint(f"{prefix} Starting — model={actual_model}")

        mock_mode = args.mock or not bool(llm_config.api_key)
        refiner = RAGRefiner(llm_config=llm_config, mock_mode=mock_mode, response_format=args.response_format)

        # ── Resolve assistant system prompt (file > Aion DVC > default) ──────
        system_prompt_file = getattr(args, "system_prompt_file", None)
        custom_system_prompt = resolve_assistant_system_prompt(
            system_prompt_file=system_prompt_file,
            model_tag=model_tag,
            project_root=PROJECT_ROOT,
        )
        if system_prompt_file:
            _tprint(f"{prefix} Using system prompt from {system_prompt_file}")
        elif custom_system_prompt and model_tag == "Aion-Custom-Prompts":
            _tprint(f"{prefix} Using custom Aion prompts from dvc-data/aion_prompts/")

        # Truncate traces only for a full fresh run. Partial --scenarios /
        # resume passes append so prior scenarios' tool traces survive.
        trace_path = output_dir / "tool-traces.jsonl"
        root_report_for_traces = load_run_report(output_dir / "benchmark-report.json")
        has_resumable = bool(
            root_report_for_traces
            and any(
                is_resumable_success(r, skip_judge=args.skip_judge)
                for r in root_report_for_traces.get("results", [])
            )
        )
        if trace_path.exists() and not args.scenarios and not has_resumable:
            trace_path.write_text("")
        assistant = PureLLMAssistantAgent(
            llm_config=llm_config,
            search_tool=search_tool,
            refiner=refiner,
            trace_logger=ToolTraceLogger(path=trace_path),
            system_prompt=custom_system_prompt,
        )

        # Customer emulation always uses the *base* LLM config (AGENT_LLM_*)
        # so every model under test faces an identical simulated buyer.
        customer = CustomerEmulationAgent(
            llm_config_model=config.llm.model,
            llm_config_base_url=config.llm.base_url,
            llm_config_api_key=config.llm.api_key,
            temperature=0,
        )
        _tprint(f"{prefix} Refinement: {'mock/heuristic' if mock_mode else 'LLM'}")

        # ── Filter dialogs if --scenarios is specified ───────────────────────
        scenario_filter: set[str] | None = None
        if args.scenarios:
            scenario_filter = {s.strip() for s in args.scenarios.split(",") if s.strip()}
            dialogs = [d for d in dialogs if d.get("scenario_id") in scenario_filter]
            root_report = load_run_report(output_dir / "benchmark-report.json")
            if root_report:
                already_ok = {
                    r["scenario_id"]
                    for r in root_report.get("results", [])
                    if is_resumable_success(r, skip_judge=args.skip_judge)
                }
                if already_ok:
                    before = len(dialogs)
                    dialogs = [d for d in dialogs if d.get("scenario_id") not in already_ok]
                    skipped = before - len(dialogs)
                    if skipped:
                        _tprint(
                            f"{prefix} Resume: skipping {skipped} scenario(s) "
                            f"already successful in benchmark-report.json"
                        )
            _tprint(f"{prefix} Re-running {len(dialogs)} scenario(s): {sorted(scenario_filter)}")
        else:
            # Limit/full runs also resume from an on-disk checkpoint when present.
            root_report = load_run_report(output_dir / "benchmark-report.json")
            if root_report:
                already_ok = {
                    r["scenario_id"]
                    for r in root_report.get("results", [])
                    if is_resumable_success(r, skip_judge=args.skip_judge)
                }
                if already_ok:
                    before = len(dialogs)
                    dialogs = [d for d in dialogs if d.get("scenario_id") not in already_ok]
                    skipped = before - len(dialogs)
                    if skipped:
                        _tprint(
                            f"{prefix} Resume: skipping {skipped} scenario(s) "
                            f"already successful in benchmark-report.json"
                        )

        num_runs = getattr(args, "runs", 1) or 1
        # Set only in the multi-run branch; single-run path returns None so the
        # caller can distinguish "no aggregation happened" from "best run was 1".
        best_run_name: str | None = None

        # ── Multi-run mode: each run gets its own run-N/ subdirectory ────────
        # Layout (under output_dir = artifacts/<output-dir>/<model_tag>/):
        #   run-1/  run-2/  ...  run-N/   ← each contains benchmark-report.json,
        #                                    conversations.json, judge-results.json,
        #                                    tool-traces.jsonl, summary.txt
        #   variance-report.json          ← aggregate across runs (regeneratable)
        #   best-run.txt                  ← pointer e.g. "run-3"
        if num_runs > 1 and not scenario_filter:
            _tprint(f"{prefix} Multi-run mode: {num_runs} runs per scenario (per-run dirs enabled)")
            if only_run is not None:
                if not (1 <= only_run <= num_runs):
                    raise SystemExit(f"--only-run {only_run} out of range 1..{num_runs}")
                run_indices = [only_run - 1]
                _tprint(f"{prefix} --only-run {only_run}: executing run-{only_run} only (skipping aggregation)")
            else:
                run_indices = list(range(num_runs))
            # Tuples of (run_num, report) so per-run identity survives even when
            # one or more runs crash (and are therefore skipped from the list).
            all_run_reports: list[tuple[int, dict[str, Any]]] = []
            for run_idx in run_indices:
                run_num = run_idx + 1
                run_dir = output_dir / f"run-{run_num}"
                run_dir.mkdir(parents=True, exist_ok=True)

                # Resume support: skip only fully complete runs; partial checkpoints
                # continue with successful scenarios preserved.
                existing_report_path = run_dir / "benchmark-report.json"
                prior = load_run_report(existing_report_path)
                if prior and is_run_report_complete(prior, dialogs, skip_judge=args.skip_judge):
                    try:
                        all_run_reports.append((run_num, {
                            "total": prior.get("total_scenarios", 0),
                            "success": prior.get("successful", 0),
                            "failed": prior.get("failed", 0),
                            "results": prior.get("results", []),
                        }))
                        _tprint(
                            f"{prefix} === Run {run_num}/{num_runs} → {run_dir.name}/ "
                            f"(resume: skip, already complete) ==="
                        )
                        continue
                    except Exception as exc:  # noqa: BLE001
                        _tprint(f"{prefix} !! Could not load existing {existing_report_path}; re-running. ({exc})")
                        prior = None

                partial_resume = prior is not None
                run_trace_path = run_dir / "tool-traces.jsonl"
                if partial_resume:
                    n_done = sum(
                        1 for r in prior.get("results", [])
                        if is_resumable_success(r, skip_judge=args.skip_judge)
                    )
                    _tprint(
                        f"{prefix} === Run {run_num}/{num_runs} → {run_dir.name}/ "
                        f"(resume: partial, {n_done} success preserved) ==="
                    )
                else:
                    if run_trace_path.exists():
                        run_trace_path.write_text("")
                    _tprint(f"{prefix} === Run {run_num}/{num_runs} → {run_dir.name}/ ===")
                assistant.trace_logger = ToolTraceLogger(path=run_trace_path)

                checkpoint_meta = {
                    "timestamp": timestamp,
                    "model_tag": model_tag,
                    "model_id": model_id,
                    "agent_base_url": llm_base_url,
                    "dialog_file": (PROJECT_ROOT / args.dialogs).name,
                    "dialog_hash": dialog_hash,
                    "judge_llm": args.judge_llm,
                    "judge_reasoning_effort": args.judge_reasoning_effort or None,
                    "run_index": run_num,
                    "num_runs": num_runs,
                }
                try:
                    report = run_benchmark(
                        assistant=assistant,
                        customer=customer,
                        dialogs=dialogs,
                        max_turns=args.max_turns,
                        judge_endpoint=args.judge_endpoint,
                        judge_token=_judge_env("token"),
                        judge_llm=args.judge_llm,
                        judge_reasoning_effort=args.judge_reasoning_effort,
                        skip_judge=args.skip_judge,
                        include_tool_messages=args.include_tool_messages,
                        scenario_timeout=float(os.getenv("SCENARIO_TIMEOUT", SCENARIO_TIMEOUT)),
                        log_prefix=model_tag,
                        checkpoint_dir=run_dir,
                        checkpoint_meta=checkpoint_meta,
                        project_root=PROJECT_ROOT,
                    )
                except Exception as exc:  # noqa: BLE001
                    # A run-level crash (network outage, judge endpoint 500, OOM,
                    # unexpected exception inside the loop) must not kill the
                    # remaining runs for this model or other models in the cohort.
                    _tprint(f"{prefix} !! Run {run_num} crashed: {type(exc).__name__}: {exc}")
                    # Persist a marker so rebuild_variance.py can still succeed.
                    err_path = run_dir / "run-error.json"
                    err_payload = {
                        "timestamp": timestamp,
                        "model_tag": model_tag,
                        "run_index": run_num,
                        "error_type": type(exc).__name__,
                        "error_message": str(exc),
                    }
                    err_path.write_text(json.dumps(err_payload, indent=2), encoding="utf-8")
                    continue
                all_run_reports.append((run_num, report))

                # Persist this run's full outputs immediately so a crash mid-cohort
                # doesn't lose anything.
                run_full_output = {
                    "timestamp": timestamp,
                    "model_tag": model_tag,
                    "model_id": model_id,
                    "agent_base_url": llm_base_url,
                    "dialog_file": (PROJECT_ROOT / args.dialogs).name,
                    "dialog_hash": dialog_hash,
                    "judge_llm": args.judge_llm,
                    "judge_reasoning_effort": args.judge_reasoning_effort or None,
                    "run_index": run_num,
                    "num_runs": num_runs,
                    "total_scenarios": report["total"],
                    "successful": report["success"],
                    "failed": report["failed"],
                    "results": report["results"],
                }
                write_model_outputs(run_full_output, run_dir, project_root=PROJECT_ROOT)

                # Keep conversations.json on disk even when write_model_outputs is stubbed in tests.
                conversations = [
                    {
                        "index": r["index"],
                        "scenario_id": r["scenario_id"],
                        "result_dialog": r["result_dialog"],
                    }
                    for r in report["results"]
                    if r["status"] == "success"
                ]
                with (run_dir / "conversations.json").open("w", encoding="utf-8") as f:
                    json.dump(conversations, f, indent=2, ensure_ascii=False)

            # In --only-run mode this process owns exactly one run; aggregation
            # across runs is done out-of-band (scripts/rebuild_variance.py) once
            # all sibling processes have finished.
            if only_run is not None:
                single = all_run_reports[0][1] if all_run_reports else {
                    "results": [], "total": 0, "success": 0, "failed": len(dialogs),
                }
                _tprint(f"{prefix} --only-run {only_run} done. Run rebuild_variance.py to aggregate.")
                return {
                    "model_tag": model_tag,
                    "report": single,
                    "output_dir": output_dir,
                    "best_run": f"run-{only_run}",
                    "num_runs": 1,
                }

            # ── Select best run + write aggregate variance-report.json ───────
            if not all_run_reports:
                # Every run crashed — emit a marker and bail out cleanly.
                _tprint(f"{prefix} !! All {num_runs} runs failed; no variance report produced.")
                (output_dir / "ALL-RUNS-FAILED.txt").write_text(
                    f"All {num_runs} runs failed for {model_tag}. See run-N/run-error.json.\n",
                    encoding="utf-8",
                )
                return {
                    "model_tag": model_tag,
                    "report": {"results": [], "total": 0, "success": 0, "failed": len(dialogs)},
                    "output_dir": output_dir,
                    "best_run": None,
                    "num_runs": 0,
                }

            run_scores = [run_total_score(r) for _, r in all_run_reports]
            for (rn, _), score in zip(all_run_reports, run_scores):
                _tprint(f"{prefix} Run {rn}/{num_runs} total score: {score:.1f}")

            best_idx = run_scores.index(max(run_scores))
            best_run_num = all_run_reports[best_idx][0]
            best_run_name = f"run-{best_run_num}"
            _tprint(f"{prefix} Best run: {best_run_name} (score {run_scores[best_idx]:.1f})")
            (output_dir / "best-run.txt").write_text(best_run_name + "\n", encoding="utf-8")

            variance_output = _aggregate_multirun([r for _, r in all_run_reports], dialogs)
            import statistics as _stats
            run_avg_scores = [s / len(dialogs) for s in run_scores]
            variance_output["per_run"] = {
                "run_indices": [rn for rn, _ in all_run_reports],
                "run_total_scores": run_scores,
                "run_avg_scores": [round(s, 3) for s in run_avg_scores],
                "best_run_index": best_idx,
                "best_run_num": best_run_num,
                "best_run_avg": round(run_avg_scores[best_idx], 3),
                "mean": round(_stats.mean(run_avg_scores), 3),
                "std": round(_stats.stdev(run_avg_scores), 3) if len(run_avg_scores) > 1 else 0.0,
                # Invariant (shared with scripts/rebuild_variance.py): runs_failed = runs_attempted - runs_completed.
                "runs_attempted": num_runs,
                "runs_completed": len(all_run_reports),
                "runs_failed": num_runs - len(all_run_reports),
            }
            variance_output["metadata"] = {
                "timestamp": timestamp,
                "model_tag": model_tag,
                "model_id": model_id,
                "agent_base_url": llm_base_url,
                "judge_llm": args.judge_llm,
                "judge_reasoning_effort": args.judge_reasoning_effort or None,
                "dialog_file": (PROJECT_ROOT / args.dialogs).name,
                "dialog_hash": dialog_hash,
                "num_runs": num_runs,
                "num_scenarios": len(dialogs),
                "best_run": best_run_name,
            }

            variance_path = output_dir / "variance-report.json"
            with variance_path.open("w", encoding="utf-8") as f:
                json.dump(variance_output, f, indent=2, ensure_ascii=False)
            _tprint(f"{prefix} Variance report: {variance_path}")

            # Per-run dirs already contain everything; do NOT also write at root.
            # Skip the legacy root-level write_model_outputs path below.
            _tprint("")
            return {
                "model_tag": model_tag,
                "report": all_run_reports[best_idx][1],
                "output_dir": output_dir,
                "best_run": best_run_name,
                "num_runs": num_runs,
            }
        else:
            dialog_file = (PROJECT_ROOT / args.dialogs).name
            scenario_timeout = float(os.getenv("SCENARIO_TIMEOUT", SCENARIO_TIMEOUT))

            ensure_run_artifact_scaffold(
                output_dir,
                model_tag=model_tag,
                model_id=model_id,
                dialog_file=dialog_file,
                timestamp=timestamp,
                dialog_hash=dialog_hash,
                agent_base_url=llm_base_url,
                judge_llm=args.judge_llm,
                judge_reasoning_effort=args.judge_reasoning_effort,
            )

            def _merge_incremental(entry: dict[str, Any]) -> None:
                merge_scenario_results(
                    {"results": [entry]},
                    output_dir,
                    model_tag,
                    model_id,
                    dialog_file,
                    timestamp,
                    prefix,
                    project_root=PROJECT_ROOT,
                    print_summary=False,
                )

            if scenario_filter and not dialogs:
                _tprint(f"{prefix} All requested scenarios already successful — nothing to rerun")
                report = {
                    "total": 0,
                    "success": 0,
                    "failed": 0,
                    "results": [],
                }
            elif not scenario_filter and not dialogs:
                _tprint(f"{prefix} All scenarios already successful — nothing to rerun")
                report = {
                    "total": 0,
                    "success": 0,
                    "failed": 0,
                    "results": [],
                }
            else:
                report = run_benchmark(
                    assistant=assistant,
                    customer=customer,
                    dialogs=dialogs,
                    max_turns=args.max_turns,
                    judge_endpoint=args.judge_endpoint,
                    judge_token=_judge_env("token"),
                    judge_llm=args.judge_llm,
                    judge_reasoning_effort=args.judge_reasoning_effort,
                    skip_judge=args.skip_judge,
                    include_tool_messages=args.include_tool_messages,
                    scenario_timeout=scenario_timeout,
                    log_prefix=model_tag,
                    on_scenario_complete=_merge_incremental,
                )

        # ── Write outputs ────────────────────────────────────────────────────
        # Single-run path always checkpoints via merge (including limit/full runs)
        # so a kill mid-batch leaves a resumable report on disk.
        if report["results"]:
            merge_scenario_results(
                report,
                output_dir,
                model_tag,
                model_id,
                (PROJECT_ROOT / args.dialogs).name,
                timestamp,
                prefix,
                project_root=PROJECT_ROOT,
                print_summary=True,
            )
        _tprint("")

        return {
            "model_tag": model_tag,
            "report": report,
            "output_dir": output_dir,
            "best_run": best_run_name,
            "num_runs": num_runs,
        }
    finally:
        lock_path.unlink(missing_ok=True)


# ── Entrypoint ───────────────────────────────────────────────────────────────


def main() -> None:
    # Ensure UTF-8 output even when stdout is redirected on Windows (cp1252)
    if sys.stdout.encoding != "utf-8":
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[union-attr]
    if sys.stderr.encoding != "utf-8":
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[union-attr]

    args = parse_args()
    load_dotenv(args.env_file)

    # Normalize judge profile: CLI → env → gpt-5.2-low (v3 default).
    # Reports always self-document which judge produced the scores.
    from benchmark.judge import (
        resolve_judge_llm,
        resolve_judge_reasoning_effort,
    )

    args.judge_llm = resolve_judge_llm(args.judge_llm)
    args.judge_reasoning_effort = resolve_judge_reasoning_effort(
        args.judge_reasoning_effort,
        judge_llm=args.judge_llm,
    )

    # Resolve model list: --models takes precedence, fallback to --model
    if args.models:
        model_keys = [m.strip() for m in args.models.split(",") if m.strip()]
    elif args.model:
        model_keys = [args.model]
    else:
        model_keys = ["gpt-oss-20B"]

    # ── Re-judge nulls mode: no agent needed, just hit the judge API ─────
    # This path only reads existing benchmark outputs and re-calls the judge,
    # so it must not require the full AppConfig (catalog feed, embeddings,
    # agent LLM credentials) — those would force users to `dvc pull` and
    # configure agent/embedding env vars even for a pure rejudge run.
    if args.rejudge_nulls:
        output_base = PROJECT_ROOT / args.output_dir
        rejudge_nulls(
            model_keys,
            output_base=output_base,
            judge_endpoint=args.judge_endpoint or _judge_env("endpoint"),
            judge_token=_judge_env("token"),
            judge_llm=args.judge_llm or _judge_env("llm"),
            reasoning_effort=args.judge_reasoning_effort,
        )
        return

    config = AppConfig.from_env(project_root=PROJECT_ROOT)

    # Fail fast: validate required LLM config
    if not config.llm.api_key:
        print("ERROR: AGENT_LLM_API_KEY is not set. Set it in .env or environment.")
        sys.exit(1)
    if not config.llm.base_url:
        print("ERROR: AGENT_LLM_BASE_URL is not set. Set it in .env or environment.")
        sys.exit(1)

    # Warn early if judge config is missing and judging is expected
    if not args.skip_judge:
        if not _judge_env("endpoint") and not args.judge_endpoint:
            print("WARNING: JUDGE_ENDPOINT not set and --judge-endpoint not provided. "
                  "Judge scoring will fail. Use --skip-judge to skip.")
        if not _judge_env("token"):
            print("WARNING: JUDGE_TOKEN not set. Judge scoring will fail. "
                  "Use --skip-judge to skip.")

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")

    dialog_path = PROJECT_ROOT / args.dialogs
    if not dialog_path.exists():
        print(f"ERROR: Dialog file not found: {dialog_path}")
        sys.exit(1)

    model_display = ", ".join(model_keys)
    print(f"Models     : {model_display}")
    print(f"Dialogs    : {dialog_path.name}")
    print(f"Output dir : {args.output_dir}")
    print()

    # ── 1. Ensure index exists ───────────────────────────────────────────
    print("Step 1: Index")
    if args.build_index:
        print("  Force rebuilding index ...")
        products = load_products(config.paths.feed_json_path)
        build_txtai_index(products, config)
        print(f"  Index rebuilt: {len(products)} products")
    else:
        ensure_index(config)

    # ── 2. Shared components (loaded once, reused across models) ─────────
    print("Step 2: Loading shared pipeline components ...")
    embeddings = load_txtai_index(config)
    search_tool = CatalogSearchTool.from_files(
        embeddings=embeddings, metadata_path=config.paths.metadata_path,
    )

    # ── 3. Load golden dialogs ───────────────────────────────────────────
    print("Step 3: Loading golden dialogs ...")
    dialogs = load_dialogs(dialog_path, limit=args.limit)
    dialog_hash = hashlib.sha256(dialog_path.read_bytes()).hexdigest()[:12]
    print(f"  Loaded {len(dialogs)} scenarios (file hash: {dialog_hash})")
    if not dialogs:
        # Fail fast: every downstream aggregation (avg-score, variance, judge
        # totals) divides by len(dialogs); a zero-scenario benchmark is not a
        # meaningful run.
        print(
            f"ERROR: No scenarios loaded from {dialog_path.name} "
            f"(--limit={args.limit}). Provide a non-empty dialog file or relax --limit."
        )
        sys.exit(1)
    print()

    # ── 4. Run benchmark(s) ──────────────────────────────────────────────
    if len(model_keys) == 1:
        print("Step 4: Running benchmark ...")
        result = run_single_model(
            model_keys[0],
            config=config,
            search_tool=search_tool,
            dialogs=dialogs,
            args=args,
            timestamp=timestamp,
            dialog_hash=dialog_hash,
        )
        if result["report"]["failed"] > 0:
            sys.exit(1)
    else:
        max_workers = args.max_workers or len(model_keys)
        print(f"Step 4: Running {len(model_keys)} models in parallel "
              f"(max_workers={max_workers}) ...")
        print()

        any_failed = False
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = {
                executor.submit(
                    run_single_model,
                    model_key,
                    config=config,
                    search_tool=search_tool,
                    dialogs=dialogs,
                    args=args,
                    timestamp=timestamp,
                    dialog_hash=dialog_hash,
                ): model_key
                for model_key in model_keys
            }
            cohort_output_dirs: list[Path] = []
            for future in as_completed(futures):
                model_key = futures[future]
                try:
                    result = future.result()
                    if result["report"]["failed"] > 0:
                        any_failed = True
                    out_dir = result.get("output_dir")
                    if isinstance(out_dir, Path) and (out_dir / "variance-report.json").exists():
                        cohort_output_dirs.append(out_dir)
                except Exception as exc:
                    _tprint(f"[{model_key}] FAILED: {exc}")
                    any_failed = True

        # ── Cross-model paired-bootstrap CI vs cohort top-1 ──────────────
        # Patches each model's variance-report.json with a `comparisons` block
        # (BCa 95% CI on the delta-mean vs top-1, sign-flip permutation p-value).
        # Only runs when ≥2 cohort models produced variance reports — a single
        # model has no baseline to compare against.
        if len(cohort_output_dirs) >= 2:
            print()
            print(f"Step 5: Paired bootstrap CIs vs cohort top-1 "
                  f"({len(cohort_output_dirs)} models) ...")
            top1 = apply_top1_comparisons_to_dirs(cohort_output_dirs, verbose=True)
            if top1:
                print(f"  baseline (top-1): {top1}")

        if any_failed:
            sys.exit(1)


if __name__ == "__main__":
    main()

"""Re-run specific failed scenarios into a specific run-N subdirectory.

Use case: a few scenarios in a finished run failed (timeout, transient error)
and need to be re-run and merged into the existing run-N/* files so n=100 is
restored. The script runs the assistant + customer + judge pipeline for the
named scenarios and calls merge_scenario_results() against the run-N dir
directly (bypassing the runner's "output_dir = output_base/model_tag" path).

After running per (model, run, scenarios) tuple, run
``python scripts/finalize_batch.py`` to rebuild variance-report.json and re-audit.
Run with ``--help`` for CLI options.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from dotenv import load_dotenv

from llm537.agent_runtime import PureLLMAssistantAgent, ToolTraceLogger
from llm537.catalog_schema import load_products
from llm537.config import AppConfig
from llm537.rag_refinement import RAGRefiner
from llm537.search_tool import CatalogSearchTool
from llm537.txtai_index import build_txtai_index, load_txtai_index

from benchmark.conversation import run_benchmark
from benchmark.customer import CustomerEmulationAgent
from benchmark.judge import _judge_env
from benchmark.models import resolve_model
from benchmark.output import merge_scenario_results
from benchmark.run_benchmark import resolve_llm_endpoint, resolve_model_tuning


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--run", type=int, required=True)
    p.add_argument("--scenarios", default="", help="Comma-separated scenario_id list")
    p.add_argument("--scenarios-file", default="", help="Path to JSON file with list of scenario_ids (avoids shell encoding issues)")
    p.add_argument("--dialogs", default="dvc-data/data/amazon_jeans_sample_20.json")
    p.add_argument("--output-base", default="dvc-data/artifacts/fashion-5-runs")
    p.add_argument("--judge-llm", default=os.getenv("JUDGE_LLM", "openai:gpt-4.1"))
    p.add_argument(
        "--judge-endpoint",
        default=os.getenv("JUDGE_ENDPOINT", "https://<judge-api-endpoint>"),
        help="Judge API base URL (path /judgement/v2/... is appended internally)",
    )
    p.add_argument("--max-turns", type=int, default=40)
    p.add_argument("--env", default=".env")
    args = p.parse_args()

    load_dotenv(PROJECT_ROOT / args.env)

    model_tag, model_id = resolve_model(args.model)
    run_dir = PROJECT_ROOT / args.output_base / model_tag / f"run-{args.run}"
    if not run_dir.exists():
        print(f"ERROR: {run_dir} does not exist", file=sys.stderr)
        return 2

    requested_sids = [s.strip() for s in args.scenarios.split(",") if s.strip()]
    if args.scenarios_file:
        sf = Path(args.scenarios_file)
        if not sf.is_absolute():
            sf = PROJECT_ROOT / sf
        loaded = json.loads(sf.read_text(encoding="utf-8"))
        if not isinstance(loaded, list):
            print(f"ERROR: --scenarios-file {sf} must contain a JSON list", file=sys.stderr)
            return 2
        requested_sids = [str(s).strip() for s in loaded if str(s).strip()]
    if not requested_sids:
        print("ERROR: No scenarios provided (use --scenarios or --scenarios-file)", file=sys.stderr)
        return 2

    # Load dialogs and filter
    dialog_path = PROJECT_ROOT / args.dialogs
    dialogs_full = json.loads(dialog_path.read_text(encoding="utf-8"))
    dialog_hash = hashlib.sha256(dialog_path.read_bytes()).hexdigest()[:12]
    dialogs = [d for d in dialogs_full if d.get("scenario_id") in set(requested_sids)]
    if not dialogs:
        print(f"ERROR: No matching scenarios in {args.dialogs} for {requested_sids}", file=sys.stderr)
        return 2
    if len(dialogs) != len(requested_sids):
        found = {d.get("scenario_id") for d in dialogs}
        missing = set(requested_sids) - found
        print(f"WARNING: {len(missing)} scenario(s) not found in dialog file: {sorted(missing)}", file=sys.stderr)

    # Sanity: confirm the run-N subdir's existing report's dialog_hash matches.
    rep_path = run_dir / "benchmark-report.json"
    existing = json.loads(rep_path.read_text(encoding="utf-8-sig"))
    if existing.get("dialog_hash") != dialog_hash:
        print(
            f"ERROR: dialog_hash mismatch — existing report uses {existing.get('dialog_hash')!r} "
            f"but {dialog_path.name} hashes to {dialog_hash!r}. Refusing to merge.",
            file=sys.stderr,
        )
        return 2

    print(f"[{model_tag}/run-{args.run}] Re-running {len(dialogs)} scenario(s): {sorted(d['scenario_id'] for d in dialogs)}")

    # Build app context
    config = AppConfig.from_env(project_root=PROJECT_ROOT)
    if not config.paths.index_path.exists():
        print("Building txtai index...")
        products = load_products(config.paths.feed_json_path)
        build_txtai_index(products, config)
    embeddings = load_txtai_index(config)
    search_tool = CatalogSearchTool.from_files(
        embeddings=embeddings, metadata_path=config.paths.metadata_path,
    )

    # Configure LLM via the shared runner helpers so per-model config (provider
    # routing, native_tools, max_tokens) can't drift from run_single_model.
    actual_model = model_id.split(":", 1)[-1] if ":" in model_id else model_id
    llm_base_url, llm_api_key = resolve_llm_endpoint(
        model_tag, model_id,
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

    refiner = RAGRefiner(llm_config=llm_config, mock_mode=False, response_format="json_object")

    # Tool trace logger writes to a separate path so we don't pollute the
    # run-N original tool-traces.jsonl. (Optionally, we could append; for now
    # keep the original intact for provenance.)
    temp_traces = run_dir / f"tool-traces.rerun-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}.jsonl"
    trace_logger = ToolTraceLogger(path=temp_traces)

    # Load Aion custom system prompt if applicable
    custom_system_prompt = ""
    aion_prompts_dir = PROJECT_ROOT / "dvc-data" / "aion_prompts"
    if model_tag == "Aion-Custom-Prompts" and aion_prompts_dir.exists():
        parts: list[str] = []
        for fname in ("system_prompt.txt", "tools_format.txt", "developer_prompt.txt"):
            fpath = aion_prompts_dir / fname
            if fpath.exists():
                parts.append(fpath.read_text(encoding="utf-8").strip())
        if parts:
            custom_system_prompt = "\n\n".join(parts)

    assistant = PureLLMAssistantAgent(
        llm_config=llm_config,
        search_tool=search_tool,
        refiner=refiner,
        trace_logger=trace_logger,
        system_prompt=custom_system_prompt,
    )
    customer = CustomerEmulationAgent(
        llm_config_model=config.llm.model,
        llm_config_base_url=config.llm.base_url,
        llm_config_api_key=config.llm.api_key,
        temperature=0,
    )

    # Run benchmark on filtered scenarios
    report = run_benchmark(
        assistant=assistant,
        customer=customer,
        dialogs=dialogs,
        max_turns=args.max_turns,
        judge_endpoint=args.judge_endpoint,
        judge_token=_judge_env("token"),
        judge_llm=args.judge_llm,
        skip_judge=False,
        include_tool_messages=True,
    )

    # Print quick result summary
    for r in report["results"]:
        st = r.get("status")
        if st == "success":
            j = r.get("judgement") or {}
            ts = j.get("Total Score", {}).get("score") if isinstance(j, dict) else None
            print(f"  [{r['scenario_id']}] OK  score={ts}")
        else:
            print(f"  [{r['scenario_id']}] FAILED  status={st}  err={str(r.get('error',''))[:120]}")

    # Merge into run-N subdir directly
    timestamp = datetime.now(timezone.utc).isoformat()
    merge_scenario_results(
        report=report,
        output_dir=run_dir,
        model_tag=model_tag,
        model_id=model_id,
        dialog_file=dialog_path.name,
        timestamp=timestamp,
        prefix=f"[{model_tag}/run-{args.run}]",
        project_root=PROJECT_ROOT,
    )

    print(f"\n[{model_tag}/run-{args.run}] Merge complete. Tool traces for this rerun: {temp_traces.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

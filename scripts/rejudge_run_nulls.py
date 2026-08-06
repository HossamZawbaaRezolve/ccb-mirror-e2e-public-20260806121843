"""Re-judge null judgements in per-run (or per-model) directories.

Usage:
    # Default: re-judge nulls in benchmark-report.json under the run-N dir(s)
    python scripts/rejudge_run_nulls.py artifacts/fashion-5-runs/<model>/run-1
    python scripts/rejudge_run_nulls.py artifacts/fashion-5-runs

    # Override the judge llm and (for reasoning judges) the reasoning effort
    python scripts/rejudge_run_nulls.py artifacts/fashion/Kimi-K2 \\
        --judge-llm openai:gpt-5.2 --reasoning-effort high

    # Target a suffixed report produced by scripts/rejudge_all_scenarios.py
    python scripts/rejudge_run_nulls.py dvc-data/artifacts/fashion \\
        --report-name benchmark-report.openai-gpt-5.2-high.json \\
        --judge-llm openai:gpt-5.2 --reasoning-effort high
"""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

# Ensure stdout/stderr can print non-ASCII scenario_ids (e.g. Polish "ć") when
# redirected to a file on Windows (default cp1252 cannot encode them).
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        try:
            _stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

from dotenv import load_dotenv

load_dotenv(PROJECT_ROOT / ".env")

from benchmark.judge import (
    _judge_env,
    judge_conversation,
    resolve_judge_llm,
    resolve_judge_reasoning_effort,
)
from benchmark.output import build_summary, row_needs_judge_recovery


def rejudge_dir(
    run_dir: Path,
    *,
    judge_endpoint: str,
    judge_token: str,
    judge_llm: str,
    reasoning_effort: str = "",
    report_name: str = "benchmark-report.json",
    workers: int = 1,
    retry_fallback: bool = False,
    allow_reasoning_fallback: bool | None = None,
) -> tuple[int, int]:
    """Re-judge null judgements in one directory. Returns (fixed, attempted).

    Operates on ``run_dir / report_name`` and writes its sibling
    ``judge-results[.<suffix>].json`` plus ``summary.txt`` (only when refreshing
    the canonical ``benchmark-report.json``; suffixed variants refresh the
    matching ``judge-results-<suffix>.json`` sidecar).
    """
    rep_path = run_dir / report_name
    if not rep_path.exists():
        return (0, 0)

    suffix = report_name[len("benchmark-report"):-len(".json")] if report_name.startswith("benchmark-report") else ""
    judge_results_name = f"judge-results{suffix}.json"

    full_output = json.loads(rep_path.read_text(encoding="utf-8-sig"))
    results = full_output["results"]
    if retry_fallback:
        nulls = [
            r for r in results
            if r.get("status") == "success"
            and r.get("judgement_reasoning_effort_fallback")
            and r.get("result_dialog")
        ]
        if not nulls:
            print(
                f"  [{run_dir.parent.name}/{run_dir.name}] {report_name}: "
                "no reasoning-effort fallbacks — skipping"
            )
            return (0, 0)
    else:
        nulls = [
            r for r in results
            if row_needs_judge_recovery(r)
        ]
        if not nulls:
            print(f"  [{run_dir.parent.name}/{run_dir.name}] {report_name}: no nulls — skipping")
            return (0, 0)

    print(
        f"  [{run_dir.parent.name}/{run_dir.name}] {report_name}: "
        f"re-judging {len(nulls)} "
        + ("fallback(s)" if retry_fallback else "null(s)")
        + f" with {judge_llm}"
        + (f" (reasoning_effort={reasoning_effort})" if reasoning_effort else "")
        + f" using {workers} worker(s) ..."
    )

    def _do(row: dict) -> tuple[dict, dict]:
        judge_kw: dict = dict(
            endpoint=judge_endpoint,
            token=judge_token,
            llm=judge_llm,
            reasoning_effort=reasoning_effort,
        )
        if allow_reasoning_fallback is not None:
            judge_kw["allow_reasoning_fallback"] = allow_reasoning_fallback
        jdata = judge_conversation(row["result_dialog"], **judge_kw)
        return row, jdata

    fixed = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(_do, r): r for r in nulls}
        for fut in as_completed(futures):
            r, jdata = fut.result()
            sid = r["scenario_id"]
            if jdata.get("error"):
                print(f"    [{sid}] judge error: {jdata['error']}")
                r["judgement_error"] = str(jdata["error"])
            else:
                r["judgement"] = jdata["judgement"]
                r["judgement_error"] = None
                if r.get("status") == "error_judge":
                    r["status"] = "success"
                    r.pop("error", None)
                fb = jdata.get("reasoning_effort_fallback")
                if fb:
                    r["judgement_reasoning_effort_fallback"] = fb
                else:
                    r.pop("judgement_reasoning_effort_fallback", None)
                fixed += 1
                note = f" (fallback={fb})" if fb else ""
                print(f"    [{sid}] judged OK{note}")

    full_output["judge_llm"] = judge_llm
    if reasoning_effort:
        full_output["judge_reasoning_effort"] = reasoning_effort
    full_output["successful"] = sum(1 for r in results if r.get("status") == "success")
    full_output["failed"] = sum(1 for r in results if r.get("status") != "success")

    rep_path.write_text(json.dumps(full_output, indent=2, ensure_ascii=False), encoding="utf-8")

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
    (run_dir / judge_results_name).write_text(
        json.dumps(judge_results, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    if report_name == "benchmark-report.json":
        rep_for_summary = {
            "total": full_output["total_scenarios"],
            "success": full_output["successful"],
            "failed": full_output["failed"],
            "results": results,
        }
        summary = build_summary(
            rep_for_summary,
            full_output["model_tag"],
            full_output.get("dialog_file", "unknown"),
            run_dir,
            project_root=PROJECT_ROOT,
        )
        (run_dir / "summary.txt").write_text(summary + "\n", encoding="utf-8")

    print(f"  [{run_dir.parent.name}/{run_dir.name}] {report_name}: fixed {fixed}/{len(nulls)}")
    return (fixed, len(nulls))


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument(
        "target", type=Path,
        help="run-N dir, single model dir, or output base (containing model dirs).",
    )
    ap.add_argument(
        "--judge-llm", default="",
        help="Override judge LLM (defaults to JUDGE_LLM env then openai:gpt-5.2).",
    )
    ap.add_argument(
        "--reasoning-effort", default="",
        help="Forwarded to reasoning judges only (default: low for gpt-5.2 / gpt-5.2-low).",
    )
    ap.add_argument(
        "--report-name", default="benchmark-report.json",
        help=(
            "Report filename inside each dir (default: benchmark-report.json). "
            "Use the suffixed form to rejudge nulls in a sibling report produced "
            "by scripts/rejudge_all_scenarios.py."
        ),
    )
    ap.add_argument(
        "--workers", type=int, default=4,
        help="parallel judge calls per run directory (default: 4)",
    )
    ap.add_argument(
        "--retry-fallback", action="store_true",
        help="re-judge rows stamped with judgement_reasoning_effort_fallback instead of nulls",
    )
    ap.add_argument(
        "--allow-reasoning-fallback", action="store_true",
        help=(
            "opt in to gpt-oss high→medium downgrade on API 500 "
            "(default: no fallback for gpt-oss at reasoning_effort=high)"
        ),
    )
    ap.add_argument(
        "--no-reasoning-fallback", action="store_true",
        help=argparse.SUPPRESS,
    )
    args = ap.parse_args()

    target = args.target
    if not target.exists():
        print(f"ERROR: {target} does not exist")
        return 1

    judge_endpoint = (
        _judge_env("endpoint")
        or "https://<judge-api-endpoint>"
    )
    judge_token = _judge_env("token")
    if not judge_token:
        print("ERROR: JUDGE_TOKEN is not set in the environment", file=sys.stderr)
        return 2
    judge_llm = resolve_judge_llm(args.judge_llm)
    reasoning_effort = resolve_judge_reasoning_effort(
        args.reasoning_effort, judge_llm=judge_llm,
    )
    print(f"Judge endpoint: {judge_endpoint}")
    print(f"Judge LLM:      {judge_llm}"
          + (f" (reasoning_effort={reasoning_effort})" if reasoning_effort else ""))
    print(f"Report name:    {args.report_name}\n")

    # Build the list of directories to process. Supports:
    #   - a run-N dir (legacy 5-runs layout)
    #   - a single dir that directly contains the report
    #   - a model dir that contains run-N children
    #   - an output base whose children are model dirs (with or without run-N)
    dirs: list[Path] = []
    if (target / args.report_name).exists():
        dirs.append(target)
    elif target.name.startswith("run-"):
        dirs.append(target)
    elif any(p.is_dir() and p.name.startswith("run-") for p in target.iterdir()):
        dirs.extend(sorted(p for p in target.iterdir() if p.is_dir() and p.name.startswith("run-")))
    else:
        for model_dir in sorted(p for p in target.iterdir() if p.is_dir() and not p.name.startswith("_")):
            if (model_dir / args.report_name).exists():
                dirs.append(model_dir)
            else:
                dirs.extend(sorted(p for p in model_dir.iterdir() if p.is_dir() and p.name.startswith("run-")))

    fb: bool | None = None
    if args.allow_reasoning_fallback:
        fb = True
    elif args.no_reasoning_fallback:
        fb = False

    total_fixed = 0
    total_attempted = 0
    for rd in dirs:
        fx, at = rejudge_dir(
            rd,
            judge_endpoint=judge_endpoint,
            judge_token=judge_token,
            judge_llm=judge_llm,
            reasoning_effort=reasoning_effort,
            report_name=args.report_name,
            workers=max(1, args.workers),
            retry_fallback=args.retry_fallback,
            allow_reasoning_fallback=fb,
        )
        total_fixed += fx
        total_attempted += at

    print(f"\n=== Done. Fixed {total_fixed}/{total_attempted} null judgement(s) across "
          f"{len(dirs)} dir(s). ===")
    return 0


if __name__ == "__main__":
    sys.exit(main())

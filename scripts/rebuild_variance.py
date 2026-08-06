"""Rebuild variance-report.json for a model from its per-run subdirectories.

Usage:
    python scripts/rebuild_variance.py dvc-data/artifacts/fashion-5-runs/<model>
    python scripts/rebuild_variance.py dvc-data/artifacts/fashion-5-runs       # all models
"""

from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

# Single source of truth for the variance schema — shared with
# src/benchmark/run_benchmark.py so the two paths can't drift.
from benchmark.aggregate import (
    aggregate_multirun,
    apply_top1_comparisons_to_dirs,
    run_total_score,
)
from benchmark.output import row_needs_judge_recovery


def _load_run(run_dir: Path) -> dict[str, Any] | None:
    rpt = run_dir / "benchmark-report.json"
    if not rpt.exists():
        return None
    return json.loads(rpt.read_text(encoding="utf-8-sig"))


def rebuild_one(model_dir: Path) -> bool:
    run_dirs = sorted(d for d in model_dir.iterdir() if d.is_dir() and d.name.startswith("run-"))
    if not run_dirs:
        print(f"  SKIP {model_dir.name}: no run-N/ subdirs")
        return False

    # Rejudge silent judge-null scenarios before aggregating (else they embed as unscored).
    null_count = 0
    for rd in run_dirs:
        rep = _load_run(rd)
        if rep is None:
            continue
        for res in rep.get("results", []):
            if row_needs_judge_recovery(res):
                null_count += 1
    if null_count > 0:
        print(f"  INFO {model_dir.name}: detected {null_count} null judgement(s); running rejudge sweep first ...")
        try:
            from subprocess import call
            rc = call([sys.executable, str(Path(__file__).parent / "rejudge_run_nulls.py"), str(model_dir)])
            if rc != 0:
                print(f"  WARN {model_dir.name}: rejudge returned {rc}; continuing with whatever was recovered")
        except Exception as exc:  # noqa: BLE001
            print(f"  WARN {model_dir.name}: rejudge sweep failed ({exc}); continuing")

    # (run_num, report) tuples: preserves run identity across skipped runs (bug fix).
    reports: list[tuple[int, dict]] = []
    for rd in run_dirs:
        rep = _load_run(rd)
        if rep is None:
            print(f"  SKIP {model_dir.name}/{rd.name}: missing benchmark-report.json")
            continue
        try:
            run_num = int(rd.name.split("-", 1)[1])
        except (ValueError, IndexError):
            print(f"  SKIP {model_dir.name}/{rd.name}: cannot parse run number")
            continue
        reports.append((run_num, rep))
    if not reports:
        return False

    # Canonical scenario list: prefer dialog file from first report's metadata;
    # fall back to union of scenario_ids across reports.
    project_root = Path(__file__).resolve().parents[1]
    canonical_ids: list[str] = []
    dialog_file = reports[0][1].get("dialog_file")
    if dialog_file:
        candidates = [project_root / "data" / dialog_file, project_root / dialog_file]
        for cand in candidates:
            if cand.exists():
                try:
                    dialogs_data = json.loads(cand.read_text(encoding="utf-8-sig"))
                    canonical_ids = [d.get("scenario_id", f"unknown_{i}")
                                     for i, d in enumerate(dialogs_data)]
                    break
                except Exception:  # noqa: BLE001
                    pass
    if not canonical_ids:
        seen: dict[str, None] = {}
        for _, r in reports:
            for res in r.get("results", []):
                sid = res.get("scenario_id")
                if sid and sid not in seen:
                    seen[sid] = None
        canonical_ids = list(seen.keys())

    variance = aggregate_multirun([r for _, r in reports], canonical_ids)
    first = reports[0][1]
    num_scenarios = len(canonical_ids) or first.get("total_scenarios", len(first.get("results", [])))
    run_scores = [run_total_score(r) for _, r in reports]
    run_avg_scores = [s / num_scenarios for s in run_scores] if num_scenarios else [0.0] * len(reports)
    best_idx = run_scores.index(max(run_scores)) if run_scores else 0
    best_run_num = reports[best_idx][0] if reports else 1

    variance["per_run"] = {
        "run_indices": [rn for rn, _ in reports],
        "run_total_scores": run_scores,
        "run_avg_scores": [round(s, 3) for s in run_avg_scores],
        # Invariant (shared with run_benchmark.py): runs_failed = runs_attempted - runs_completed.
        "runs_attempted": len(run_dirs),
        "runs_completed": len(reports),
        "runs_failed": len(run_dirs) - len(reports),
        "best_run_index": best_idx,
        "best_run_num": best_run_num,
        "best_run_avg": round(run_avg_scores[best_idx], 3) if run_avg_scores else 0.0,
        "mean": round(statistics.mean(run_avg_scores), 3) if run_avg_scores else 0.0,
        "std": round(statistics.stdev(run_avg_scores), 3) if len(run_avg_scores) > 1 else 0.0,
    }
    # Propagate endpoint stamp when present so rebuild cannot drop agent_base_url.
    agent_base_url = None
    for _, rep in reports:
        url = rep.get("agent_base_url")
        if isinstance(url, str) and url.strip():
            agent_base_url = url.strip()
            break

    variance["metadata"] = {
        "rebuilt_from_disk": True,
        "model_tag": first.get("model_tag"),
        "model_id": first.get("model_id"),
        "judge_llm": first.get("judge_llm"),
        "dialog_file": first.get("dialog_file"),
        "dialog_hash": first.get("dialog_hash"),
        "num_runs": len(reports),
        "num_scenarios": num_scenarios,
        "best_run": f"run-{best_run_num}",
    }
    if agent_base_url:
        variance["metadata"]["agent_base_url"] = agent_base_url

    out = model_dir / "variance-report.json"
    out.write_text(json.dumps(variance, indent=2, ensure_ascii=False), encoding="utf-8")
    (model_dir / "best-run.txt").write_text(f"run-{best_run_num}\n", encoding="utf-8")
    print(f"  OK {model_dir.name}: {len(reports)} runs, best=run-{best_run_num} "
          f"(score {run_scores[best_idx]:.1f}), mean={variance['per_run']['mean']:.2f} "
          f"(±{variance['per_run']['std']:.3f})")
    return True


def main() -> int:
    if len(sys.argv) != 2:
        print(__doc__)
        return 1
    target = Path(sys.argv[1])
    if not target.exists():
        print(f"ERROR: {target} does not exist")
        return 1

    # If target itself contains run-* dirs, treat as single model; else iterate children.
    if any(p.is_dir() and p.name.startswith("run-") for p in target.iterdir()):
        rebuild_one(target)
        # Single-model invocation: no cohort to compare against, so skip the
        # cross-model paired-bootstrap pass. Re-run on the parent dir to get
        # a `comparisons` block populated.
    else:
        rebuilt: list[Path] = []
        for child in sorted(target.iterdir()):
            if child.is_dir() and rebuild_one(child):
                rebuilt.append(child)
        if rebuilt:
            # Cross-model paired BCa CI + sign-flip p-value vs cohort top-1.
            # Patches each child's variance-report.json with a `comparisons` block.
            print("\nComputing paired bootstrap CIs vs cohort top-1 ...")
            top1 = apply_top1_comparisons_to_dirs(rebuilt, verbose=True)
            if top1:
                print(f"  baseline (top-1): {top1}")
            else:
                print("  WARN: no model usable as baseline; skipped CI pass")
    return 0


if __name__ == "__main__":
    sys.exit(main())

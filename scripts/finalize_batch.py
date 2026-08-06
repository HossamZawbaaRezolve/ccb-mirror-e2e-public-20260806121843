"""Finalize a fashion-5-runs cohort (idempotent).

Steps:
  1. Re-judge silent judge-null scenarios across every run-N/ subdir.
  2. Rebuild variance-report.json for every model from on-disk reports.
  3. Print a final audit summary.
  4. Audit `docs/benchmark-models-comparison-v2.md` against on-disk data.

Usage: ``python scripts/finalize_batch.py [<output_base>]`` (default: artifacts/fashion-5-runs).
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import _repo_paths

PROJECT_ROOT = _repo_paths.PROJECT_ROOT


def _run(cmd: list[str]) -> int:
    print(f"\n>>> {' '.join(cmd)}\n", flush=True)
    return subprocess.call(cmd, cwd=PROJECT_ROOT, env=_repo_paths.subprocess_env())


def main() -> int:
    base = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("dvc-data/artifacts/fashion-5-runs")
    if not (PROJECT_ROOT / base).exists():
        print(f"ERROR: {base} does not exist", file=sys.stderr)
        return 2

    py = sys.executable

    # 1. Sweep judge nulls everywhere.
    rc = _run([py, "scripts/rejudge_run_nulls.py", str(base)])
    if rc != 0:
        print(f"WARN: rejudge sweep returned {rc}", file=sys.stderr)

    # 2. Rebuild variance for every model dir that has run-*/.
    model_dirs = sorted(
        d for d in (PROJECT_ROOT / base).iterdir()
        if d.is_dir() and not d.name.startswith("_")
        and any(c.is_dir() and c.name.startswith("run-") for c in d.iterdir())
    )
    print(f"\nRebuilding variance for {len(model_dirs)} model dir(s)...")
    for md in model_dirs:
        rc = _run([py, "scripts/rebuild_variance.py", str(md.relative_to(PROJECT_ROOT))])
        if rc != 0:
            print(f"WARN: rebuild_variance failed for {md.name} (rc={rc})", file=sys.stderr)

    # 3. Final audit across all runs.
    _run([py, "scripts/audit_runs.py", "1", "2", "3", "4", "5"])

    # 4. Audit the benchmark report doc against on-disk data.
    doc_rc = _run([py, "scripts/audit_benchmark_models.py", "--artifacts-root", str(base)])
    if doc_rc != 0:
        print(
            "\nWARN: docs/benchmark-models-comparison-v2.md has drift from on-disk data.\n"
            "      See `python scripts/audit_benchmark_models.py` output above for the exact mismatches.",
            file=sys.stderr,
        )

    print("\n=== finalize_batch.py done ===")
    return doc_rc


if __name__ == "__main__":
    raise SystemExit(main())

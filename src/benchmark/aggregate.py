"""Shared multi-run aggregation for variance reports.

Used by both ``benchmark.run_benchmark`` (in-process, after a multi-run cohort
finishes) and ``scripts/rebuild_variance.py`` (from disk, when reconstructing
``variance-report.json`` from per-run subdirectories). Keeping the schema in
one place prevents the two paths from drifting.

The cross-model paired-bootstrap helpers (``compute_top1_comparisons`` /
``apply_top1_comparisons_to_dirs``) plug the vendored
``benchmark.bootstrap_compare`` library into the same pipeline so each
``variance-report.json`` carries a 95% CI + sign-flip p-value against the
cohort's current top-1 model.
"""
from __future__ import annotations

import json
import statistics
from pathlib import Path
from typing import Any

from .bootstrap_compare import (
    BOOTSTRAP_ITERATIONS,
    BOOTSTRAP_SEED,
    CONFIDENCE_LEVEL,
    PERMUTATION_ITERATIONS,
    Statistic,
    bca_paired_bootstrap_delta,
    sign_flip_permutation,
)


def scenario_ids_from_dialogs(dialogs: list[dict[str, Any]]) -> list[str]:
    """Extract the canonical scenario-id list from a dialogs JSON file.

    Missing ``scenario_id`` falls back to ``unknown_<index>`` so a malformed
    dialog doesn't silently shrink the aggregate ``n``.
    """
    return [
        d.get("scenario_id", f"unknown_{d.get('index', i)}")
        for i, d in enumerate(dialogs)
    ]


def aggregate_multirun(
    reports: list[dict[str, Any]],
    scenario_ids: list[str],
) -> dict[str, Any]:
    """Aggregate scores from multiple runs into mean/std/min/max per scenario
    and pooled overall.

    ``scenario_ids`` is the canonical, ordered list (from the dialog file).
    Scenarios with no scored runs land in ``per_scenario`` as
    ``{"scenario_id": sid, "runs_scored": 0}`` and contribute nothing to the
    pooled overall.
    """
    num_runs = len(reports)
    per_scenario: dict[str, list[dict[str, float]]] = {sid: [] for sid in scenario_ids}

    for report in reports:
        for result in report.get("results", []):
            sid = result.get("scenario_id", "")
            judgement = result.get("judgement")
            if sid in per_scenario and judgement:
                scores = {
                    rname: rdata["score"]
                    for rname, rdata in judgement.items()
                    if isinstance(rdata, dict) and "score" in rdata
                }
                if scores:
                    per_scenario[sid].append(scores)

    scenario_stats: list[dict[str, Any]] = []
    all_rubric_scores: dict[str, list[float]] = {}
    for sid in scenario_ids:
        runs = per_scenario[sid]
        if not runs:
            scenario_stats.append({"scenario_id": sid, "runs_scored": 0})
            continue
        rubric_stats: dict[str, dict[str, float]] = {}
        for rubric in runs[0].keys():
            values = [r[rubric] for r in runs if rubric in r]
            if values:
                mean = statistics.mean(values)
                stdev = statistics.stdev(values) if len(values) > 1 else 0.0
                rubric_stats[rubric] = {
                    "mean": round(mean, 3),
                    "std": round(stdev, 3),
                    "min": min(values),
                    "max": max(values),
                }
                all_rubric_scores.setdefault(rubric, []).extend(values)
        scenario_stats.append({
            "scenario_id": sid,
            "runs_scored": len(runs),
            "rubrics": rubric_stats,
        })

    overall: dict[str, dict[str, float]] = {}
    for rubric, values in all_rubric_scores.items():
        mean = statistics.mean(values)
        stdev = statistics.stdev(values) if len(values) > 1 else 0.0
        overall[rubric] = {
            "mean": round(mean, 3),
            "std": round(stdev, 3),
            "min": min(values),
            "max": max(values),
            "n": len(values),
        }

    return {
        "num_runs": num_runs,
        "overall": overall,
        "per_scenario": scenario_stats,
    }


def run_total_score(report: dict[str, Any]) -> float:
    """Sum the ``Total Score`` rubric across all scenarios in ``report``.

    Used to pick the best run in a multi-run cohort. Tolerates either the
    structured ``{"score": N}`` form or a bare numeric.
    """
    total = 0.0
    for res in report.get("results", []):
        j = res.get("judgement") or {}
        ts = j.get("Total Score", {})
        if isinstance(ts, dict):
            total += ts.get("score", 0.0)
        elif isinstance(ts, (int, float)):
            total += ts
    return total


# ── Cross-model paired bootstrap (variance-report.json::comparisons) ────────

# Schema version stamped into ``comparisons.schema_version`` so downstream
# consumers can detect (and refuse to mis-read) older variance reports.
COMPARISONS_SCHEMA_VERSION = 1


def collect_total_scores_by_pair(
    reports: list[tuple[int, dict[str, Any]]],
) -> dict[str, float]:
    """Flatten per-run reports into ``{"<scenario_id>#run<N>": total_score}``.

    Each (scenario, run) pair is the unit for paired bootstrap pairing, so the
    intersection of two models' keys is exactly the set of comparable samples
    (controls both scenario difficulty AND run-level stochasticity).
    """
    out: dict[str, float] = {}
    for run_num, report in reports:
        for res in report.get("results", []):
            sid = res.get("scenario_id")
            j = res.get("judgement") or {}
            ts = j.get("Total Score")
            if isinstance(ts, dict):
                v = ts.get("score")
            elif isinstance(ts, (int, float)):
                v = ts
            else:
                v = None
            if sid and isinstance(v, (int, float)):
                out[f"{sid}#run{run_num}"] = float(v)
    return out


def _load_pair_totals_from_disk(model_dir: Path) -> dict[str, float]:
    """Same shape as ``collect_total_scores_by_pair`` but read from disk."""
    reports: list[tuple[int, dict[str, Any]]] = []
    for rd in sorted(model_dir.glob("run-*")):
        if not rd.is_dir():
            continue
        rpt = rd / "benchmark-report.json"
        if not rpt.exists():
            continue
        try:
            run_num = int(rd.name.split("-", 1)[1])
        except (ValueError, IndexError):
            continue
        try:
            reports.append((run_num, json.loads(rpt.read_text(encoding="utf-8-sig"))))
        except Exception:  # noqa: BLE001
            continue
    return collect_total_scores_by_pair(reports)


def _degenerate_self_comparison(top1_name: str) -> dict[str, Any]:
    """Comparison entry for the baseline itself (delta = 0, CI = [0, 0])."""
    return {
        "baseline": top1_name,
        "is_baseline": True,
        "delta": 0.0,
        "ci_lower": 0.0,
        "ci_upper": 0.0,
        "p_value": 1.0,
        "n_pairs": 0,
        "n_resamples": BOOTSTRAP_ITERATIONS,
        "n_permutations": PERMUTATION_ITERATIONS,
        "confidence_level": CONFIDENCE_LEVEL,
        "rng_seed": BOOTSTRAP_SEED,
        "statistic": Statistic.MEAN.value,
        "overlaps_baseline": True,
    }


def compute_top1_comparisons(
    per_model_pair_totals: dict[str, dict[str, float]],
) -> tuple[str | None, dict[str, dict[str, Any]]]:
    """Compute paired BCa CI + sign-flip p-value for every model vs top-1.

    ``per_model_pair_totals`` maps each model tag to its
    ``{"<scenario>#run<N>": total_score}`` dict (produced by
    ``collect_total_scores_by_pair`` or ``_load_pair_totals_from_disk``).

    Top-1 is the model with the highest mean over its own scored pairs; ties
    are broken by ascending tag name for determinism.

    Sign convention (inherited from ``bca_paired_bootstrap_delta``):
    ``delta = candidate_mean - baseline_mean``. A non-baseline candidate with
    ``ci_upper >= 0 >= ci_lower`` is flagged ``overlaps_baseline=True``
    (statistically indistinguishable from top-1 at the configured confidence
    level).
    """
    usable = {m: v for m, v in per_model_pair_totals.items() if v}
    if not usable:
        return None, {}

    model_means: dict[str, float] = {
        m: sum(v.values()) / len(v) for m, v in usable.items()
    }
    # Lex-asc tag is the tiebreaker so re-runs of the same data produce the
    # same top-1 even when two models share the headline mean.
    top1 = sorted(model_means.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
    baseline_pairs = usable[top1]

    comparisons: dict[str, dict[str, Any]] = {}
    for model, cand_pairs in per_model_pair_totals.items():
        if not cand_pairs:
            comparisons[model] = {
                "baseline": top1,
                "is_baseline": model == top1,
                "delta": None,
                "ci_lower": None,
                "ci_upper": None,
                "p_value": None,
                "n_pairs": 0,
                "n_resamples": BOOTSTRAP_ITERATIONS,
                "n_permutations": PERMUTATION_ITERATIONS,
                "confidence_level": CONFIDENCE_LEVEL,
                "rng_seed": BOOTSTRAP_SEED,
                "statistic": Statistic.MEAN.value,
                "overlaps_baseline": None,
                "note": "no scored pairs",
            }
            continue
        if model == top1:
            comparisons[model] = _degenerate_self_comparison(top1)
            comparisons[model]["n_pairs"] = len(baseline_pairs)
            continue

        common = sorted(set(baseline_pairs.keys()) & set(cand_pairs.keys()))
        if len(common) < 2:
            comparisons[model] = {
                "baseline": top1,
                "is_baseline": False,
                "delta": None,
                "ci_lower": None,
                "ci_upper": None,
                "p_value": None,
                "n_pairs": len(common),
                "n_resamples": BOOTSTRAP_ITERATIONS,
                "n_permutations": PERMUTATION_ITERATIONS,
                "confidence_level": CONFIDENCE_LEVEL,
                "rng_seed": BOOTSTRAP_SEED,
                "statistic": Statistic.MEAN.value,
                "overlaps_baseline": None,
                "note": f"insufficient overlap with baseline ({len(common)} pairs)",
            }
            continue

        baseline = [baseline_pairs[k] for k in common]
        candidate = [cand_pairs[k] for k in common]
        delta_res = bca_paired_bootstrap_delta(
            baseline, candidate, statistic=Statistic.MEAN
        )
        perm_res = sign_flip_permutation(
            baseline, candidate, statistic=Statistic.MEAN
        )
        comparisons[model] = {
            "baseline": top1,
            "is_baseline": False,
            "delta": round(delta_res.delta, 4),
            "ci_lower": round(delta_res.lower, 4),
            "ci_upper": round(delta_res.upper, 4),
            "p_value": round(perm_res.p_value, 6),
            "n_pairs": delta_res.n_pairs,
            "n_resamples": delta_res.n_resamples,
            "n_permutations": perm_res.n_permutations_used,
            "permutation_exact": perm_res.exact,
            "confidence_level": delta_res.confidence_level,
            "rng_seed": BOOTSTRAP_SEED,
            "statistic": Statistic.MEAN.value,
            # 95% CI overlaps zero ⇒ delta vs top-1 not statistically significant.
            "overlaps_baseline": bool(delta_res.lower <= 0.0 <= delta_res.upper),
        }
    return top1, comparisons


def apply_top1_comparisons_to_dirs(
    model_dirs: list[Path],
    *,
    verbose: bool = False,
) -> str | None:
    """Compute cross-model paired-bootstrap CIs and patch each
    ``variance-report.json`` with a ``comparisons`` block.

    Models without a readable ``variance-report.json`` are skipped silently;
    models without any per-run reports get a ``comparisons`` block flagged
    with ``note: "no scored pairs"`` so the leaderboard renderer can show an
    explicit "—" rather than a misleading zero.

    Returns the chosen top-1 model name, or ``None`` if no model could be
    used as a baseline.
    """
    per_model: dict[str, dict[str, float]] = {}
    usable_dirs: dict[str, Path] = {}
    for md in model_dirs:
        if not md.is_dir():
            continue
        if not (md / "variance-report.json").exists():
            continue
        per_model[md.name] = _load_pair_totals_from_disk(md)
        usable_dirs[md.name] = md

    top1, comparisons = compute_top1_comparisons(per_model)
    if top1 is None:
        return None

    for model_name, cmp_entry in comparisons.items():
        md = usable_dirs[model_name]
        vp = md / "variance-report.json"
        try:
            data = json.loads(vp.read_text(encoding="utf-8-sig"))
        except Exception as exc:  # noqa: BLE001
            if verbose:
                print(f"  WARN {model_name}: cannot read variance-report.json ({exc})")
            continue
        data["comparisons"] = {
            "schema_version": COMPARISONS_SCHEMA_VERSION,
            "baseline_model": top1,
            "statistic": Statistic.MEAN.value,
            "confidence_level": CONFIDENCE_LEVEL,
            "n_resamples": BOOTSTRAP_ITERATIONS,
            "n_permutations": PERMUTATION_ITERATIONS,
            "rng_seed": BOOTSTRAP_SEED,
            "pairing": "scenario#run",
            "vs_baseline": cmp_entry,
        }
        vp.write_text(
            json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        if verbose:
            if cmp_entry.get("is_baseline"):
                print(f"  OK {model_name}: top-1 baseline")
            elif cmp_entry.get("delta") is None:
                print(f"  OK {model_name}: {cmp_entry.get('note', 'no comparison')}")
            else:
                flag = " (overlaps)" if cmp_entry["overlaps_baseline"] else ""
                print(
                    f"  OK {model_name}: delta={cmp_entry['delta']:+.3f} "
                    f"[{cmp_entry['ci_lower']:+.3f}, {cmp_entry['ci_upper']:+.3f}] "
                    f"p={cmp_entry['p_value']:.4f}{flag}"
                )
    return top1

"""Tests for the cross-model paired-bootstrap CI helpers in ``benchmark.aggregate``.

These cover the LLM-587 deliverable: each cohort's ``variance-report.json``
gets a ``comparisons.vs_baseline`` block (BCa 95% CI + sign-flip p-value) so
the leaderboard can flag models that are statistically indistinguishable from
top-1.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from benchmark.aggregate import (
    COMPARISONS_SCHEMA_VERSION,
    apply_top1_comparisons_to_dirs,
    collect_total_scores_by_pair,
    compute_top1_comparisons,
)
from benchmark.bootstrap_compare import (
    BOOTSTRAP_ITERATIONS,
    BOOTSTRAP_SEED,
    CONFIDENCE_LEVEL,
    Statistic,
)


# ── collect_total_scores_by_pair ────────────────────────────────────────────


def _mk_report(rows: list[tuple[str, float | dict | None]]) -> dict:
    """Build a minimal report shape with a configurable Total Score payload."""
    results = []
    for sid, ts in rows:
        j = {} if ts is None else {"Total Score": ts}
        results.append({"scenario_id": sid, "judgement": j})
    return {"results": results}


def test_collect_total_scores_handles_dict_and_numeric_total_score():
    reports = [
        (1, _mk_report([("s1", {"score": 4.5}), ("s2", 3.0), ("s3", None)])),
        (2, _mk_report([("s1", {"score": 4.0}), ("s2", {"score": 3.5})])),
    ]
    out = collect_total_scores_by_pair(reports)
    assert out == {
        "s1#run1": 4.5,
        "s2#run1": 3.0,
        "s1#run2": 4.0,
        "s2#run2": 3.5,
    }


def test_collect_total_scores_skips_missing_or_malformed():
    reports = [
        (1, _mk_report([("s1", "not-a-number"), (None, 4.0), ("s2", {"no_score": 1})])),
    ]
    assert collect_total_scores_by_pair(reports) == {}


def test_collect_total_scores_empty_reports():
    assert collect_total_scores_by_pair([]) == {}


# ── compute_top1_comparisons ────────────────────────────────────────────────


def _flat(model_scores: dict[str, list[float]]) -> dict[str, dict[str, float]]:
    """Helper: turn ``{model: [scores]}`` into the per-(scenario,run) dict shape
    used by ``compute_top1_comparisons``. Uses ``s{i}#run1`` keys so all models
    share the same pairing."""
    return {
        m: {f"s{i}#run1": v for i, v in enumerate(scores)}
        for m, scores in model_scores.items()
    }


def test_compute_top1_comparisons_empty_input():
    top1, comps = compute_top1_comparisons({})
    assert top1 is None
    assert comps == {}


def test_compute_top1_comparisons_all_models_empty():
    top1, comps = compute_top1_comparisons({"A": {}, "B": {}})
    assert top1 is None
    assert comps == {}


def test_compute_top1_picks_highest_mean():
    data = _flat({
        "low":  [3.0, 3.0, 3.0, 3.0, 3.0],
        "mid":  [4.0, 4.0, 4.0, 4.0, 4.0],
        "high": [4.8, 4.7, 4.6, 4.9, 4.5],
    })
    top1, comps = compute_top1_comparisons(data)
    assert top1 == "high"
    assert comps["high"]["is_baseline"] is True
    assert comps["high"]["delta"] == 0.0
    assert comps["low"]["delta"] is not None
    assert comps["low"]["delta"] < 0  # candidate − baseline ⇒ negative


def test_compute_top1_lex_asc_tiebreak():
    # All three tied at mean 4.0 — lex-ascending tag should win.
    data = _flat({
        "C-model": [4.0] * 5,
        "A-model": [4.0] * 5,
        "B-model": [4.0] * 5,
    })
    top1, _ = compute_top1_comparisons(data)
    assert top1 == "A-model"


def test_compute_top1_degenerate_self_comparison_fields():
    data = _flat({"only": [4.0, 4.5, 5.0]})
    top1, comps = compute_top1_comparisons(data)
    assert top1 == "only"
    entry = comps["only"]
    assert entry["is_baseline"] is True
    assert entry["delta"] == 0.0
    assert entry["ci_lower"] == 0.0
    assert entry["ci_upper"] == 0.0
    assert entry["p_value"] == 1.0
    assert entry["overlaps_baseline"] is True
    assert entry["rng_seed"] == BOOTSTRAP_SEED
    assert entry["statistic"] == Statistic.MEAN.value
    assert entry["n_pairs"] == 3  # filled in to the baseline's pair count


def test_compute_top1_insufficient_overlap():
    # baseline has scored pairs s0/s1/s2; candidate scored only s3 — 0 overlap.
    data = {
        "base": {"s0#run1": 5.0, "s1#run1": 5.0, "s2#run1": 5.0},
        "cand": {"s3#run1": 4.0},
    }
    top1, comps = compute_top1_comparisons(data)
    assert top1 == "base"
    cand = comps["cand"]
    assert cand["is_baseline"] is False
    assert cand["delta"] is None
    assert cand["ci_lower"] is None
    assert cand["ci_upper"] is None
    assert cand["p_value"] is None
    assert cand["n_pairs"] == 0
    assert cand["overlaps_baseline"] is None
    assert "insufficient overlap" in cand["note"]


def test_compute_top1_overlaps_flag_true_when_ci_brackets_zero():
    # Two near-identical samples ⇒ delta CI must include zero.
    n = 50
    data = _flat({
        "base":   [4.5] * n,
        "tied":   [4.5 + (0.01 if i % 2 else -0.01) for i in range(n)],
    })
    _, comps = compute_top1_comparisons(data)
    entry = comps["tied"]
    assert entry["delta"] is not None
    assert entry["ci_lower"] <= 0.0 <= entry["ci_upper"]
    assert entry["overlaps_baseline"] is True


def test_compute_top1_overlaps_flag_false_when_gap_is_large():
    n = 50
    data = _flat({
        "winner": [4.8] * n,
        "loser":  [3.0] * n,
    })
    _, comps = compute_top1_comparisons(data)
    entry = comps["loser"]
    assert entry["delta"] is not None
    assert entry["delta"] < 0
    assert entry["ci_upper"] < 0  # whole CI strictly below zero
    assert entry["overlaps_baseline"] is False


def test_compute_top1_deterministic_with_fixed_seed():
    # The vendored library bakes ``BOOTSTRAP_SEED`` into both BCa and
    # permutation, so re-running on identical inputs must yield identical CIs.
    n = 30
    data = _flat({
        "base": [4.5 + 0.1 * (i % 3) for i in range(n)],
        "cand": [4.4 + 0.1 * (i % 3) for i in range(n)],
    })
    _, comps1 = compute_top1_comparisons(data)
    _, comps2 = compute_top1_comparisons(data)
    a, b = comps1["cand"], comps2["cand"]
    assert a["delta"] == b["delta"]
    assert a["ci_lower"] == b["ci_lower"]
    assert a["ci_upper"] == b["ci_upper"]
    assert a["p_value"] == b["p_value"]


# ── apply_top1_comparisons_to_dirs ──────────────────────────────────────────


def _write_run(model_dir: Path, run_num: int, scores: list[tuple[str, float]]):
    run_dir = model_dir / f"run-{run_num}"
    run_dir.mkdir(parents=True, exist_ok=True)
    report = {"results": [
        {"scenario_id": sid, "judgement": {"Total Score": {"score": s}}}
        for sid, s in scores
    ]}
    (run_dir / "benchmark-report.json").write_text(
        json.dumps(report), encoding="utf-8"
    )


def _seed_model(root: Path, name: str, mean: float, n_scen: int = 5, n_runs: int = 3):
    md = root / name
    md.mkdir(parents=True, exist_ok=True)
    # Pre-existing variance-report.json gets patched (not overwritten).
    (md / "variance-report.json").write_text(
        json.dumps({"overall": {"Total Score": {"mean": mean, "n": n_scen * n_runs}}}),
        encoding="utf-8",
    )
    for run in range(1, n_runs + 1):
        _write_run(md, run, [(f"s{i}", mean) for i in range(n_scen)])
    return md


def test_apply_top1_comparisons_writes_full_block(tmp_path: Path):
    a = _seed_model(tmp_path, "alpha", 4.5)
    b = _seed_model(tmp_path, "beta",  4.0)
    c = _seed_model(tmp_path, "gamma", 3.5)

    top1 = apply_top1_comparisons_to_dirs([a, b, c])
    assert top1 == "alpha"

    for md, is_baseline in [(a, True), (b, False), (c, False)]:
        data = json.loads((md / "variance-report.json").read_text(encoding="utf-8"))
        cmp_block = data["comparisons"]
        assert cmp_block["schema_version"] == COMPARISONS_SCHEMA_VERSION
        assert cmp_block["baseline_model"] == "alpha"
        assert cmp_block["statistic"] == Statistic.MEAN.value
        assert cmp_block["confidence_level"] == CONFIDENCE_LEVEL
        assert cmp_block["n_resamples"] == BOOTSTRAP_ITERATIONS
        assert cmp_block["rng_seed"] == BOOTSTRAP_SEED
        assert cmp_block["pairing"] == "scenario#run"
        assert cmp_block["vs_baseline"]["baseline"] == "alpha"
        assert cmp_block["vs_baseline"]["is_baseline"] is is_baseline


def test_apply_top1_comparisons_preserves_existing_variance_fields(tmp_path: Path):
    md = _seed_model(tmp_path, "solo", 4.2)
    # Add an unrelated field that must survive the patch.
    data = json.loads((md / "variance-report.json").read_text(encoding="utf-8"))
    data["sentinel"] = {"keep_me": True}
    (md / "variance-report.json").write_text(
        json.dumps(data), encoding="utf-8"
    )

    apply_top1_comparisons_to_dirs([md])
    after = json.loads((md / "variance-report.json").read_text(encoding="utf-8"))
    assert after["sentinel"] == {"keep_me": True}
    assert "comparisons" in after


def test_apply_top1_comparisons_skips_dirs_without_variance_report(tmp_path: Path):
    a = _seed_model(tmp_path, "alpha", 4.5)
    # b has runs but no variance-report.json ⇒ should be skipped entirely.
    b = tmp_path / "beta"
    b.mkdir()
    _write_run(b, 1, [("s0", 4.0)])

    top1 = apply_top1_comparisons_to_dirs([a, b])
    assert top1 == "alpha"
    assert not (b / "variance-report.json").exists()


def test_apply_top1_comparisons_returns_none_when_no_usable_models(tmp_path: Path):
    # Directory with no variance-report.json and no run dirs.
    empty = tmp_path / "empty"
    empty.mkdir()
    assert apply_top1_comparisons_to_dirs([empty]) is None


def test_apply_top1_comparisons_significant_gap_marks_not_overlapping(tmp_path: Path):
    # 5 scenarios * 3 runs = 15 paired observations with a clean gap.
    winner = _seed_model(tmp_path, "winner", 4.8, n_scen=5, n_runs=3)
    loser  = _seed_model(tmp_path, "loser",  3.0, n_scen=5, n_runs=3)

    top1 = apply_top1_comparisons_to_dirs([winner, loser])
    assert top1 == "winner"

    loser_data = json.loads((loser / "variance-report.json").read_text(encoding="utf-8"))
    entry = loser_data["comparisons"]["vs_baseline"]
    assert entry["delta"] < 0
    assert entry["ci_upper"] < 0
    assert entry["overlaps_baseline"] is False


@pytest.mark.parametrize("verbose", [True, False])
def test_apply_top1_comparisons_verbose_flag_does_not_crash(
    tmp_path: Path, capsys, verbose: bool
):
    a = _seed_model(tmp_path, "alpha", 4.5)
    b = _seed_model(tmp_path, "beta",  4.0)
    apply_top1_comparisons_to_dirs([a, b], verbose=verbose)
    out = capsys.readouterr().out
    if verbose:
        assert "alpha" in out and "beta" in out
    else:
        assert out == ""

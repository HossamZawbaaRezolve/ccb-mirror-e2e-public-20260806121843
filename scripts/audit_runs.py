"""Audit one or more run-N subdirs for completeness and consistency.

Usage:
    python scripts/audit_runs.py <run_number> [<run_number> ...]
e.g. python scripts/audit_runs.py 1 2
"""
import json
import sys
from pathlib import Path

ROOT = Path("dvc-data/artifacts/fashion-5-runs")
EXPECTED_RUBRICS = {
    "Intent Understanding & User Guidance",
    "Asking Clarification When Needed",
    "Recommendation Usefulness",
    "Add-to-Cart Behavior",
    "Grounding, Coherence & Non-Hallucination",
}

run_nums = [int(a) for a in sys.argv[1:]] or [1]

problems = 0
summary_rows = []

for model_dir in sorted(ROOT.iterdir()):
    if not model_dir.is_dir():
        continue
    for run_num in run_nums:
        rd = model_dir / f"run-{run_num}"
        if not rd.exists():
            continue
        tag = f"{model_dir.name}/run-{run_num}"
        print(f"\n=== {tag} ===")

        # Check for failure marker
        fail_marker = rd / "ALL-RUNS-FAILED.txt"
        if fail_marker.exists():
            print("  [!] ALL-RUNS-FAILED marker present")
            problems += 1
            continue

        rep_path = rd / "benchmark-report.json"
        conv_path = rd / "conversations.json"
        judge_path = rd / "judge-results.json"

        if not rep_path.exists():
            print("  [!] MISSING benchmark-report.json")
            problems += 1
            continue

        rep = json.loads(rep_path.read_text(encoding="utf-8-sig"))
        convs = json.loads(conv_path.read_text(encoding="utf-8-sig")) if conv_path.exists() else []
        judge = json.loads(judge_path.read_text(encoding="utf-8-sig")) if judge_path.exists() else []

        total = rep.get("total_scenarios")
        succ = rep.get("successful")
        failed = rep.get("failed")
        print(f"  total_scenarios={total}, successful={succ}, failed={failed}")
        print(f"  judge_llm={rep.get('judge_llm')}, dialog_hash={rep.get('dialog_hash')}, "
              f"run_index={rep.get('run_index')}")

        results = rep.get("results", [])
        print(f"  results={len(results)}, conversations={len(convs)}, judge-results={len(judge)}")

        rep_sids = [r["scenario_id"] for r in results]
        conv_sids = [c["scenario_id"] for c in convs]
        judge_sids = [j["scenario_id"] for j in judge]
        if rep_sids != conv_sids:
            print("  [!] MISMATCH: report sids != conv sids")
            problems += 1
        if set(judge_sids) - set(rep_sids):
            print("  [!] MISMATCH: judge sids not in report")
            problems += 1

        statuses = {}
        for r in results:
            statuses[r.get("status", "?")] = statuses.get(r.get("status", "?"), 0) + 1
        print(f"  status breakdown: {statuses}")

        n_with_judge = sum(1 for r in results if r.get("judgement"))
        n_null_judge = sum(1 for r in results if r.get("status") == "success" and not r.get("judgement"))
        n_judge_err = sum(1 for r in results if r.get("judgement_error"))
        print(f"  with judgement={n_with_judge}, null (success)={n_null_judge}, errors={n_judge_err}")
        if n_null_judge or n_judge_err:
            problems += 1

        sample = next((r for r in results if r.get("judgement")), None)
        if sample:
            rubrics = set(sample["judgement"].keys()) - {"Total Score", "Average Score"}
            missing = EXPECTED_RUBRICS - rubrics
            if missing:
                print(f"  [!] Missing rubrics: {missing}")
                problems += 1
            bad = [(k, v.get("score")) for k, v in sample["judgement"].items()
                   if k not in ("Total Score", "Average Score")
                   and isinstance(v, dict) and v.get("score") not in (0, 1, 0.0, 1.0)]
            if bad:
                print(f"  [!] Non-binary rubric scores: {bad}")
                problems += 1

        latencies = [r.get("total_latency_seconds", 0) for r in results if r.get("status") == "success"]
        if latencies:
            print(f"  latency: avg={sum(latencies)/len(latencies):.1f}s, "
                  f"max={max(latencies):.1f}s, min={min(latencies):.1f}s")
        turn_counts = [len(r.get("result_dialog", [])) for r in results if r.get("status") == "success"]
        if turn_counts:
            print(f"  turns: avg={sum(turn_counts)/len(turn_counts):.1f}, "
                  f"max={max(turn_counts)}, min={min(turn_counts)}")

        score = sum(
            r["judgement"].get("Total Score", {}).get("score", 0)
            for r in results if r.get("judgement") and isinstance(r["judgement"].get("Total Score"), dict)
        )
        print(f"  total judge score = {score:.1f}")
        summary_rows.append((tag, total, succ, failed, n_with_judge, n_null_judge, score))

print("\n\n========= SUMMARY =========")
print(f"{'run':<55} {'tot':>4} {'succ':>5} {'fail':>5} {'judg':>5} {'null':>5} {'score':>7}")
for row in summary_rows:
    print(f"{row[0]:<55} {row[1]:>4} {row[2]:>5} {row[3]:>5} {row[4]:>5} {row[5]:>5} {row[6]:>7.1f}")
print(f"\nTotal problems flagged: {problems}")

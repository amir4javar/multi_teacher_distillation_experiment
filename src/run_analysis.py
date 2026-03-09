# Script: run_analysis.py
"""
Phase 4 — Full analysis pipeline.

Runs every analysis step in order, then prints the final success
checklist.  Individual steps can be toggled via CLI flags.

Usage:
    python src/run_analysis.py                # everything
    python src/run_analysis.py --table-only   # just the results table
    python src/run_analysis.py --skip-plots   # skip slow visualisations
    python src/run_analysis.py --tasks sst2 mrpc
"""

import os
import sys
import json
import argparse

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _PROJECT_ROOT)
os.chdir(_PROJECT_ROOT)

os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["WANDB_DISABLED"] = "true"

from configs.config import TASKS
from analysis.results_table import (
    build_results_table, print_results_table, compute_success_metrics,
)
from analysis.agreement_analysis import (
    run_agreement_analysis, agreement_summary_table,
)
from analysis.failure_analysis import (
    run_failure_analysis, failure_summary_table,
)
from analysis.visualizations import generate_all_plots


def print_checklist(metrics):
    """Step 4.7 — Print the pass/fail success checklist."""
    print(f"\n{'='*60}")
    print("  DISTILLATION SUCCESS CHECKLIST")
    print(f"{'='*60}\n")

    dg = metrics["distillation_gain"]
    ma = metrics["multi_teacher_advantage"]
    gc = metrics["gap_closed_pct"]

    checks = []

    # Check 1
    passed = dg > 0
    checks.append(passed)
    status = "PASS" if passed else "FAIL"
    print(f"  [{status}] CHECK 1: Distilled student > baseline?")
    print(f"         Gain: {dg*100:+.2f} pp")
    if passed:
        print(f"         -> Distillation transferred useful knowledge.")
    else:
        print(f"         -> Something is wrong (check T, alpha, training).")

    # Check 2
    passed = ma > 0
    checks.append(passed)
    status = "PASS" if passed else "FAIL"
    print(f"\n  [{status}] CHECK 2: Best multi-teacher > best single-teacher?")
    print(f"         Advantage: {ma*100:+.2f} pp")
    if passed:
        print(f"         -> Multiple teachers provide complementary knowledge.")
    else:
        print(f"         -> One teacher dominates; others may add noise.")

    # Check 3
    passed = gc >= 30.0
    checks.append(passed)
    status = "PASS" if passed else ("WARN" if gc >= 15.0 else "FAIL")
    print(f"\n  [{status}] CHECK 3: Gap closed >= 30%?")
    print(f"         Gap closed: {gc:.1f}%")
    if gc >= 50:
        print(f"         -> Strong distillation result.")
    elif gc >= 30:
        print(f"         -> Solid result, typical for distillation.")
    elif gc >= 15:
        print(f"         -> Modest impact; student may be too small or "
              f"teachers not diverse enough.")
    else:
        print(f"         -> Limited impact — investigate temperature/alpha.")

    # Check 4 — per-task
    per_task = metrics["per_task_advantage"]
    tasks_helped = sum(1 for v in per_task.values() if v > 0)
    passed = tasks_helped >= len(per_task) / 2
    checks.append(passed)
    status = "PASS" if passed else "FAIL"
    print(f"\n  [{status}] CHECK 4: Multi-teacher helps on majority of tasks?")
    print(f"         Tasks where multi > single: {tasks_helped}/{len(per_task)}")
    for task, adv in per_task.items():
        sign = "+" if adv >= 0 else ""
        tag = "v" if adv > 0 else "x"
        print(f"           [{tag}] {task:<6} {sign}{adv*100:.2f} pp")

    total_passed = sum(checks)
    print(f"\n  {'─'*40}")
    print(f"  Result: {total_passed}/{len(checks)} checks passed")
    if total_passed == len(checks):
        print(f"  Multi-teacher distillation is working well!")
    elif total_passed >= len(checks) - 1:
        print(f"  Mostly successful — review the failed check.")
    else:
        print(f"  Room for improvement — review failed checks above.")
    print()

    return checks


def main():
    parser = argparse.ArgumentParser(description="Phase 4 analysis pipeline")
    parser.add_argument("--tasks", nargs="+", default=list(TASKS.keys()),
                        choices=list(TASKS.keys()))
    parser.add_argument("--table-only", action="store_true",
                        help="Only build and print the results table")
    parser.add_argument("--skip-plots", action="store_true",
                        help="Skip generating visualisation PNGs")
    args = parser.parse_args()

    # ── Step 4.2: Master results table ──
    print("\n" + "#" * 60)
    print("#  STEP 4.2: BUILDING MASTER RESULTS TABLE")
    print("#" * 60)
    df = build_results_table()
    print_results_table(df)

    # ── Step 4.3: Key success metrics ──
    print("#" * 60)
    print("#  STEP 4.3: COMPUTING SUCCESS METRICS")
    print("#" * 60)
    metrics = compute_success_metrics(df)

    if args.table_only:
        print_checklist(metrics)
        return

    # ── Step 4.4: Agreement analysis ──
    print("\n" + "#" * 60)
    print("#  STEP 4.4: TEACHER AGREEMENT ANALYSIS")
    print("#" * 60)
    agreement_results = run_agreement_analysis(tasks=args.tasks)
    agreement_summary_table(agreement_results)

    # ── Step 4.5: Failure analysis ──
    print("\n" + "#" * 60)
    print("#  STEP 4.5: FAILURE CASE ANALYSIS")
    print("#" * 60)
    failure_results = run_failure_analysis(tasks=args.tasks)
    failure_summary_table(failure_results)

    # ── Step 4.6: Visualisations ──
    if not args.skip_plots:
        print("\n" + "#" * 60)
        print("#  STEP 4.6: GENERATING VISUALISATIONS")
        print("#" * 60)
        generate_all_plots(df, agreement_results, failure_results)

    # ── Step 4.7: Checklist ──
    print("\n" + "#" * 60)
    print("#  STEP 4.7: SUCCESS CHECKLIST")
    print("#" * 60)
    print_checklist(metrics)

    # ── Save everything ──
    os.makedirs("results", exist_ok=True)
    df.to_csv("results/master_results.csv", index=False)
    with open("results/success_metrics.json", "w") as f:
        serializable = {k: v for k, v in metrics.items()
                        if not isinstance(v, dict)}
        serializable["per_task_advantage"] = metrics["per_task_advantage"]
        json.dump(serializable, f, indent=2)
    print(f"  Saved results/master_results.csv")
    print(f"  Saved results/success_metrics.json")


if __name__ == "__main__":
    main()

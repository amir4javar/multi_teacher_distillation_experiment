# analysis/results_table.py
"""
Step 4.2 — Master comparison table.
Step 4.3 — Key success metrics computed from the table.
"""

import os
import sys
import pandas as pd

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

from configs.config import TASKS
from analysis.utils import (
    TASK_LIST, TEACHER_KEYS, MULTI_STRATEGIES,
    read_metric, teacher_results_path, results_path,
)


def build_results_table():
    """
    Build a DataFrame with one row per method and one column per task,
    plus a Type column and an AVG column.

    Row groups:
        - Teachers (upper-bound reference)
        - Student baseline (no distillation)
        - Single-teacher distillation (one row per teacher)
        - Multi-teacher strategies (one row per strategy)
    """
    rows = []

    # --- Teachers ---
    for tk in TEACHER_KEYS:
        row = {"Method": f"Teacher: {tk}", "Type": "teacher"}
        for task in TASK_LIST:
            row[task] = read_metric(teacher_results_path(tk, task), task)
        rows.append(row)

    # --- Student baseline ---
    row = {"Method": "Student: no distillation", "Type": "baseline"}
    for task in TASK_LIST:
        row[task] = read_metric(results_path("baseline", task), task)
    rows.append(row)

    # --- Single-teacher distillation ---
    for tk in TEACHER_KEYS:
        row = {"Method": f"Distill: {tk}", "Type": "single_teacher"}
        for task in TASK_LIST:
            path = results_path(f"single_{tk}", task)
            row[task] = read_metric(path, task)
        rows.append(row)

    # --- Multi-teacher strategies ---
    for strat in MULTI_STRATEGIES:
        row = {"Method": f"Multi: {strat}", "Type": "multi_teacher"}
        for task in TASK_LIST:
            row[task] = read_metric(results_path(strat, task), task)
        rows.append(row)

    df = pd.DataFrame(rows)
    numeric_cols = [c for c in TASK_LIST if c in df.columns]
    df["AVG"] = df[numeric_cols].mean(axis=1)
    return df


def print_results_table(df):
    """Pretty-print the master table to the console."""
    print(f"\n{'='*80}")
    print("  MASTER RESULTS TABLE")
    print(f"{'='*80}")
    header = f"  {'Method':<30}"
    for task in TASK_LIST:
        header += f" {task.upper():>8}"
    header += f" {'AVG':>8}"
    print(header)
    print(f"  {'-'*70}")

    prev_type = None
    for _, row in df.iterrows():
        if row["Type"] != prev_type and prev_type is not None:
            print(f"  {'-'*70}")
        prev_type = row["Type"]

        line = f"  {row['Method']:<30}"
        for task in TASK_LIST:
            val = row[task]
            if val is not None and pd.notna(val):
                line += f" {val*100:>7.2f}%"
            else:
                line += f" {'N/A':>8}"
        avg = row["AVG"]
        if avg is not None and pd.notna(avg):
            line += f" {avg*100:>7.2f}%"
        else:
            line += f" {'N/A':>8}"
        print(line)

    print(f"  {'-'*70}\n")


def compute_success_metrics(df):
    """
    Step 4.3 — Compute the key numbers that determine whether
    multi-teacher distillation was successful.

    Returns:
        dict of named metrics
    """
    results = {}

    baseline_row = df[df["Type"] == "baseline"]
    multi_rows = df[df["Type"] == "multi_teacher"]
    single_rows = df[df["Type"] == "single_teacher"]
    teacher_rows = df[df["Type"] == "teacher"]

    baseline_avg = baseline_row["AVG"].values[0]
    best_multi_avg = multi_rows["AVG"].max()
    best_single_avg = single_rows["AVG"].max()
    best_teacher_avg = teacher_rows["AVG"].max()

    best_multi_name = multi_rows.loc[multi_rows["AVG"].idxmax(), "Method"]
    best_single_name = single_rows.loc[single_rows["AVG"].idxmax(), "Method"]

    # 1. Distillation gain
    distill_gain = best_multi_avg - baseline_avg
    results["distillation_gain"] = distill_gain

    # 2. Multi-teacher advantage over best single teacher
    multi_advantage = best_multi_avg - best_single_avg
    results["multi_teacher_advantage"] = multi_advantage

    # 3. Teacher-student gap closed
    gap_total = best_teacher_avg - baseline_avg
    gap_closed = best_multi_avg - baseline_avg
    pct_closed = (gap_closed / gap_total * 100) if gap_total > 0 else 0.0
    results["gap_total"] = gap_total
    results["gap_closed"] = gap_closed
    results["gap_closed_pct"] = pct_closed

    # 4. Per-task multi vs single advantage
    per_task = {}
    for task in TASK_LIST:
        multi_best = multi_rows[task].max()
        single_best = single_rows[task].max()
        per_task[task] = multi_best - single_best
    results["per_task_advantage"] = per_task

    # --- Print ---
    print(f"{'='*60}")
    print("  KEY SUCCESS METRICS")
    print(f"{'='*60}")
    print(f"\n  Best multi-teacher strategy: {best_multi_name}")
    print(f"  Best single-teacher:         {best_single_name}\n")

    print(f"  1. Distillation gain over baseline:  "
          f"+{distill_gain*100:.2f} pp")
    print(f"  2. Multi-teacher advantage:          "
          f"+{multi_advantage*100:.2f} pp")
    print(f"  3. Teacher-student gap:              "
          f"{gap_total*100:.2f} pp")
    print(f"     Gap closed by best multi:         "
          f"{gap_closed*100:.2f} pp ({pct_closed:.1f}%)")
    print(f"\n  4. Per-task multi vs best-single advantage:")
    for task, adv in per_task.items():
        sign = "+" if adv >= 0 else ""
        print(f"     {task:<6} {sign}{adv*100:.2f} pp")

    print()
    return results


if __name__ == "__main__":
    df = build_results_table()
    print_results_table(df)
    compute_success_metrics(df)

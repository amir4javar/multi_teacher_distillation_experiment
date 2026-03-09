# analysis/agreement_analysis.py
"""
Step 4.4 — Teacher agreement analysis.

Splits validation examples into agreement regions (all-agree,
partial-disagree, full-disagree) and measures student accuracy
in each region.  Compares single-teacher vs multi-teacher students
on the disagreement subsets to see if the ensemble consensus helps.
"""

import os
import sys
import numpy as np
import pandas as pd

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

from configs.config import TASKS
from analysis.utils import (
    TASK_LIST, TEACHER_KEYS, MULTI_STRATEGIES,
    load_teacher_val_predictions, get_student_predictions,
    checkpoint_path,
)


def classify_agreement(teacher_preds_dict, num_labels):
    """
    Classify each validation example into agreement regions.

    Args:
        teacher_preds_dict: {teacher_key: np.array of int preds}
        num_labels: number of classes for this task

    Returns:
        dict with boolean masks: "all_agree", "partial", "full_disagree"
        and int array "num_unique" (number of distinct teacher predictions
        per example).
    """
    stacked = np.stack(list(teacher_preds_dict.values()), axis=0)  # (T, N)
    num_unique = np.array([len(set(stacked[:, i]))
                           for i in range(stacked.shape[1])])

    all_agree = num_unique == 1
    full_disagree = num_unique == min(len(teacher_preds_dict), num_labels)
    partial = ~all_agree & ~full_disagree

    return {
        "all_agree": all_agree,
        "partial": partial,
        "full_disagree": full_disagree,
        "num_unique": num_unique,
    }


def analyze_agreement_for_task(task_name, student_preds, labels,
                               teacher_preds_dict, label="student"):
    """
    Print student accuracy broken down by teacher-agreement region.

    Returns:
        dict mapping region name -> {"accuracy", "count", "pct"}
    """
    num_labels = TASKS[task_name]["num_labels"]
    regions = classify_agreement(teacher_preds_dict, num_labels)
    total = len(labels)
    results = {}

    print(f"\n  {label}:")
    for region_name in ["all_agree", "partial", "full_disagree"]:
        mask = regions[region_name]
        n = mask.sum()
        if n == 0:
            print(f"    {region_name:<18}  no examples")
            results[region_name] = {"accuracy": None, "count": 0, "pct": 0.0}
            continue
        acc = (student_preds[mask] == labels[mask]).mean()
        pct = n / total * 100
        print(f"    {region_name:<18}  acc={acc*100:.2f}%  "
              f"({n:>5} examples, {pct:.1f}%)")
        results[region_name] = {"accuracy": acc, "count": int(n), "pct": pct}

    return results


def run_agreement_analysis(tasks=None):
    """
    Full agreement analysis across tasks, comparing the best
    single-teacher student against each multi-teacher student.

    Returns:
        Nested dict: {task: {strategy_label: {region: metrics}}}
    """
    if tasks is None:
        tasks = TASK_LIST

    all_results = {}

    for task_name in tasks:
        print(f"\n{'='*60}")
        print(f"  AGREEMENT ANALYSIS: {task_name.upper()}")
        print(f"{'='*60}")

        teacher_preds, _ = load_teacher_val_predictions(task_name)

        num_labels = TASKS[task_name]["num_labels"]
        regions = classify_agreement(teacher_preds, num_labels)
        total = regions["all_agree"].shape[0]
        print(f"\n  Teacher agreement distribution:")
        for r in ["all_agree", "partial", "full_disagree"]:
            n = regions[r].sum()
            print(f"    {r:<18}  {n:>5} ({n/total*100:.1f}%)")

        task_results = {}

        # --- Single-teacher baselines ---
        for tk in TEACHER_KEYS:
            ckpt = checkpoint_path(f"single_{tk}", task_name)
            if not os.path.isdir(ckpt):
                print(f"\n  [SKIP] {ckpt} not found")
                continue
            preds, labels = get_student_predictions(ckpt, task_name)
            label = f"Single: {tk}"
            res = analyze_agreement_for_task(
                task_name, preds, labels, teacher_preds, label=label
            )
            task_results[label] = res

        # --- Multi-teacher strategies ---
        for strat in MULTI_STRATEGIES:
            ckpt = checkpoint_path(strat, task_name)
            if not os.path.isdir(ckpt):
                print(f"\n  [SKIP] {ckpt} not found")
                continue
            preds, labels = get_student_predictions(ckpt, task_name)
            label = f"Multi: {strat}"
            res = analyze_agreement_for_task(
                task_name, preds, labels, teacher_preds, label=label
            )
            task_results[label] = res

        # --- Baseline (no distillation) ---
        ckpt = checkpoint_path("baseline", task_name)
        if os.path.isdir(ckpt):
            preds, labels = get_student_predictions(ckpt, task_name)
            res = analyze_agreement_for_task(
                task_name, preds, labels, teacher_preds,
                label="Baseline (no distill)"
            )
            task_results["Baseline (no distill)"] = res

        all_results[task_name] = task_results

    return all_results


def agreement_summary_table(all_results):
    """
    Build a concise DataFrame: for each task, show the accuracy
    delta (multi best − single best) on disagreement examples.
    """
    rows = []
    for task, strategies in all_results.items():
        single_accs, multi_accs = [], []
        for label, regions in strategies.items():
            disagree_acc = None
            for r in ["partial", "full_disagree"]:
                if regions[r]["accuracy"] is not None and regions[r]["count"] > 0:
                    disagree_acc = regions[r]["accuracy"]
                    break
            if disagree_acc is None:
                continue
            if label.startswith("Single:"):
                single_accs.append(disagree_acc)
            elif label.startswith("Multi:"):
                multi_accs.append(disagree_acc)

        if single_accs and multi_accs:
            rows.append({
                "task": task,
                "best_single_disagree_acc": max(single_accs),
                "best_multi_disagree_acc": max(multi_accs),
                "delta": max(multi_accs) - max(single_accs),
            })

    if rows:
        df = pd.DataFrame(rows)
        print(f"\n{'='*60}")
        print("  DISAGREEMENT REGION: MULTI vs SINGLE ADVANTAGE")
        print(f"{'='*60}")
        for _, r in df.iterrows():
            sign = "+" if r["delta"] >= 0 else ""
            print(f"  {r['task']:<6}  single={r['best_single_disagree_acc']*100:.2f}%  "
                  f"multi={r['best_multi_disagree_acc']*100:.2f}%  "
                  f"delta={sign}{r['delta']*100:.2f} pp")
        return df
    return pd.DataFrame()


if __name__ == "__main__":
    results = run_agreement_analysis()
    agreement_summary_table(results)

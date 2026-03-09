# analysis/failure_analysis.py
"""
Step 4.5 — Failure case analysis.

For each distilled student, categorise every validation error into:
  1. All teachers also wrong    → distillation can't fix this
  2. ≥1 teacher was right       → knowledge transfer failed
  3. Teachers disagreed         → student picked the wrong side

Comparing these distributions across strategies reveals *where*
each strategy's fusion falls short.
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


def categorise_errors(student_preds, labels, teacher_preds_dict):
    """
    Split student errors into three categories.

    Returns:
        dict with keys:
          total_errors, all_teachers_wrong, teacher_right_student_wrong,
          error_on_disagreement — each an int count.
        Plus boolean masks for downstream use.
    """
    stacked = np.stack(list(teacher_preds_dict.values()), axis=0)  # (T, N)

    student_wrong = student_preds != labels

    all_teachers_wrong = np.ones(len(labels), dtype=bool)
    any_teacher_right = np.zeros(len(labels), dtype=bool)
    for tk in teacher_preds_dict:
        correct = teacher_preds_dict[tk] == labels
        all_teachers_wrong &= ~correct
        any_teacher_right |= correct

    teachers_disagree = np.array([
        len(set(stacked[:, i])) > 1 for i in range(stacked.shape[1])
    ])

    cat1 = student_wrong & all_teachers_wrong
    cat2 = student_wrong & any_teacher_right
    cat3 = student_wrong & teachers_disagree

    total = int(student_wrong.sum())
    return {
        "total_errors": total,
        "all_teachers_wrong": int(cat1.sum()),
        "teacher_right_student_wrong": int(cat2.sum()),
        "error_on_disagreement": int(cat3.sum()),
        "mask_student_wrong": student_wrong,
        "mask_cat1": cat1,
        "mask_cat2": cat2,
        "mask_cat3": cat3,
    }


def print_error_breakdown(label, cats, total_examples):
    """Print a single strategy's error breakdown."""
    t = cats["total_errors"]
    if t == 0:
        print(f"  {label}: 0 errors")
        return

    err_rate = t / total_examples * 100
    c1 = cats["all_teachers_wrong"]
    c2 = cats["teacher_right_student_wrong"]
    c3 = cats["error_on_disagreement"]
    print(f"  {label}:  {t} errors ({err_rate:.1f}% error rate)")
    print(f"    All teachers also wrong:  {c1:>5}  ({c1/t*100:5.1f}%)")
    print(f"    ≥1 teacher was right:     {c2:>5}  ({c2/t*100:5.1f}%)")
    print(f"    Error on disagreement:    {c3:>5}  ({c3/t*100:5.1f}%)")


def run_failure_analysis(tasks=None):
    """
    Run failure categorisation for every available student checkpoint.

    Returns:
        Nested dict: {task: {strategy_label: error_cats}}
    """
    if tasks is None:
        tasks = TASK_LIST

    all_results = {}

    for task_name in tasks:
        print(f"\n{'='*60}")
        print(f"  FAILURE ANALYSIS: {task_name.upper()}")
        print(f"{'='*60}")

        teacher_preds, _ = load_teacher_val_predictions(task_name)
        task_results = {}

        strategies_to_check = (
            [("Baseline", "baseline")]
            + [(f"Single: {tk}", f"single_{tk}") for tk in TEACHER_KEYS]
            + [(f"Multi: {s}", s) for s in MULTI_STRATEGIES]
        )

        labels = None
        for label, strategy_key in strategies_to_check:
            ckpt = checkpoint_path(strategy_key, task_name)
            if not os.path.isdir(ckpt):
                continue
            preds, gt = get_student_predictions(ckpt, task_name)
            if labels is None:
                labels = gt

            cats = categorise_errors(preds, labels, teacher_preds)
            print_error_breakdown(label, cats, len(labels))
            task_results[label] = cats
            print()

        all_results[task_name] = task_results

    return all_results


def failure_summary_table(all_results):
    """
    Produce a concise DataFrame showing, for each task × strategy,
    what fraction of errors come from the "teacher right, student wrong"
    category — the failures that better fusion could fix.
    """
    rows = []
    for task, strategies in all_results.items():
        for label, cats in strategies.items():
            t = cats["total_errors"]
            if t == 0:
                continue
            rows.append({
                "task": task,
                "strategy": label,
                "total_errors": t,
                "all_teachers_wrong_pct": cats["all_teachers_wrong"] / t * 100,
                "teacher_right_pct": cats["teacher_right_student_wrong"] / t * 100,
                "disagree_error_pct": cats["error_on_disagreement"] / t * 100,
            })

    if not rows:
        return pd.DataFrame()

    df = pd.DataFrame(rows)
    print(f"\n{'='*70}")
    print("  FAILURE CATEGORY SUMMARY (% of each strategy's errors)")
    print(f"{'='*70}")
    print(f"  {'Task':<6} {'Strategy':<22} {'Errs':>5} "
          f"{'AllWrong':>9} {'Fixable':>9} {'Disagree':>9}")
    print(f"  {'-'*65}")
    for _, r in df.iterrows():
        print(f"  {r['task']:<6} {r['strategy']:<22} {r['total_errors']:>5} "
              f"{r['all_teachers_wrong_pct']:>8.1f}% "
              f"{r['teacher_right_pct']:>8.1f}% "
              f"{r['disagree_error_pct']:>8.1f}%")

    return df


if __name__ == "__main__":
    results = run_failure_analysis()
    failure_summary_table(results)

# analysis/teacher_confidence.py
"""
Report average teacher confidence from precomputed logits.

For each (teacher, task, split) combination, computes:
  - Mean max probability  (how confident the teacher is on average)
  - Mean entropy          (how spread the probability mass is)
  - % high-confidence     (fraction of examples where max prob > 0.95)

Usage:
    python analysis/teacher_confidence.py
    python analysis/teacher_confidence.py --split val
    python analysis/teacher_confidence.py --tasks sst2 mrpc
"""

import os
import sys
import argparse
import numpy as np
from scipy.special import softmax

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _PROJECT_ROOT)
os.chdir(_PROJECT_ROOT)

from configs.config import TASKS, TEACHERS

LOGITS_DIR = "data/soft_labels"
TEACHER_KEYS = list(TEACHERS.keys())
TASK_LIST = list(TASKS.keys())


def confidence_stats(logits):
    """
    Compute confidence statistics from raw logits.

    Args:
        logits: np.array of shape (N, C)

    Returns:
        dict with mean_max_prob, mean_entropy, high_conf_pct
    """
    probs = softmax(logits, axis=-1)
    max_probs = probs.max(axis=-1)
    entropy = -(probs * np.log(probs + 1e-12)).sum(axis=-1)

    return {
        "mean_max_prob": float(max_probs.mean()),
        "mean_entropy": float(entropy.mean()),
        "high_conf_pct": float((max_probs > 0.95).mean() * 100),
        "n_examples": logits.shape[0],
    }


def run_confidence_report(tasks=None, split="train"):
    """
    Print a table of teacher confidence stats per task.

    Returns:
        List of result dicts.
    """
    if tasks is None:
        tasks = TASK_LIST

    suffix = "_logits.npy" if split == "train" else "_val_logits.npy"
    all_stats = []

    print(f"\n{'='*85}")
    print(f"  TEACHER CONFIDENCE REPORT  (split={split})")
    print(f"{'='*85}")
    print(f"  {'Teacher':<18} {'Task':<6} {'Samples':>8} "
          f"{'MeanMaxProb':>12} {'MeanEntropy':>12} {'%HighConf':>10}")
    print(f"  {'-'*75}")

    for task in tasks:
        for tk in TEACHER_KEYS:
            path = os.path.join(LOGITS_DIR, task, f"{tk}{suffix}")
            if not os.path.isfile(path):
                print(f"  {tk:<18} {task:<6} {'[missing]':>8}")
                continue

            logits = np.load(path)
            stats = confidence_stats(logits)
            stats["teacher"] = tk
            stats["task"] = task
            stats["split"] = split
            all_stats.append(stats)

            print(f"  {tk:<18} {task:<6} {stats['n_examples']:>8} "
                  f"{stats['mean_max_prob']:>11.4f} "
                  f"{stats['mean_entropy']:>11.4f} "
                  f"{stats['high_conf_pct']:>9.1f}%")

        print(f"  {'-'*75}")

    # Per-teacher averages across tasks
    print(f"\n  {'--- Averages across tasks ---':^75}")
    print(f"  {'Teacher':<18} {'MeanMaxProb':>12} {'MeanEntropy':>12} {'%HighConf':>10}")
    print(f"  {'-'*55}")
    for tk in TEACHER_KEYS:
        tk_stats = [s for s in all_stats if s["teacher"] == tk]
        if not tk_stats:
            continue
        avg_mp = np.mean([s["mean_max_prob"] for s in tk_stats])
        avg_ent = np.mean([s["mean_entropy"] for s in tk_stats])
        avg_hc = np.mean([s["high_conf_pct"] for s in tk_stats])
        print(f"  {tk:<18} {avg_mp:>11.4f} {avg_ent:>11.4f} {avg_hc:>9.1f}%")

    # Per-task averages across teachers
    print(f"\n  {'--- Averages across teachers ---':^75}")
    print(f"  {'Task':<18} {'MeanMaxProb':>12} {'MeanEntropy':>12} {'%HighConf':>10}")
    print(f"  {'-'*55}")
    for task in tasks:
        t_stats = [s for s in all_stats if s["task"] == task]
        if not t_stats:
            continue
        avg_mp = np.mean([s["mean_max_prob"] for s in t_stats])
        avg_ent = np.mean([s["mean_entropy"] for s in t_stats])
        avg_hc = np.mean([s["high_conf_pct"] for s in t_stats])
        print(f"  {task:<18} {avg_mp:>11.4f} {avg_ent:>11.4f} {avg_hc:>9.1f}%")

    print()
    return all_stats


def main():
    parser = argparse.ArgumentParser(
        description="Teacher confidence analysis from soft-label logits"
    )
    parser.add_argument(
        "--tasks", nargs="+", default=TASK_LIST, choices=TASK_LIST,
        help="GLUE tasks to analyse (default: all)",
    )
    parser.add_argument(
        "--split", default="train", choices=["train", "val"],
        help="Which split's logits to use (default: train)",
    )
    args = parser.parse_args()

    run_confidence_report(tasks=args.tasks, split=args.split)


if __name__ == "__main__":
    main()

# Script: run_distillation.py
"""
Run multi-teacher distillation across all GLUE tasks with all four
combination strategies.

Usage:
    python src/run_distillation.py                      # all strategies, all tasks
    python src/run_distillation.py --strategies average  # one strategy, all tasks
    python src/run_distillation.py --tasks sst2 mrpc     # all strategies, subset of tasks
    python src/run_distillation.py --strategies learned --tasks sst2
"""

import os
import sys
import json
import argparse
import torch

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _PROJECT_ROOT)
os.chdir(_PROJECT_ROOT)

os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["WANDB_DISABLED"] = "true"

from configs.config import TASKS
from student.distillation_trainer import train_distilled_student
from student.strategies import (
    average_strategy,
    make_weighted_strategy,
    best_per_sample_strategy,
    make_learned_strategy,
)

STRATEGY_NAMES = ["average", "weighted", "best_per_sample", "learned"]


def run_strategy(strategy_name, task_name):
    """Build the strategy callable + extra params, then train."""

    if strategy_name == "average":
        return train_distilled_student(
            task_name=task_name,
            strategy_fn=average_strategy,
            strategy_name="average",
        )

    elif strategy_name == "weighted":
        strategy_fn = make_weighted_strategy(task_name)
        return train_distilled_student(
            task_name=task_name,
            strategy_fn=strategy_fn,
            strategy_name="weighted",
        )

    elif strategy_name == "best_per_sample":
        return train_distilled_student(
            task_name=task_name,
            strategy_fn=best_per_sample_strategy,
            strategy_name="best_per_sample",
        )

    elif strategy_name == "learned":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        strategy_fn, extra_params = make_learned_strategy(device)
        return train_distilled_student(
            task_name=task_name,
            strategy_fn=strategy_fn,
            strategy_name="learned",
            extra_params=extra_params,
            needs_hidden_states=True,
        )

    else:
        raise ValueError(f"Unknown strategy: {strategy_name}")


def main():
    parser = argparse.ArgumentParser(
        description="Multi-teacher distillation for GLUE tasks"
    )
    parser.add_argument(
        "--strategies", nargs="+", default=STRATEGY_NAMES,
        choices=STRATEGY_NAMES,
        help="Which strategies to run (default: all four)",
    )
    parser.add_argument(
        "--tasks", nargs="+", default=list(TASKS.keys()),
        choices=list(TASKS.keys()),
        help="Which GLUE tasks to run (default: all four)",
    )
    args = parser.parse_args()

    all_results = {}

    for task_name in args.tasks:
        for strategy_name in args.strategies:
            print(f"\n{'#'*60}")
            print(f"#  {strategy_name.upper()} / {task_name.upper()}")
            print(f"{'#'*60}")

            try:
                results = run_strategy(strategy_name, task_name)
                key = f"{strategy_name}/{task_name}"
                all_results[key] = results
                print(f"\n  >> {key}: {results}")
            except Exception as e:
                print(f"\n  [ERROR] {strategy_name}/{task_name}: {e}")
                import traceback
                traceback.print_exc()

    # ── Summary table ──
    print(f"\n\n{'='*70}")
    print("  DISTILLATION RESULTS SUMMARY")
    print(f"{'='*70}")
    print(f"  {'Strategy':<18} {'Task':<8} {'Metric':<10} {'Value':<10}")
    print(f"  {'-'*46}")

    for key, res in sorted(all_results.items()):
        strategy, task = key.split("/")
        metric_name = TASKS[task]["metric"]
        value = res.get(metric_name, "N/A")
        if isinstance(value, float):
            value = f"{value:.4f}"
        print(f"  {strategy:<18} {task:<8} {metric_name:<10} {value:<10}")

    # Save consolidated results
    os.makedirs("student/checkpoints", exist_ok=True)
    summary_path = "student/checkpoints/distillation_summary.json"
    with open(summary_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\n  Full results saved to {summary_path}")


if __name__ == "__main__":
    main()

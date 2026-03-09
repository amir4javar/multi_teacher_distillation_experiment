# Script: run_single_teacher.py
"""
Single-teacher distillation baselines.

Trains the student 3 times per task (once per teacher), using only that
teacher's logits.  These baselines let you measure how much the
multi-teacher combination strategies actually add on top of the best
single teacher.

Usage:
    python src/run_single_teacher.py                                  # all teachers, all tasks
    python src/run_single_teacher.py --teachers bert-large            # one teacher, all tasks
    python src/run_single_teacher.py --tasks sst2 mrpc                # all teachers, subset
    python src/run_single_teacher.py --teachers roberta-large --tasks sst2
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

from configs.config import TASKS, TEACHERS
from student.distillation_trainer import train_distilled_student
from student.strategies import single_teacher_strategy


def main():
    teacher_keys = list(TEACHERS.keys())

    parser = argparse.ArgumentParser(
        description="Single-teacher distillation baselines"
    )
    parser.add_argument(
        "--teachers", nargs="+", default=teacher_keys,
        choices=teacher_keys,
        help="Which teachers to distill from (default: all three)",
    )
    parser.add_argument(
        "--tasks", nargs="+", default=list(TASKS.keys()),
        choices=list(TASKS.keys()),
        help="Which GLUE tasks to run (default: all four)",
    )
    args = parser.parse_args()

    all_results = {}

    for task_name in args.tasks:
        for teacher_key in args.teachers:
            strategy_name = f"single_{teacher_key}"

            print(f"\n{'#'*60}")
            print(f"#  {strategy_name.upper()} / {task_name.upper()}")
            print(f"{'#'*60}")

            try:
                results = train_distilled_student(
                    task_name=task_name,
                    strategy_fn=single_teacher_strategy,
                    strategy_name=strategy_name,
                    teacher_keys=[teacher_key],
                )
                key = f"{strategy_name}/{task_name}"
                all_results[key] = results
                print(f"\n  >> {key}: {results}")
            except Exception as e:
                print(f"\n  [ERROR] {strategy_name}/{task_name}: {e}")
                import traceback
                traceback.print_exc()

    # ── Summary table ──
    print(f"\n\n{'='*70}")
    print("  SINGLE-TEACHER DISTILLATION RESULTS")
    print(f"{'='*70}")
    print(f"  {'Teacher':<22} {'Task':<8} {'Metric':<10} {'Value':<10}")
    print(f"  {'-'*50}")

    for key, res in sorted(all_results.items()):
        strategy, task = key.split("/")
        metric_name = TASKS[task]["metric"]
        value = res.get(metric_name, "N/A")
        if isinstance(value, float):
            value = f"{value:.4f}"
        print(f"  {strategy:<22} {task:<8} {metric_name:<10} {value:<10}")

    # Save consolidated results
    os.makedirs("student/checkpoints", exist_ok=True)
    summary_path = "student/checkpoints/single_teacher_summary.json"
    with open(summary_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\n  Full results saved to {summary_path}")


if __name__ == "__main__":
    main()

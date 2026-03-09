# experiments/run_temperature_sweep.py
"""
Experiment 1: Temperature sweep.

Trains the student at each temperature in {1, 2, 4, 8, 12, 20} with
alpha fixed at 0.5, comparing:
  - DeBERTa-base single-teacher distillation
  - Multi-teacher average fusion (all three teachers)

This answers: how does temperature affect distillation quality, and does
the effect differ between single-teacher and multi-teacher configurations?
(High-confidence teachers like ours produce near-one-hot distributions at
T=1; higher temperatures reveal the "dark knowledge" in the soft labels.)

Results are saved to experiments/results/temperature_sweep/ and also
stored as individual checkpoints under student/checkpoints/.

Usage:
    python experiments/run_temperature_sweep.py
    python experiments/run_temperature_sweep.py --tasks sst2 mrpc
    python experiments/run_temperature_sweep.py --temperatures 1 4 8 20
    python experiments/run_temperature_sweep.py --tasks sst2 --temperatures 4 8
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
from student.distillation_trainer import train_distilled_student
from student.strategies import single_teacher_strategy, average_strategy

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "configs"))
from sweep_config import TEMPERATURES, FIXED_ALPHA, SWEEP_CONFIGS

RESULTS_DIR = "experiments/results/temperature_sweep"


def _run_one(config_name, config_spec, task_name, temperature, alpha):
    """
    Build the strategy and call train_distilled_student for one configuration.

    Checkpoint directory: student/checkpoints/exp1_{config_name}_T{temperature}/{task_name}/
    """
    strategy_tag = f"exp1_{config_name}_T{int(temperature) if temperature == int(temperature) else temperature}"

    if config_spec["type"] == "single":
        results = train_distilled_student(
            task_name=task_name,
            strategy_fn=single_teacher_strategy,
            strategy_name=strategy_tag,
            distill_config={"temperature": temperature, "alpha": alpha},
            teacher_keys=[config_spec["teacher_key"]],
        )
    else:  # multi average
        results = train_distilled_student(
            task_name=task_name,
            strategy_fn=average_strategy,
            strategy_name=strategy_tag,
            distill_config={"temperature": temperature, "alpha": alpha},
        )

    results["config_name"] = config_name
    results["sweep_temperature"] = temperature
    results["sweep_alpha"] = alpha
    return results


def main():
    parser = argparse.ArgumentParser(
        description="Experiment 1: Temperature sweep (DeBERTa single vs. multi-average)"
    )
    parser.add_argument(
        "--tasks", nargs="+", default=list(TASKS.keys()),
        choices=list(TASKS.keys()),
        help="GLUE tasks to run (default: all four)",
    )
    parser.add_argument(
        "--temperatures", nargs="+", type=float, default=TEMPERATURES,
        help="Temperatures to sweep (default: 1 2 4 8 12 20)",
    )
    args = parser.parse_args()

    os.makedirs(RESULTS_DIR, exist_ok=True)

    all_results = {}
    failed = []

    print(f"\n{'='*70}")
    print(f"  EXPERIMENT 1: TEMPERATURE SWEEP")
    print(f"  Tasks:        {args.tasks}")
    print(f"  Temperatures: {args.temperatures}")
    print(f"  Fixed alpha:  {FIXED_ALPHA}")
    print(f"  Configs:      {list(SWEEP_CONFIGS.keys())}")
    print(f"  Total runs:   {len(args.tasks) * len(SWEEP_CONFIGS) * len(args.temperatures)}")
    print(f"{'='*70}\n")

    for task_name in args.tasks:
        for config_name, config_spec in SWEEP_CONFIGS.items():
            for temperature in args.temperatures:
                run_key = f"{task_name}/{config_name}/T{temperature}"

                print(f"\n{'#'*60}")
                print(f"#  Exp1 | task={task_name} | config={config_name} | T={temperature}")
                print(f"{'#'*60}")

                try:
                    results = _run_one(
                        config_name, config_spec, task_name,
                        temperature, FIXED_ALPHA
                    )
                    all_results[run_key] = results
                    metric_name = TASKS[task_name]["metric"]
                    print(f"\n  >> {run_key}: {metric_name}={results.get(metric_name, 'N/A'):.4f}")
                except Exception as e:
                    print(f"\n  [ERROR] {run_key}: {e}")
                    import traceback
                    traceback.print_exc()
                    failed.append(run_key)

    # ── Save results ──────────────────────────────────────────────────────────
    summary_path = os.path.join(RESULTS_DIR, "temperature_sweep_results.json")
    with open(summary_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\n\nFull results saved to {summary_path}")

    # ── Print summary table ───────────────────────────────────────────────────
    print(f"\n{'='*70}")
    print("  EXPERIMENT 1: TEMPERATURE SWEEP SUMMARY")
    print(f"{'='*70}")
    print(f"  {'Task':<8} {'Config':<22} {'T':<6} {'Metric':<12} {'Value'}")
    print(f"  {'-'*58}")

    for key in sorted(all_results.keys()):
        res = all_results[key]
        task = res["task"]
        config = res["config_name"]
        temp = res["sweep_temperature"]
        metric_name = TASKS[task]["metric"]
        value = res.get(metric_name, "N/A")
        if isinstance(value, float):
            value = f"{value:.4f}"
        print(f"  {task:<8} {config:<22} {temp:<6} {metric_name:<12} {value}")

    if failed:
        print(f"\n  FAILED runs ({len(failed)}): {failed}")

    print(f"\n  Done. Next step: run experiments/run_alpha_sweep.py")


if __name__ == "__main__":
    main()

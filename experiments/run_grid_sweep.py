# experiments/run_grid_sweep.py
"""
Grid sweep: all combinations of temperature × alpha.

Temperatures : [3, 6, 9]
Alphas       : [0.3, 0.5, 0.7]
Configurations: single_deberta, multi_average
Tasks        : sst2, mnli, qqp, mrpc

Total runs   : 3 × 3 × 2 × 4 = 72

Results are saved to experiments/results/grid_sweep/grid_sweep_results.json.
Checkpoints go to student/checkpoints/grid_{config}_T{T}_A{alpha}/{task}/.

Usage:
    python experiments/run_grid_sweep.py
    python experiments/run_grid_sweep.py --tasks sst2 mrpc
    python experiments/run_grid_sweep.py --temperatures 3 6 --alphas 0.3 0.5
    python experiments/run_grid_sweep.py --configs single_deberta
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
from sweep_config import SWEEP_CONFIGS

#GRID_TEMPERATURES = [3, 6, 9]
GRID_TEMPERATURES = [20]
GRID_ALPHAS       = [0.5, 0.7]
GRID_CONFIGS      = ["single_deberta", "multi_average"]

RESULTS_DIR = "experiments/results/grid_sweep"


def _run_one(config_name, config_spec, task_name, temperature, alpha):
    """Train one (config, task, T, alpha) combination."""
    t_str = f"{temperature:g}"
    a_str = f"{alpha:g}"
    strategy_tag = f"grid_{config_name}_T{t_str}_A{a_str}"

    if config_spec["type"] == "single":
        results = train_distilled_student(
            task_name=task_name,
            strategy_fn=single_teacher_strategy,
            strategy_name=strategy_tag,
            distill_config={"temperature": temperature, "alpha": alpha},
            teacher_keys=[config_spec["teacher_key"]],
        )
    else:
        results = train_distilled_student(
            task_name=task_name,
            strategy_fn=average_strategy,
            strategy_name=strategy_tag,
            distill_config={"temperature": temperature, "alpha": alpha},
        )

    results["config_name"] = config_name
    results["grid_temperature"] = temperature
    results["grid_alpha"] = alpha
    return results


def _print_grid_table(all_results, tasks, configs, temperatures, alphas):
    """Print a compact T×alpha grid for each (config, task) pair."""
    for config_name in configs:
        for task_name in tasks:
            metric_name = TASKS[task_name]["metric"]
            print(f"\n  {config_name}  /  {task_name}  [{metric_name}]")
            # Header row
            col_header = "T / alpha"
            header = f"  {col_header:<10}"
            for a in alphas:
                header += f"  {a:^8}"
            print(header)
            print(f"  {'-'*40}")
            for t in temperatures:
                row = f"  T={t:<8}"
                for a in alphas:
                    key = f"{task_name}/{config_name}/T{t:g}_A{a:g}"
                    res = all_results.get(key)
                    if res:
                        val = res.get(metric_name, float("nan"))
                        cell = f"{val:.4f}" if isinstance(val, float) else str(val)
                    else:
                        cell = "  n/a  "
                    row += f"  {cell:^8}"
                print(row)


def main():
    parser = argparse.ArgumentParser(
        description="Grid sweep: temperature × alpha for single_deberta and multi_average"
    )
    parser.add_argument(
        "--tasks", nargs="+", default=list(TASKS.keys()),
        choices=list(TASKS.keys()),
        help="GLUE tasks (default: all four)",
    )
    parser.add_argument(
        "--temperatures", nargs="+", type=float, default=GRID_TEMPERATURES,
        help="Temperatures to sweep (default: 3 6 9)",
    )
    parser.add_argument(
        "--alphas", nargs="+", type=float, default=GRID_ALPHAS,
        help="Alpha values to sweep (default: 0.3 0.5 0.7)",
    )
    parser.add_argument(
        "--configs", nargs="+", default=GRID_CONFIGS,
        choices=list(SWEEP_CONFIGS.keys()),
        help="Configurations to run (default: single_deberta multi_average)",
    )
    args = parser.parse_args()

    os.makedirs(RESULTS_DIR, exist_ok=True)

    total = len(args.tasks) * len(args.configs) * len(args.temperatures) * len(args.alphas)
    print(f"\n{'='*70}")
    print(f"  GRID SWEEP: temperature × alpha")
    print(f"  Tasks:        {args.tasks}")
    print(f"  Configs:      {args.configs}")
    print(f"  Temperatures: {args.temperatures}")
    print(f"  Alphas:       {args.alphas}")
    print(f"  Total runs:   {total}")
    print(f"{'='*70}\n")

    all_results = {}
    failed = []
    run_num = 0

    for task_name in args.tasks:
        for config_name in args.configs:
            config_spec = SWEEP_CONFIGS[config_name]
            for temperature in args.temperatures:
                for alpha in args.alphas:
                    run_num += 1
                    run_key = f"{task_name}/{config_name}/T{temperature:g}_A{alpha:g}"

                    print(f"\n{'#'*60}")
                    print(f"#  Grid [{run_num}/{total}] | {task_name} | {config_name} "
                          f"| T={temperature} | alpha={alpha}")
                    print(f"{'#'*60}")

                    try:
                        results = _run_one(
                            config_name, config_spec, task_name, temperature, alpha
                        )
                        all_results[run_key] = results
                        metric_name = TASKS[task_name]["metric"]
                        print(f"\n  >> {run_key}: "
                              f"{metric_name}={results.get(metric_name, 'N/A'):.4f}")
                    except Exception as e:
                        print(f"\n  [ERROR] {run_key}: {e}")
                        import traceback
                        traceback.print_exc()
                        failed.append(run_key)

    # ── Save results ──────────────────────────────────────────────────────────
    out_path = os.path.join(RESULTS_DIR, "grid_sweep_results.json")
    with open(out_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\n\nResults saved to {out_path}")

    # ── Print T × alpha grids ─────────────────────────────────────────────────
    print(f"\n{'='*70}")
    print("  GRID SWEEP SUMMARY  (T rows × alpha columns)")
    print(f"{'='*70}")
    _print_grid_table(all_results, args.tasks, args.configs,
                      args.temperatures, args.alphas)

    if failed:
        print(f"\n  FAILED runs ({len(failed)}): {failed}")


if __name__ == "__main__":
    main()

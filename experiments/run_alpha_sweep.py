# experiments/run_alpha_sweep.py
"""
Experiment 2: Alpha sweep.

Sweeps alpha in {0.1, 0.3, 0.5, 0.7, 0.9} at the best temperature found
in Experiment 1.  If Experiment 1 results are not available, the script
falls back to FIXED_TEMPERATURE (6.0) or you can supply --temperature.

This answers: how should the balance between teacher soft labels and
ground-truth hard labels be set?  With highly confident teachers (>0.99
mean max probability), does a higher alpha (more teacher signal) help or
does it over-fit to the teachers' confident distributions?

Results are saved to experiments/results/alpha_sweep/.

Usage:
    python experiments/run_alpha_sweep.py
    python experiments/run_alpha_sweep.py --temperature 8
    python experiments/run_alpha_sweep.py --alphas 0.3 0.5 0.7
    python experiments/run_alpha_sweep.py --tasks sst2 mrpc --alphas 0.1 0.5 0.9
"""

import os
import sys
import json
import argparse
from collections import defaultdict

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _PROJECT_ROOT)
os.chdir(_PROJECT_ROOT)

os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["WANDB_DISABLED"] = "true"

from configs.config import TASKS
from student.distillation_trainer import train_distilled_student
from student.strategies import single_teacher_strategy, average_strategy

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "configs"))
from sweep_config import ALPHAS, FIXED_TEMPERATURE, SWEEP_CONFIGS

RESULTS_DIR = "experiments/results/alpha_sweep"
EXP1_RESULTS = "experiments/results/temperature_sweep/temperature_sweep_results.json"


def find_best_temperature(tasks):
    """
    Read Experiment 1 results and return the temperature with the highest
    average metric across both sweep configurations and the given tasks.

    Falls back to FIXED_TEMPERATURE if Experiment 1 has not been run yet.
    """
    if not os.path.exists(EXP1_RESULTS):
        print(f"  [INFO] Exp1 results not found at {EXP1_RESULTS}.")
        print(f"  [INFO] Falling back to T={FIXED_TEMPERATURE}. "
              f"Run run_temperature_sweep.py first for data-driven selection.")
        return FIXED_TEMPERATURE

    with open(EXP1_RESULTS) as f:
        exp1 = json.load(f)

    temp_scores = defaultdict(list)
    for res in exp1.values():
        task = res["task"]
        if task not in tasks:
            continue
        temp = res["sweep_temperature"]
        metric_name = TASKS[task]["metric"]
        score = res.get(metric_name)
        if score is not None:
            temp_scores[temp].append(score)

    if not temp_scores:
        print(f"  [WARN] No matching Exp1 results for tasks={tasks}. "
              f"Falling back to T={FIXED_TEMPERATURE}.")
        return FIXED_TEMPERATURE

    best_temp = max(
        temp_scores,
        key=lambda t: sum(temp_scores[t]) / len(temp_scores[t])
    )
    avg = sum(temp_scores[best_temp]) / len(temp_scores[best_temp])
    print(f"  Best temperature from Exp1: T={best_temp}  "
          f"(avg metric across both configs & {tasks} = {avg:.4f})")
    return best_temp


def _run_one(config_name, config_spec, task_name, temperature, alpha):
    """
    Build the strategy and call train_distilled_student for one configuration.

    Checkpoint directory:
        student/checkpoints/exp2_{config_name}_A{alpha}/{task_name}/
    """
    # Format alpha cleanly: 0.1 -> "0.1", 0.30 -> "0.3"
    alpha_str = f"{alpha:g}"
    strategy_tag = f"exp2_{config_name}_A{alpha_str}"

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
        description="Experiment 2: Alpha sweep (DeBERTa single vs. multi-average)"
    )
    parser.add_argument(
        "--tasks", nargs="+", default=list(TASKS.keys()),
        choices=list(TASKS.keys()),
        help="GLUE tasks to run (default: all four)",
    )
    parser.add_argument(
        "--alphas", nargs="+", type=float, default=ALPHAS,
        help="Alpha values to sweep (default: 0.1 0.3 0.5 0.7 0.9)",
    )
    parser.add_argument(
        "--temperature", type=float, default=None,
        help="Override temperature (auto-detected from Exp1 results if not set)",
    )
    args = parser.parse_args()

    os.makedirs(RESULTS_DIR, exist_ok=True)

    # Determine temperature to use
    temperature = args.temperature
    if temperature is None:
        temperature = find_best_temperature(args.tasks)
    else:
        print(f"  Using user-supplied temperature: T={temperature}")

    print(f"\n{'='*70}")
    print(f"  EXPERIMENT 2: ALPHA SWEEP")
    print(f"  Tasks:           {args.tasks}")
    print(f"  Alphas:          {args.alphas}")
    print(f"  Fixed temp:      T={temperature}")
    print(f"  Configs:         {list(SWEEP_CONFIGS.keys())}")
    print(f"  Total runs:      {len(args.tasks) * len(SWEEP_CONFIGS) * len(args.alphas)}")
    print(f"{'='*70}\n")

    all_results = {}
    failed = []

    for task_name in args.tasks:
        for config_name, config_spec in SWEEP_CONFIGS.items():
            for alpha in args.alphas:
                alpha_str = f"{alpha:g}"
                run_key = f"{task_name}/{config_name}/A{alpha_str}"

                print(f"\n{'#'*60}")
                print(f"#  Exp2 | task={task_name} | config={config_name} | alpha={alpha}")
                print(f"{'#'*60}")

                try:
                    results = _run_one(
                        config_name, config_spec, task_name,
                        temperature, alpha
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
    summary_path = os.path.join(RESULTS_DIR, "alpha_sweep_results.json")
    with open(summary_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\n\nFull results saved to {summary_path}")

    # ── Print summary table ───────────────────────────────────────────────────
    print(f"\n{'='*70}")
    print("  EXPERIMENT 2: ALPHA SWEEP SUMMARY")
    print(f"{'='*70}")
    print(f"  {'Task':<8} {'Config':<22} {'Alpha':<7} {'Metric':<12} {'Value'}")
    print(f"  {'-'*58}")

    for key in sorted(all_results.keys()):
        res = all_results[key]
        task = res["task"]
        config = res["config_name"]
        alpha = res["sweep_alpha"]
        metric_name = TASKS[task]["metric"]
        value = res.get(metric_name, "N/A")
        if isinstance(value, float):
            value = f"{value:.4f}"
        print(f"  {task:<8} {config:<22} {alpha:<7} {metric_name:<12} {value}")

    if failed:
        print(f"\n  FAILED runs ({len(failed)}): {failed}")

    print(f"\n  Done. Next step: run experiments/run_full_comparison.py")


if __name__ == "__main__":
    main()

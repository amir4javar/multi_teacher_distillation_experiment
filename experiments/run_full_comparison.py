# experiments/run_full_comparison.py
"""
Experiment 3: Full strategy comparison at optimal hyperparameters.

Runs all 7 configurations (3 single-teacher + 4 multi-teacher strategies)
on all 4 GLUE tasks with 3 random seeds at the (temperature, alpha) pair
found to be best in Experiments 1 and 2.

If Experiments 1 and 2 have not been run yet, falls back to
FIXED_TEMPERATURE and FIXED_ALPHA from sweep_config, or you can supply
--temperature and --alpha directly.

Seed variation is implemented by patching the module-level SEED variable
in student.distillation_trainer before each call.  The variable is always
restored to its original value after each run.

Results are saved to experiments/results/full_comparison/ with per-run
JSONs and a consolidated summary that includes mean ± std across seeds.

Usage:
    python experiments/run_full_comparison.py
    python experiments/run_full_comparison.py --temperature 8 --alpha 0.5
    python experiments/run_full_comparison.py --tasks sst2 mrpc
    python experiments/run_full_comparison.py --configs single_deberta-base multi_average
    python experiments/run_full_comparison.py --seeds 42 123
"""

import os
import sys
import json
import argparse
import math
from collections import defaultdict

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _PROJECT_ROOT)
os.chdir(_PROJECT_ROOT)

os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["WANDB_DISABLED"] = "true"

import torch

from configs.config import TASKS
import student.distillation_trainer as _dt_module   # patched for seed control
from student.distillation_trainer import train_distilled_student
from student.strategies import (
    single_teacher_strategy,
    average_strategy,
    make_weighted_strategy,
    best_per_sample_strategy,
    make_learned_strategy,
)

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "configs"))
from sweep_config import SEEDS, FIXED_TEMPERATURE, FIXED_ALPHA, ALL_CONFIGS

RESULTS_DIR = "experiments/results/full_comparison"
EXP1_RESULTS = "experiments/results/temperature_sweep/temperature_sweep_results.json"
EXP2_RESULTS = "experiments/results/alpha_sweep/alpha_sweep_results.json"


# ── Optimal hyperparameter selection ─────────────────────────────────────────

def _best_value_from_sweep(path, sweep_key, tasks):
    """
    Read a sweep result file and return the value of `sweep_key`
    (e.g. "sweep_temperature") that achieves the highest average metric
    across both sweep configs and the given tasks.

    Returns None if the file does not exist or contains no matching data.
    """
    if not os.path.exists(path):
        return None

    with open(path) as f:
        data = json.load(f)

    value_scores = defaultdict(list)
    for res in data.values():
        task = res["task"]
        if task not in tasks:
            continue
        val = res.get(sweep_key)
        metric_name = TASKS[task]["metric"]
        score = res.get(metric_name)
        if val is not None and score is not None:
            value_scores[val].append(score)

    if not value_scores:
        return None

    return max(value_scores, key=lambda v: sum(value_scores[v]) / len(value_scores[v]))


def find_optimal_hyperparams(tasks, override_temp=None, override_alpha=None):
    """Determine the best (temperature, alpha) from prior sweep results."""
    temperature = override_temp
    alpha = override_alpha

    if temperature is None:
        best = _best_value_from_sweep(EXP1_RESULTS, "sweep_temperature", tasks)
        if best is not None:
            temperature = best
            print(f"  [Exp1] Best temperature: T={temperature}")
        else:
            temperature = FIXED_TEMPERATURE
            print(f"  [Exp1] Results not found. Using fallback T={temperature}. "
                  f"Run run_temperature_sweep.py first for data-driven selection.")

    if alpha is None:
        best = _best_value_from_sweep(EXP2_RESULTS, "sweep_alpha", tasks)
        if best is not None:
            alpha = best
            print(f"  [Exp2] Best alpha: alpha={alpha}")
        else:
            alpha = FIXED_ALPHA
            print(f"  [Exp2] Results not found. Using fallback alpha={alpha}. "
                  f"Run run_alpha_sweep.py first for data-driven selection.")

    return temperature, alpha


# ── Strategy builder ──────────────────────────────────────────────────────────

def _build_strategy(config_name, config_spec, task_name):
    """
    Instantiate the strategy callable and any extra parameters.

    Returns (strategy_fn, extra_params, needs_hidden_states).
    """
    cfg_type = config_spec["type"]

    if cfg_type == "single":
        return single_teacher_strategy, None, False

    strategy = config_spec["strategy"]

    if strategy == "average":
        return average_strategy, None, False

    if strategy == "weighted":
        strategy_fn = make_weighted_strategy(task_name)
        return strategy_fn, None, False

    if strategy == "best_per_sample":
        return best_per_sample_strategy, None, False

    if strategy == "learned":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        strategy_fn, extra_params = make_learned_strategy(device)
        return strategy_fn, extra_params, True

    raise ValueError(f"Unknown strategy: {strategy!r} in config {config_name!r}")


# ── Single run ────────────────────────────────────────────────────────────────

def _run_one(config_name, config_spec, task_name, temperature, alpha, seed):
    """
    Run one (config, task, seed) training job.

    Seeds are applied by temporarily patching the SEED module variable in
    student.distillation_trainer.  The original value is always restored.

    Checkpoint directory:
        student/checkpoints/exp3_{config_name}_s{seed}/{task_name}/
    """
    seed_str = str(seed)
    strategy_tag = f"exp3_{config_name}_s{seed_str}"

    strategy_fn, extra_params, needs_hidden = _build_strategy(
        config_name, config_spec, task_name
    )

    # Patch seed for this run
    original_seed = _dt_module.SEED
    _dt_module.SEED = seed
    try:
        kwargs = dict(
            task_name=task_name,
            strategy_fn=strategy_fn,
            strategy_name=strategy_tag,
            distill_config={"temperature": temperature, "alpha": alpha},
            needs_hidden_states=needs_hidden,
        )
        if config_spec["type"] == "single":
            kwargs["teacher_keys"] = [config_spec["teacher_key"]]
        if extra_params is not None:
            kwargs["extra_params"] = extra_params

        results = train_distilled_student(**kwargs)
    finally:
        _dt_module.SEED = original_seed

    results["config_name"] = config_name
    results["seed"] = seed
    results["opt_temperature"] = temperature
    results["opt_alpha"] = alpha
    return results


# ── Summary statistics ────────────────────────────────────────────────────────

def _compute_summary(all_results):
    """
    Group runs by (task, config_name) and compute mean ± std across seeds.

    Returns a dict: {task: {config_name: {"mean": float, "std": float, "n": int}}}
    """
    grouped = defaultdict(lambda: defaultdict(list))
    for res in all_results.values():
        task = res["task"]
        config = res["config_name"]
        metric_name = TASKS[task]["metric"]
        score = res.get(metric_name)
        if score is not None:
            grouped[task][config].append(score)

    summary = {}
    for task, configs in grouped.items():
        summary[task] = {}
        for config, scores in configs.items():
            n = len(scores)
            mean = sum(scores) / n
            variance = sum((s - mean) ** 2 for s in scores) / max(n - 1, 1)
            std = math.sqrt(variance)
            summary[task][config] = {"mean": mean, "std": std, "n": n, "scores": scores}

    return summary


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Experiment 3: Full strategy comparison with multiple seeds"
    )
    parser.add_argument(
        "--tasks", nargs="+", default=list(TASKS.keys()),
        choices=list(TASKS.keys()),
        help="GLUE tasks to run (default: all four)",
    )
    parser.add_argument(
        "--configs", nargs="+", default=list(ALL_CONFIGS.keys()),
        choices=list(ALL_CONFIGS.keys()),
        help="Configurations to run (default: all 7)",
    )
    parser.add_argument(
        "--seeds", nargs="+", type=int, default=SEEDS,
        help="Random seeds (default: 42 123 456)",
    )
    parser.add_argument(
        "--temperature", type=float, default=None,
        help="Override temperature (auto-detected from Exp1 if not set)",
    )
    parser.add_argument(
        "--alpha", type=float, default=None,
        help="Override alpha (auto-detected from Exp2 if not set)",
    )
    args = parser.parse_args()

    os.makedirs(RESULTS_DIR, exist_ok=True)

    # Determine optimal hyperparameters
    print("\n  Determining optimal hyperparameters...")
    temperature, alpha = find_optimal_hyperparams(
        args.tasks, args.temperature, args.alpha
    )

    total_runs = len(args.tasks) * len(args.configs) * len(args.seeds)
    print(f"\n{'='*70}")
    print(f"  EXPERIMENT 3: FULL STRATEGY COMPARISON")
    print(f"  Tasks:        {args.tasks}")
    print(f"  Configs:      {args.configs}")
    print(f"  Seeds:        {args.seeds}")
    print(f"  Temperature:  T={temperature}")
    print(f"  Alpha:        alpha={alpha}")
    print(f"  Total runs:   {total_runs}")
    print(f"{'='*70}\n")

    all_results = {}
    failed = []
    run_num = 0

    for task_name in args.tasks:
        for config_name in args.configs:
            config_spec = ALL_CONFIGS[config_name]
            for seed in args.seeds:
                run_num += 1
                run_key = f"{task_name}/{config_name}/s{seed}"

                print(f"\n{'#'*60}")
                print(f"#  Exp3 [{run_num}/{total_runs}] | task={task_name} | "
                      f"config={config_name} | seed={seed}")
                print(f"{'#'*60}")

                try:
                    results = _run_one(
                        config_name, config_spec, task_name,
                        temperature, alpha, seed
                    )
                    all_results[run_key] = results
                    metric_name = TASKS[task_name]["metric"]
                    print(f"\n  >> {run_key}: {metric_name}={results.get(metric_name, 'N/A'):.4f}")
                except Exception as e:
                    print(f"\n  [ERROR] {run_key}: {e}")
                    import traceback
                    traceback.print_exc()
                    failed.append(run_key)

    # ── Save per-run results ──────────────────────────────────────────────────
    runs_path = os.path.join(RESULTS_DIR, "full_comparison_runs.json")
    with open(runs_path, "w") as f:
        json.dump(all_results, f, indent=2)

    # ── Compute and save mean ± std summary ───────────────────────────────────
    summary = _compute_summary(all_results)
    summary_path = os.path.join(RESULTS_DIR, "full_comparison_summary.json")
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\n\nPer-run results saved to  {runs_path}")
    print(f"Summary (mean±std) saved to {summary_path}")

    # ── Print master table ────────────────────────────────────────────────────
    print(f"\n{'='*80}")
    print("  EXPERIMENT 3: MASTER RESULTS TABLE  (mean ± std across seeds)")
    print(f"{'='*80}")

    all_config_names = args.configs
    col_w = 10
    header_task = f"  {'Config':<28}"
    for task_name in args.tasks:
        header_task += f"  {task_name:^{col_w}}"
    header_task += f"  {'Avg':^{col_w}}"
    print(header_task)
    print(f"  {'-'*78}")

    for config_name in all_config_names:
        row = f"  {config_name:<28}"
        task_means = []
        for task_name in args.tasks:
            if task_name in summary and config_name in summary[task_name]:
                s = summary[task_name][config_name]
                cell = f"{s['mean']:.3f}±{s['std']:.3f}"
            else:
                cell = "  n/a   "
            row += f"  {cell:^{col_w}}"
            if task_name in summary and config_name in summary[task_name]:
                task_means.append(summary[task_name][config_name]["mean"])
        if task_means:
            avg_mean = sum(task_means) / len(task_means)
            row += f"  {avg_mean:.3f}     "
        print(row)

    if failed:
        print(f"\n  FAILED runs ({len(failed)}): {failed}")

    print(f"\n  Done. Run experiments/analysis/build_tables.py and "
          f"experiments/analysis/generate_plots.py for full analysis.")


if __name__ == "__main__":
    main()

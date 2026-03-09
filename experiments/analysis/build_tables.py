# experiments/analysis/build_tables.py
"""
Build CSV result tables from all three experiments.

Reads JSON result files from experiments/results/ and outputs:
  experiments/results/tables/temperature_sweep.csv
  experiments/results/tables/alpha_sweep.csv
  experiments/results/tables/full_comparison.csv  (per-run)
  experiments/results/tables/full_comparison_summary.csv  (mean ± std)

Usage:
    python experiments/analysis/build_tables.py
    python experiments/analysis/build_tables.py --experiments 1 2
    python experiments/analysis/build_tables.py --experiments 3
"""

import os
import sys
import json
import argparse
import csv
import math
from collections import defaultdict

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, _PROJECT_ROOT)
os.chdir(_PROJECT_ROOT)

from configs.config import TASKS

RESULTS_BASE = "experiments/results"
TABLES_DIR = "experiments/results/tables"


# ── Helpers ───────────────────────────────────────────────────────────────────

def _load_json(path):
    if not os.path.exists(path):
        print(f"  [SKIP] File not found: {path}")
        return None
    with open(path) as f:
        return json.load(f)


def _write_csv(path, fieldnames, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"  Wrote {len(rows)} rows to {path}")


# ── Experiment 1: Temperature sweep table ─────────────────────────────────────

def build_temperature_table():
    data = _load_json(
        os.path.join(RESULTS_BASE, "temperature_sweep", "temperature_sweep_results.json")
    )
    if data is None:
        return

    rows = []
    for res in data.values():
        task = res["task"]
        metric_name = TASKS[task]["metric"]
        rows.append({
            "task":        task,
            "config":      res.get("config_name", res.get("strategy", "")),
            "temperature": res["sweep_temperature"],
            "alpha":       res.get("sweep_alpha", ""),
            "metric":      metric_name,
            "value":       round(res.get(metric_name, float("nan")), 6),
        })

    # Sort by task, config, temperature
    rows.sort(key=lambda r: (r["task"], r["config"], r["temperature"]))

    _write_csv(
        os.path.join(TABLES_DIR, "temperature_sweep.csv"),
        fieldnames=["task", "config", "temperature", "alpha", "metric", "value"],
        rows=rows,
    )


# ── Experiment 2: Alpha sweep table ──────────────────────────────────────────

def build_alpha_table():
    data = _load_json(
        os.path.join(RESULTS_BASE, "alpha_sweep", "alpha_sweep_results.json")
    )
    if data is None:
        return

    rows = []
    for res in data.values():
        task = res["task"]
        metric_name = TASKS[task]["metric"]
        rows.append({
            "task":        task,
            "config":      res.get("config_name", res.get("strategy", "")),
            "temperature": res.get("sweep_temperature", ""),
            "alpha":       res["sweep_alpha"],
            "metric":      metric_name,
            "value":       round(res.get(metric_name, float("nan")), 6),
        })

    rows.sort(key=lambda r: (r["task"], r["config"], r["alpha"]))

    _write_csv(
        os.path.join(TABLES_DIR, "alpha_sweep.csv"),
        fieldnames=["task", "config", "temperature", "alpha", "metric", "value"],
        rows=rows,
    )


# ── Experiment 3: Full comparison tables ─────────────────────────────────────

def build_full_comparison_tables():
    runs_data = _load_json(
        os.path.join(RESULTS_BASE, "full_comparison", "full_comparison_runs.json")
    )
    if runs_data is None:
        return

    # Per-run CSV
    run_rows = []
    for res in runs_data.values():
        task = res["task"]
        metric_name = TASKS[task]["metric"]
        run_rows.append({
            "task":        task,
            "config":      res.get("config_name", res.get("strategy", "")),
            "seed":        res.get("seed", ""),
            "temperature": res.get("opt_temperature", res.get("temperature", "")),
            "alpha":       res.get("opt_alpha", res.get("alpha", "")),
            "metric":      metric_name,
            "value":       round(res.get(metric_name, float("nan")), 6),
        })

    run_rows.sort(key=lambda r: (r["task"], r["config"], str(r["seed"])))

    _write_csv(
        os.path.join(TABLES_DIR, "full_comparison.csv"),
        fieldnames=["task", "config", "seed", "temperature", "alpha", "metric", "value"],
        rows=run_rows,
    )

    # Summary (mean ± std) CSV — one row per (task, config)
    grouped = defaultdict(list)
    for res in runs_data.values():
        task = res["task"]
        config = res.get("config_name", res.get("strategy", ""))
        metric_name = TASKS[task]["metric"]
        score = res.get(metric_name)
        if score is not None:
            grouped[(task, config)].append(score)

    summary_rows = []
    for (task, config), scores in sorted(grouped.items()):
        n = len(scores)
        mean = sum(scores) / n
        variance = sum((s - mean) ** 2 for s in scores) / max(n - 1, 1)
        std = math.sqrt(variance)
        metric_name = TASKS[task]["metric"]
        summary_rows.append({
            "task":   task,
            "config": config,
            "n_seeds": n,
            "metric": metric_name,
            "mean":   round(mean, 6),
            "std":    round(std, 6),
            "mean_pm_std": f"{mean:.4f} ± {std:.4f}",
        })

    _write_csv(
        os.path.join(TABLES_DIR, "full_comparison_summary.csv"),
        fieldnames=["task", "config", "n_seeds", "metric", "mean", "std", "mean_pm_std"],
        rows=summary_rows,
    )

    # Print master table (tasks as columns)
    _print_master_table(grouped)


def _print_master_table(grouped):
    """Print a human-readable pivot table: configs × tasks."""
    tasks = list(TASKS.keys())

    # Collect all config names
    all_configs = sorted({config for (_, config) in grouped.keys()})

    print(f"\n{'='*80}")
    print("  FULL COMPARISON MASTER TABLE  (mean ± std)")
    print(f"{'='*80}")

    col_w = 14
    header = f"  {'Config':<28}"
    for t in tasks:
        header += f"  {t:^{col_w}}"
    header += f"  {'Avg':^8}"
    print(header)
    print(f"  {'-'*78}")

    for config in all_configs:
        row = f"  {config:<28}"
        means = []
        for task in tasks:
            scores = grouped.get((task, config), [])
            if scores:
                n = len(scores)
                mean = sum(scores) / n
                variance = sum((s - mean) ** 2 for s in scores) / max(n - 1, 1)
                std = math.sqrt(variance)
                cell = f"{mean:.3f}±{std:.3f}"
                means.append(mean)
            else:
                cell = "  n/a  "
            row += f"  {cell:^{col_w}}"
        if means:
            avg = sum(means) / len(means)
            row += f"  {avg:.3f}"
        print(row)


# ── Experiment 4: Grid sweep (T × alpha) table ──────────────────────────────

def build_grid_sweep_table():
    data = _load_json(
        os.path.join(RESULTS_BASE, "grid_sweep", "grid_sweep_results.json")
    )
    if data is None:
        return

    rows = []
    for res in data.values():
        task = res["task"]
        metric_name = TASKS[task]["metric"]
        rows.append({
            "task":        task,
            "config":      res.get("config_name", ""),
            "temperature": res.get("grid_temperature", res.get("temperature", "")),
            "alpha":       res.get("grid_alpha", res.get("alpha", "")),
            "metric":      metric_name,
            "value":       round(res.get(metric_name, float("nan")), 6),
        })

    rows.sort(key=lambda r: (r["task"], r["config"],
                              float(r["temperature"]), float(r["alpha"])))

    _write_csv(
        os.path.join(TABLES_DIR, "grid_sweep.csv"),
        fieldnames=["task", "config", "temperature", "alpha", "metric", "value"],
        rows=rows,
    )

    _print_grid_pivot(data)


def _print_grid_pivot(data):
    """Print T × alpha pivot tables per (config, task)."""
    tasks = list(TASKS.keys())

    configs = sorted({v.get("config_name", "") for v in data.values()})
    temperatures = sorted({v.get("grid_temperature", v.get("temperature"))
                           for v in data.values()})
    alphas = sorted({v.get("grid_alpha", v.get("alpha"))
                     for v in data.values()})

    # Index results for fast lookup
    lookup = {}
    for res in data.values():
        task = res["task"]
        cfg = res.get("config_name", "")
        t = res.get("grid_temperature", res.get("temperature"))
        a = res.get("grid_alpha", res.get("alpha"))
        metric_name = TASKS[task]["metric"]
        lookup[(task, cfg, t, a)] = res.get(metric_name)

    print(f"\n{'='*60}")
    print("  GRID SWEEP: T × alpha PIVOT TABLES")
    print(f"{'='*60}")

    for cfg in configs:
        for task in tasks:
            metric_name = TASKS[task]["metric"]
            print(f"\n  {cfg}  /  {task}  [{metric_name}]")
            col_label = "T \\ alpha"
            header = f"  {col_label:<12}"
            for a in alphas:
                header += f"  {a:^10}"
            print(header)
            print(f"  {'-'* (12 + 12 * len(alphas))}")

            best_val, best_t, best_a = -1, None, None
            for t in temperatures:
                row = f"  T={t:<9}"
                for a in alphas:
                    val = lookup.get((task, cfg, t, a))
                    if val is not None:
                        row += f"  {val*100:>9.2f}%"
                        if val > best_val:
                            best_val, best_t, best_a = val, t, a
                    else:
                        row += f"  {'n/a':^10}"
                print(row)

            if best_t is not None:
                print(f"  >> Best: T={best_t}, alpha={best_a}  "
                      f"-> {best_val*100:.2f}%")


# ── Entry point ───────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Build result tables from sweep experiments")
    parser.add_argument(
        "--experiments", nargs="+", type=int, default=[1, 2, 3, 4],
        choices=[1, 2, 3, 4],
        help="Which experiments to build tables for (default: 1 2 3 4)",
    )
    args = parser.parse_args()

    os.makedirs(TABLES_DIR, exist_ok=True)

    if 1 in args.experiments:
        print("\n-- Experiment 1: Temperature sweep --")
        build_temperature_table()

    if 2 in args.experiments:
        print("\n-- Experiment 2: Alpha sweep --")
        build_alpha_table()

    if 3 in args.experiments:
        print("\n-- Experiment 3: Full comparison --")
        build_full_comparison_tables()

    if 4 in args.experiments:
        print("\n-- Experiment 4: Grid sweep (T × alpha) --")
        build_grid_sweep_table()

    print(f"\n  All tables written to {TABLES_DIR}/")


if __name__ == "__main__":
    main()

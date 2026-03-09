# experiments/analysis/generate_plots.py
"""
Generate figures for all three experiments.

Reads CSV tables from experiments/results/tables/ and produces:
  experiments/results/figures/temperature_vs_accuracy.png
  experiments/results/figures/alpha_vs_accuracy.png
  experiments/results/figures/strategy_comparison.png
  experiments/results/figures/teacher_agreement_heatmap.png  (if agreement data available)
  experiments/results/figures/gap_analysis.png

Usage:
    python experiments/analysis/generate_plots.py
    python experiments/analysis/generate_plots.py --experiments 1 2
    python experiments/analysis/generate_plots.py --experiments 3
"""

import os
import sys
import csv
import json
import argparse
import math
from collections import defaultdict

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, _PROJECT_ROOT)
os.chdir(_PROJECT_ROOT)

try:
    import matplotlib
    matplotlib.use("Agg")  # non-interactive backend
    import matplotlib.pyplot as plt
    import matplotlib.ticker as mticker
    _MPL_AVAILABLE = True
except ImportError:
    _MPL_AVAILABLE = False
    print("[WARN] matplotlib not found. Install with: pip install matplotlib")

from configs.config import TASKS

TABLES_DIR = "experiments/results/tables"
FIGURES_DIR = "experiments/results/figures"

# Consistent colour / marker assignments
PALETTE = {
    "single_deberta":      "#2196F3",   # blue
    "multi_average":       "#FF5722",   # deep orange
    "single_bert-large":   "#9C27B0",   # purple
    "single_roberta-large":"#009688",   # teal
    "single_deberta-base": "#2196F3",   # blue
    "multi_weighted":      "#FF9800",   # orange
    "multi_best_per_sample":"#4CAF50",  # green
    "multi_learned":       "#F44336",   # red
}
MARKERS = {
    "single_deberta":      "o",
    "multi_average":       "s",
    "single_bert-large":   "^",
    "single_roberta-large":"D",
    "single_deberta-base": "o",
    "multi_weighted":      "s",
    "multi_best_per_sample":"P",
    "multi_learned":       "*",
}
DEFAULT_COLOR  = "#607D8B"
DEFAULT_MARKER = "o"


# ── CSV helpers ───────────────────────────────────────────────────────────────

def _read_csv(path):
    if not os.path.exists(path):
        print(f"  [SKIP] Table not found: {path}")
        return []
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def _save_fig(fig, filename):
    os.makedirs(FIGURES_DIR, exist_ok=True)
    path = os.path.join(FIGURES_DIR, filename)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {path}")


# ── Experiment 1: Temperature vs. accuracy ────────────────────────────────────

def plot_temperature_sweep():
    rows = _read_csv(os.path.join(TABLES_DIR, "temperature_sweep.csv"))
    if not rows:
        return

    tasks = list(TASKS.keys())
    configs = sorted({r["config"] for r in rows})

    fig, axes = plt.subplots(1, len(tasks), figsize=(4.5 * len(tasks), 4.5),
                             sharey=False)
    if len(tasks) == 1:
        axes = [axes]

    for ax, task in zip(axes, tasks):
        task_rows = [r for r in rows if r["task"] == task]
        for config in configs:
            cfg_rows = sorted(
                [r for r in task_rows if r["config"] == config],
                key=lambda r: float(r["temperature"])
            )
            if not cfg_rows:
                continue
            temps = [float(r["temperature"]) for r in cfg_rows]
            vals  = [float(r["value"])       for r in cfg_rows]
            color  = PALETTE.get(config, DEFAULT_COLOR)
            marker = MARKERS.get(config, DEFAULT_MARKER)
            label  = config.replace("_", " ")
            ax.plot(temps, vals, color=color, marker=marker,
                    linewidth=2, markersize=7, label=label)

        metric_name = TASKS[task]["metric"]
        ax.set_title(task.upper(), fontsize=13, fontweight="bold")
        ax.set_xlabel("Temperature (T)", fontsize=11)
        ax.set_ylabel(metric_name.capitalize(), fontsize=11)
        ax.set_xticks([float(r["temperature"]) for r in task_rows
                       if r["config"] == configs[0]])
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.legend(fontsize=9)

    fig.suptitle(
        "Experiment 1: Temperature vs. Accuracy\n"
        "(DeBERTa single-teacher vs. multi-teacher average, alpha=0.5)",
        fontsize=13, fontweight="bold", y=1.02
    )
    fig.tight_layout()
    _save_fig(fig, "temperature_vs_accuracy.png")


# ── Experiment 2: Alpha vs. accuracy ─────────────────────────────────────────

def plot_alpha_sweep():
    rows = _read_csv(os.path.join(TABLES_DIR, "alpha_sweep.csv"))
    if not rows:
        return

    tasks = list(TASKS.keys())
    configs = sorted({r["config"] for r in rows})

    fig, axes = plt.subplots(1, len(tasks), figsize=(4.5 * len(tasks), 4.5),
                             sharey=False)
    if len(tasks) == 1:
        axes = [axes]

    for ax, task in zip(axes, tasks):
        task_rows = [r for r in rows if r["task"] == task]
        for config in configs:
            cfg_rows = sorted(
                [r for r in task_rows if r["config"] == config],
                key=lambda r: float(r["alpha"])
            )
            if not cfg_rows:
                continue
            alphas = [float(r["alpha"]) for r in cfg_rows]
            vals   = [float(r["value"]) for r in cfg_rows]
            color  = PALETTE.get(config, DEFAULT_COLOR)
            marker = MARKERS.get(config, DEFAULT_MARKER)
            label  = config.replace("_", " ")
            ax.plot(alphas, vals, color=color, marker=marker,
                    linewidth=2, markersize=7, label=label)

        metric_name = TASKS[task]["metric"]
        ax.set_title(task.upper(), fontsize=13, fontweight="bold")
        ax.set_xlabel("Alpha (distillation weight)", fontsize=11)
        ax.set_ylabel(metric_name.capitalize(), fontsize=11)
        ax.set_xticks([float(r["alpha"]) for r in task_rows
                       if r["config"] == configs[0]])
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.legend(fontsize=9)

    fig.suptitle(
        "Experiment 2: Alpha vs. Accuracy\n"
        "(DeBERTa single-teacher vs. multi-teacher average)",
        fontsize=13, fontweight="bold", y=1.02
    )
    fig.tight_layout()
    _save_fig(fig, "alpha_vs_accuracy.png")


# ── Experiment 3: Strategy comparison bar chart ───────────────────────────────

def plot_strategy_comparison():
    rows = _read_csv(os.path.join(TABLES_DIR, "full_comparison_summary.csv"))
    if not rows:
        return

    tasks = list(TASKS.keys())

    # Build {config: {task: (mean, std)}}
    data = defaultdict(dict)
    for r in rows:
        task   = r["task"]
        config = r["config"]
        mean   = float(r["mean"])
        std    = float(r["std"])
        data[config][task] = (mean, std)

    configs = sorted(data.keys())
    n_configs = len(configs)
    n_tasks   = len(tasks)

    fig, axes = plt.subplots(1, n_tasks, figsize=(4.5 * n_tasks, 5.5), sharey=False)
    if n_tasks == 1:
        axes = [axes]

    x = list(range(n_configs))

    for ax, task in zip(axes, tasks):
        means  = [data[c].get(task, (float("nan"), 0))[0] for c in configs]
        stds   = [data[c].get(task, (0, 0))[1]            for c in configs]
        colors = [PALETTE.get(c, DEFAULT_COLOR)            for c in configs]

        bars = ax.bar(x, means, color=colors, alpha=0.85,
                      edgecolor="white", linewidth=0.8)
        ax.errorbar(x, means, yerr=stds, fmt="none",
                    color="#212121", capsize=4, linewidth=1.5)

        # Value labels on top of bars
        for bar, mean, std in zip(bars, means, stds):
            if not math.isnan(mean):
                ax.text(bar.get_x() + bar.get_width() / 2,
                        mean + std + 0.002,
                        f"{mean:.3f}",
                        ha="center", va="bottom", fontsize=7.5, fontweight="bold")

        metric_name = TASKS[task]["metric"]
        ax.set_title(task.upper(), fontsize=13, fontweight="bold")
        ax.set_ylabel(metric_name.capitalize(), fontsize=11)
        ax.set_xticks(x)
        ax.set_xticklabels(
            [c.replace("_", "\n") for c in configs],
            fontsize=7.5, rotation=0
        )
        ax.grid(True, axis="y", linestyle="--", alpha=0.4)

        # Set y-axis to start just below the minimum for readability
        valid_means = [m for m in means if not math.isnan(m)]
        if valid_means:
            y_min = min(valid_means) - 0.05
            y_max = max(m + s for m, s in zip(means, stds)
                        if not math.isnan(m)) + 0.04
            ax.set_ylim(max(0.0, y_min), min(1.0, y_max))

    fig.suptitle(
        "Experiment 3: Full Strategy Comparison (mean ± std, 3 seeds)\n"
        "at optimal temperature and alpha",
        fontsize=13, fontweight="bold", y=1.02
    )
    fig.tight_layout()
    _save_fig(fig, "strategy_comparison.png")


# ── Gap analysis (distillation gain over baseline) ────────────────────────────

def plot_gap_analysis():
    """
    Bar chart showing the improvement of each configuration over the
    no-distillation baseline, using mean scores from Experiment 3.

    Requires student/checkpoints/baseline/{task}/eval_results.json.
    """
    rows = _read_csv(os.path.join(TABLES_DIR, "full_comparison_summary.csv"))
    if not rows:
        return

    tasks = list(TASKS.keys())

    # Load baseline scores
    baseline = {}
    for task in tasks:
        path = f"student/checkpoints/baseline/{task}/eval_results.json"
        if not os.path.exists(path):
            continue
        with open(path) as f:
            res = json.load(f)
        metric_name = TASKS[task]["metric"]
        key = f"eval_{metric_name}"
        score = res.get(key, res.get(metric_name))
        if score is not None:
            baseline[task] = score

    if not baseline:
        print("  [SKIP] gap_analysis.png: no baseline checkpoints found.")
        return

    # Build means from summary rows
    means = defaultdict(dict)
    for r in rows:
        means[r["config"]][r["task"]] = float(r["mean"])

    configs = sorted(means.keys())
    n_tasks = len(tasks)
    fig, axes = plt.subplots(1, n_tasks, figsize=(4.5 * n_tasks, 4.5), sharey=False)
    if n_tasks == 1:
        axes = [axes]

    for ax, task in zip(axes, tasks):
        if task not in baseline:
            ax.set_title(task.upper())
            ax.text(0.5, 0.5, "baseline\nnot found",
                    ha="center", va="center", transform=ax.transAxes, fontsize=11)
            continue

        base_score = baseline[task]
        gains  = [means[c].get(task, float("nan")) - base_score for c in configs]
        colors = [
            PALETTE.get(c, DEFAULT_COLOR) if not math.isnan(g) else "#BDBDBD"
            for c, g in zip(configs, gains)
        ]

        x = list(range(len(configs)))
        bars = ax.bar(x, gains, color=colors, alpha=0.85,
                      edgecolor="white", linewidth=0.8)
        ax.axhline(0, color="#212121", linewidth=1.2, linestyle="-")

        for bar, gain in zip(bars, gains):
            if not math.isnan(gain):
                va = "bottom" if gain >= 0 else "top"
                offset = 0.001 if gain >= 0 else -0.001
                ax.text(bar.get_x() + bar.get_width() / 2,
                        gain + offset,
                        f"{gain:+.3f}",
                        ha="center", va=va, fontsize=8, fontweight="bold")

        metric_name = TASKS[task]["metric"]
        ax.set_title(task.upper(), fontsize=13, fontweight="bold")
        ax.set_ylabel(f"Δ {metric_name} vs. baseline", fontsize=11)
        ax.set_xticks(x)
        ax.set_xticklabels(
            [c.replace("_", "\n") for c in configs],
            fontsize=7.5
        )
        ax.grid(True, axis="y", linestyle="--", alpha=0.4)

    fig.suptitle(
        "Gap Analysis: Improvement over No-Distillation Baseline\n"
        "(Experiment 3 means at optimal hyperparameters)",
        fontsize=13, fontweight="bold", y=1.02
    )
    fig.tight_layout()
    _save_fig(fig, "gap_analysis.png")


# ── Experiment 4: Grid sweep heatmaps + line plots ────────────────────────────

def _load_grid_sweep():
    """Load and index grid sweep results. Returns (lookup, configs, temps, alphas)."""
    path = os.path.join("experiments", "results", "grid_sweep",
                        "grid_sweep_results.json")
    if not os.path.exists(path):
        print(f"  [SKIP] {path} not found")
        return None, [], [], []
    with open(path) as f:
        data = json.load(f)

    lookup = {}
    configs_set, temps_set, alphas_set = set(), set(), set()
    for res in data.values():
        task = res["task"]
        cfg = res.get("config_name", "")
        t = res.get("grid_temperature", res.get("temperature"))
        a = res.get("grid_alpha", res.get("alpha"))
        metric_name = TASKS[task]["metric"]
        lookup[(task, cfg, t, a)] = res.get(metric_name)
        configs_set.add(cfg)
        temps_set.add(t)
        alphas_set.add(a)

    return lookup, sorted(configs_set), sorted(temps_set), sorted(alphas_set)


def plot_grid_heatmaps():
    """
    T × alpha heatmap per (config, task).
    Layout: rows = configs, columns = tasks.
    """
    lookup, configs, temps, alphas = _load_grid_sweep()
    if lookup is None:
        return

    tasks = list(TASKS.keys())
    n_rows, n_cols = len(configs), len(tasks)

    fig, axes = plt.subplots(n_rows, n_cols,
                             figsize=(4.2 * n_cols, 3.5 * n_rows),
                             squeeze=False)

    for r_idx, cfg in enumerate(configs):
        for c_idx, task in enumerate(tasks):
            ax = axes[r_idx][c_idx]
            metric_name = TASKS[task]["metric"]

            grid = []
            annot = []
            for t in temps:
                row_vals, row_ann = [], []
                for a in alphas:
                    val = lookup.get((task, cfg, t, a))
                    if val is not None:
                        row_vals.append(val * 100)
                        row_ann.append(f"{val*100:.1f}")
                    else:
                        row_vals.append(float("nan"))
                        row_ann.append("")
                grid.append(row_vals)
                annot.append(row_ann)

            import numpy as np
            grid_arr = np.array(grid)

            valid = grid_arr[~np.isnan(grid_arr)]
            if len(valid) == 0:
                ax.text(0.5, 0.5, "no data", ha="center", va="center",
                        transform=ax.transAxes)
                continue

            vmin = valid.min() - 0.3
            vmax = valid.max() + 0.3

            im = ax.imshow(grid_arr, aspect="auto", cmap="YlGn",
                           vmin=vmin, vmax=vmax)

            for i in range(len(temps)):
                for j in range(len(alphas)):
                    text = annot[i][j]
                    if text:
                        ax.text(j, i, text, ha="center", va="center",
                                fontsize=9, fontweight="bold")

            ax.set_xticks(range(len(alphas)))
            ax.set_xticklabels([f"{a}" for a in alphas], fontsize=9)
            ax.set_yticks(range(len(temps)))
            ax.set_yticklabels([f"T={t}" for t in temps], fontsize=9)

            title = f"{task.upper()}"
            if r_idx == 0:
                ax.set_title(title, fontsize=12, fontweight="bold")
            if c_idx == 0:
                ax.set_ylabel(cfg.replace("_", " "), fontsize=11,
                              fontweight="bold")
            if r_idx == n_rows - 1:
                ax.set_xlabel("alpha", fontsize=10)

            fig.colorbar(im, ax=ax, shrink=0.8, pad=0.04,
                         format=lambda x, _: f"{x:.1f}%")

    fig.suptitle("Grid Sweep: Temperature × Alpha Heatmaps\n"
                 "(cell values = metric %)",
                 fontsize=14, fontweight="bold", y=1.02)
    fig.tight_layout()
    _save_fig(fig, "grid_sweep_heatmaps.png")


def plot_grid_temperature_lines():
    """
    Line plot: T on x-axis, metric on y-axis, one line per alpha value.
    One subplot per task, faceted by config.
    """
    lookup, configs, temps, alphas = _load_grid_sweep()
    if lookup is None:
        return

    tasks = list(TASKS.keys())
    n_rows, n_cols = len(configs), len(tasks)

    fig, axes = plt.subplots(n_rows, n_cols,
                             figsize=(4.5 * n_cols, 4 * n_rows),
                             squeeze=False)

    alpha_colors = ["#2196F3", "#FF5722", "#4CAF50", "#9C27B0", "#FF9800"]

    for r_idx, cfg in enumerate(configs):
        for c_idx, task in enumerate(tasks):
            ax = axes[r_idx][c_idx]
            metric_name = TASKS[task]["metric"]

            for a_idx, a in enumerate(alphas):
                vals = []
                valid_temps = []
                for t in temps:
                    v = lookup.get((task, cfg, t, a))
                    if v is not None:
                        vals.append(v * 100)
                        valid_temps.append(t)

                if vals:
                    color = alpha_colors[a_idx % len(alpha_colors)]
                    ax.plot(valid_temps, vals, marker="o", color=color,
                            linewidth=2, markersize=6, label=f"α={a}")

            ax.set_xticks(temps)
            ax.grid(True, linestyle="--", alpha=0.4)

            if r_idx == 0:
                ax.set_title(task.upper(), fontsize=12, fontweight="bold")
            if c_idx == 0:
                ax.set_ylabel(f"{cfg.replace('_', ' ')}\n{metric_name} (%)",
                              fontsize=10, fontweight="bold")
            if r_idx == n_rows - 1:
                ax.set_xlabel("Temperature (T)", fontsize=10)
            if r_idx == 0 and c_idx == n_cols - 1:
                ax.legend(fontsize=8, loc="best")

    fig.suptitle("Grid Sweep: Temperature Sensitivity\n"
                 "(each line = a different alpha)",
                 fontsize=14, fontweight="bold", y=1.02)
    fig.tight_layout()
    _save_fig(fig, "grid_sweep_temperature.png")


def plot_grid_alpha_lines():
    """
    Line plot: alpha on x-axis, metric on y-axis, one line per T.
    One subplot per task, faceted by config.
    """
    lookup, configs, temps, alphas = _load_grid_sweep()
    if lookup is None:
        return

    tasks = list(TASKS.keys())
    n_rows, n_cols = len(configs), len(tasks)

    fig, axes = plt.subplots(n_rows, n_cols,
                             figsize=(4.5 * n_cols, 4 * n_rows),
                             squeeze=False)

    temp_colors = ["#2196F3", "#FF5722", "#4CAF50", "#9C27B0", "#FF9800"]

    for r_idx, cfg in enumerate(configs):
        for c_idx, task in enumerate(tasks):
            ax = axes[r_idx][c_idx]
            metric_name = TASKS[task]["metric"]

            for t_idx, t in enumerate(temps):
                vals = []
                valid_alphas = []
                for a in alphas:
                    v = lookup.get((task, cfg, t, a))
                    if v is not None:
                        vals.append(v * 100)
                        valid_alphas.append(a)

                if vals:
                    color = temp_colors[t_idx % len(temp_colors)]
                    ax.plot(valid_alphas, vals, marker="s", color=color,
                            linewidth=2, markersize=6, label=f"T={t}")

            ax.set_xticks(alphas)
            ax.grid(True, linestyle="--", alpha=0.4)

            if r_idx == 0:
                ax.set_title(task.upper(), fontsize=12, fontweight="bold")
            if c_idx == 0:
                ax.set_ylabel(f"{cfg.replace('_', ' ')}\n{metric_name} (%)",
                              fontsize=10, fontweight="bold")
            if r_idx == n_rows - 1:
                ax.set_xlabel("Alpha (distillation weight)", fontsize=10)
            if r_idx == 0 and c_idx == n_cols - 1:
                ax.legend(fontsize=8, loc="best")

    fig.suptitle("Grid Sweep: Alpha Sensitivity\n"
                 "(each line = a different temperature)",
                 fontsize=14, fontweight="bold", y=1.02)
    fig.tight_layout()
    _save_fig(fig, "grid_sweep_alpha.png")


# ── Entry point ───────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Generate figures for all experiments"
    )
    parser.add_argument(
        "--experiments", nargs="+", type=int, default=[1, 2, 3, 4],
        choices=[1, 2, 3, 4],
        help="Which experiments to plot (default: 1 2 3 4)",
    )
    args = parser.parse_args()

    if not _MPL_AVAILABLE:
        print("ERROR: matplotlib is required. Install with: pip install matplotlib")
        sys.exit(1)

    os.makedirs(FIGURES_DIR, exist_ok=True)

    if 1 in args.experiments:
        print("\n-- Experiment 1: temperature_vs_accuracy.png --")
        plot_temperature_sweep()

    if 2 in args.experiments:
        print("\n-- Experiment 2: alpha_vs_accuracy.png --")
        plot_alpha_sweep()

    if 3 in args.experiments:
        print("\n-- Experiment 3: strategy_comparison.png --")
        plot_strategy_comparison()
        print("\n-- Experiment 3: gap_analysis.png --")
        plot_gap_analysis()

    if 4 in args.experiments:
        print("\n-- Experiment 4: grid_sweep_heatmaps.png --")
        plot_grid_heatmaps()
        print("\n-- Experiment 4: grid_sweep_temperature.png --")
        plot_grid_temperature_lines()
        print("\n-- Experiment 4: grid_sweep_alpha.png --")
        plot_grid_alpha_lines()

    print(f"\n  All figures written to {FIGURES_DIR}/")


if __name__ == "__main__":
    main()

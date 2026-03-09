# analysis/visualizations.py
"""
Step 4.6 — Visualisations.

All figures are saved to the results/ directory as PNG files.
  1. Gap analysis bar chart   — how much each strategy closes the
                                 teacher-student gap per task
  2. Agreement breakdown      — student accuracy by agreement region
  3. Strategy ranking heatmap — which strategy wins on which task
"""

import os
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

from configs.config import TASKS
from analysis.utils import TASK_LIST, MULTI_STRATEGIES

RESULTS_DIR = "results"
COLORS = ["#4C72B0", "#55A868", "#C44E52", "#8172B2"]


def _ensure_dir():
    os.makedirs(RESULTS_DIR, exist_ok=True)


# ──────────────────────────────────────────────────────────────
# 1. Gap analysis
# ──────────────────────────────────────────────────────────────

def plot_gap_analysis(df, save_path=None):
    """
    Per-task grouped bar chart showing each multi-teacher strategy's
    score, with the best-teacher and baseline lines as reference.
    """
    _ensure_dir()
    if save_path is None:
        save_path = os.path.join(RESULTS_DIR, "gap_analysis.png")

    fig, axes = plt.subplots(1, len(TASK_LIST), figsize=(4.5 * len(TASK_LIST), 5),
                             sharey=False)
    if len(TASK_LIST) == 1:
        axes = [axes]

    for idx, task in enumerate(TASK_LIST):
        ax = axes[idx]
        best_teacher = df[df["Type"] == "teacher"][task].max()
        baseline = df[df["Method"] == "Student: no distillation"][task].values[0]

        strat_rows = df[df["Type"] == "multi_teacher"]
        names = [m.replace("Multi: ", "") for m in strat_rows["Method"]]
        values = strat_rows[task].values * 100

        bars = ax.bar(names, values, color=COLORS[:len(names)], width=0.6)

        ax.axhline(y=best_teacher * 100, color="green", linestyle="--",
                   linewidth=1.5, label="Best teacher")
        ax.axhline(y=baseline * 100, color="red", linestyle="--",
                   linewidth=1.5, label="No distillation")

        # Add single-teacher best as reference
        single_rows = df[df["Type"] == "single_teacher"]
        if not single_rows.empty:
            best_single = single_rows[task].max()
            ax.axhline(y=best_single * 100, color="orange", linestyle=":",
                       linewidth=1.5, label="Best single-teacher")

        low = baseline * 100 - 1.5
        high = best_teacher * 100 + 1.5
        ax.set_ylim(low, high)

        metric = TASKS[task]["metric"]
        ax.set_title(f"{task.upper()} ({metric})", fontsize=12, fontweight="bold")
        ax.set_ylabel(f"{metric} (%)" if idx == 0 else "")
        ax.tick_params(axis="x", rotation=35, labelsize=9)

        for bar, val in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.15,
                    f"{val:.1f}", ha="center", va="bottom", fontsize=8)

        if idx == 0:
            ax.legend(fontsize=7, loc="lower left")

    fig.suptitle("How Much of the Teacher–Student Gap Does Each Strategy Close?",
                 fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {save_path}")


# ──────────────────────────────────────────────────────────────
# 2. Agreement breakdown
# ──────────────────────────────────────────────────────────────

def plot_agreement_breakdown(agreement_results, save_path=None):
    """
    Grouped bar chart: for each task, show student accuracy in each
    agreement region for the best multi-teacher and best single-teacher.
    """
    _ensure_dir()
    if save_path is None:
        save_path = os.path.join(RESULTS_DIR, "agreement_breakdown.png")

    regions = ["all_agree", "partial", "full_disagree"]
    region_labels = ["All agree", "Partial disagree", "Full disagree"]

    tasks_with_data = [t for t in TASK_LIST if t in agreement_results]
    if not tasks_with_data:
        print("  [SKIP] No agreement data to plot")
        return

    fig, axes = plt.subplots(1, len(tasks_with_data),
                             figsize=(5 * len(tasks_with_data), 5),
                             sharey=True)
    if len(tasks_with_data) == 1:
        axes = [axes]

    for idx, task in enumerate(tasks_with_data):
        ax = axes[idx]
        strats = agreement_results[task]

        # Pick best single and best multi by all_agree accuracy as proxy
        best_single_label = None
        best_multi_label = None
        best_single_score = -1
        best_multi_score = -1

        for label, regions_data in strats.items():
            aa = regions_data.get("all_agree", {}).get("accuracy")
            if aa is None:
                continue
            if label.startswith("Single:") and aa > best_single_score:
                best_single_score = aa
                best_single_label = label
            elif label.startswith("Multi:") and aa > best_multi_score:
                best_multi_score = aa
                best_multi_label = label

        groups_to_plot = {}
        if "Baseline (no distill)" in strats:
            groups_to_plot["Baseline"] = strats["Baseline (no distill)"]
        if best_single_label:
            groups_to_plot[best_single_label] = strats[best_single_label]
        if best_multi_label:
            groups_to_plot[best_multi_label] = strats[best_multi_label]

        x = np.arange(len(regions))
        width = 0.25
        group_colors = ["#999999", "#E8A838", "#4C72B0"]

        for g_idx, (g_label, g_data) in enumerate(groups_to_plot.items()):
            accs = []
            for r in regions:
                a = g_data.get(r, {}).get("accuracy")
                accs.append(a * 100 if a is not None else 0)
            offset = (g_idx - len(groups_to_plot) / 2 + 0.5) * width
            bars = ax.bar(x + offset, accs, width,
                          label=g_label, color=group_colors[g_idx % 3])

        ax.set_xticks(x)
        ax.set_xticklabels(region_labels, fontsize=9)
        ax.set_title(task.upper(), fontsize=12, fontweight="bold")
        if idx == 0:
            ax.set_ylabel("Accuracy (%)")
            ax.legend(fontsize=7, loc="lower left")

    fig.suptitle("Student Accuracy by Teacher Agreement Region",
                 fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {save_path}")


# ──────────────────────────────────────────────────────────────
# 3. Strategy ranking heatmap
# ──────────────────────────────────────────────────────────────

def plot_strategy_ranking(df, save_path=None):
    """
    Heatmap where rows = multi-teacher strategies, columns = tasks,
    cells = rank (1 = best).
    """
    _ensure_dir()
    if save_path is None:
        save_path = os.path.join(RESULTS_DIR, "ranking_heatmap.png")

    strat_rows = df[df["Type"] == "multi_teacher"].copy()
    strat_rows = strat_rows.set_index("Method")

    available_tasks = [t for t in TASK_LIST if t in strat_rows.columns]
    ranks = strat_rows[available_tasks].rank(ascending=False, axis=0)
    ranks.index = [m.replace("Multi: ", "") for m in ranks.index]

    fig, ax = plt.subplots(figsize=(max(6, 2 * len(available_tasks)),
                                    max(3, 0.8 * len(ranks))))
    sns.heatmap(ranks, annot=True, fmt=".0f", cmap="RdYlGn_r",
                vmin=1, vmax=len(ranks), ax=ax,
                linewidths=0.5, linecolor="white",
                cbar_kws={"label": "Rank (1 = best)"})
    ax.set_title("Strategy Rankings by Task", fontsize=13, fontweight="bold")
    ax.set_ylabel("")
    ax.set_xticklabels([t.upper() for t in available_tasks])

    plt.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {save_path}")


# ──────────────────────────────────────────────────────────────
# 4. Failure category comparison
# ──────────────────────────────────────────────────────────────

def plot_failure_categories(failure_results, save_path=None):
    """
    Stacked horizontal bar chart showing how each strategy's errors
    break down into the three failure categories, per task.
    """
    _ensure_dir()
    if save_path is None:
        save_path = os.path.join(RESULTS_DIR, "failure_categories.png")

    tasks_with_data = [t for t in TASK_LIST if t in failure_results]
    if not tasks_with_data:
        print("  [SKIP] No failure data to plot")
        return

    fig, axes = plt.subplots(1, len(tasks_with_data),
                             figsize=(6 * len(tasks_with_data), 4),
                             sharey=True)
    if len(tasks_with_data) == 1:
        axes = [axes]

    for idx, task in enumerate(tasks_with_data):
        ax = axes[idx]
        strategies = failure_results[task]

        labels_list = []
        cat1_pcts, cat2_pcts, cat3_pcts = [], [], []
        for label, cats in strategies.items():
            t = cats["total_errors"]
            if t == 0:
                continue
            labels_list.append(label)
            cat1_pcts.append(cats["all_teachers_wrong"] / t * 100)
            cat2_pcts.append(cats["teacher_right_student_wrong"] / t * 100)
            remainder = max(0, 100 - cat1_pcts[-1] - cat2_pcts[-1])
            cat3_pcts.append(remainder)

        if not labels_list:
            continue

        y = np.arange(len(labels_list))
        ax.barh(y, cat1_pcts, color="#C44E52", label="All teachers wrong")
        ax.barh(y, cat2_pcts, left=cat1_pcts, color="#4C72B0",
                label="≥1 teacher right")
        left2 = [a + b for a, b in zip(cat1_pcts, cat2_pcts)]
        ax.barh(y, cat3_pcts, left=left2, color="#55A868",
                label="Other/overlap")

        ax.set_yticks(y)
        ax.set_yticklabels(labels_list, fontsize=8)
        ax.set_xlabel("% of errors")
        ax.set_title(task.upper(), fontsize=12, fontweight="bold")
        if idx == 0:
            ax.legend(fontsize=7, loc="lower right")

    fig.suptitle("Error Category Breakdown by Strategy",
                 fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {save_path}")


def generate_all_plots(df, agreement_results=None, failure_results=None):
    """Convenience: generate all available plots."""
    _ensure_dir()
    print(f"\n{'='*60}")
    print("  GENERATING VISUALISATIONS -> results/")
    print(f"{'='*60}")

    plot_gap_analysis(df)
    plot_strategy_ranking(df)

    if agreement_results:
        plot_agreement_breakdown(agreement_results)
    if failure_results:
        plot_failure_categories(failure_results)

    print("  Done.\n")

"""Generate Publication-Quality Plots for the Technical Report (Sections 12–15).

Reads `results/history_*.csv` and `results/evaluation_report.json` and outputs
5 PNG figures into `results/plots/`.

Usage:
    python -m training.plot_results
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from training.configs import EXPERIMENTS

ROOT_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT_DIR / "results"
PLOTS_DIR = RESULTS_DIR / "plots"

COLORS = {
    "random_agent": "#64748b",
    "baseline_ppo_sparse": "#ef4444",
    "e1_ppo_shaped": "#f97316",
    "e2_sac_shaped": "#3b82f6",
    "e3_sac_curriculum": "#10b981",
    "e4_sac_large_net": "#8b5cf6",
    "e5_sac_best": "#06b6d4",
}


def _short_label(model_id: str) -> str:
    mapping = {
        "random_agent": "Random",
        "baseline_ppo_sparse": "Base: PPO\n(Sparse)",
        "e1_ppo_shaped": "E1: PPO\n(Dense)",
        "e2_sac_shaped": "E2: SAC\n(64x64)",
        "e3_sac_curriculum": "E3: SAC\n(Curriculum)",
        "e4_sac_large_net": "E4: SAC\n(256x256)",
        "e5_sac_best": "E5: SAC\n(Tuned 120k)",
    }
    return mapping.get(model_id, model_id)


def plot_training_curves() -> None:
    """Plot 1: Validation Hit Rate (%) & Mean Reward vs Timesteps."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5), dpi=200)

    plotted_any = False
    for name in EXPERIMENTS:
        csv_path = RESULTS_DIR / f"history_{name}.csv"
        if not csv_path.exists():
            continue
        df = pd.read_csv(csv_path)
        color = COLORS.get(name, None)
        label = EXPERIMENTS[name].display_name
        ax1.plot(df["timestep"] / 1000.0, df["val_success_rate"], marker="o", markersize=3.5, linewidth=2, label=label, color=color)
        ax2.plot(df["timestep"] / 1000.0, df["val_mean_reward"], marker="o", markersize=3.5, linewidth=2, label=label, color=color)
        plotted_any = True

    if not plotted_any:
        plt.close(fig)
        print("[SKIP] No history_*.csv files found for Plot 1.")
        return

    ax1.set_title("Validation Hit Rate vs Training Timesteps", fontweight="bold")
    ax1.set_xlabel("Timesteps (thousands)")
    ax1.set_ylabel("Validation Hit Rate (%)")
    ax1.set_ylim(-2, 102)
    ax1.grid(True, linestyle="--", alpha=0.35)

    ax2.set_title("Validation Mean Reward vs Training Timesteps", fontweight="bold")
    ax2.set_xlabel("Timesteps (thousands)")
    ax2.set_ylabel("Mean Episode Reward (Dense Metric)")
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.legend(loc="lower right", fontsize=8.5, frameon=True)

    fig.suptitle("Training Progression on Fixed Validation Set (200 Levels)", fontsize=13, fontweight="bold")
    fig.tight_layout()
    out = PLOTS_DIR / "01_training_curves.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"[OK] Saved {out}")


def plot_test_comparison(report: dict) -> None:
    """Plot 2: Test Set Performance by Difficulty + OOD Stress Test."""
    models = report["models"]
    labels = [_short_label(m["model_id"]) for m in models]

    easy = [m["test"]["by_difficulty"].get("easy", 0.0) for m in models]
    medium = [m["test"]["by_difficulty"].get("medium", 0.0) for m in models]
    hard = [m["test"]["by_difficulty"].get("hard", 0.0) for m in models]
    ood = [m["ood"]["success_rate"] for m in models]

    x = np.arange(len(labels))
    w = 0.2

    fig, ax = plt.subplots(figsize=(12, 5.2), dpi=200)
    ax.bar(x - 1.5 * w, easy, w, label="Test: Easy (Flat, Calm)", color="#22c55e")
    ax.bar(x - 0.5 * w, medium, w, label="Test: Medium (Wind + Terrain)", color="#3b82f6")
    ax.bar(x + 0.5 * w, hard, w, label="Test: Hard (+1–3 Clouds)", color="#f97316")
    ax.bar(x + 1.5 * w, ood, w, label="OOD Stress Test (Extreme Wind / 4 Clouds)", color="#ef4444")

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel("Hit Rate (%)")
    ax.set_ylim(0, 108)
    ax.set_title("Model Comparison Across Test Difficulty Levels & OOD Stress Test", fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="upper left", fontsize=8.5)

    for bars in ax.containers:
        ax.bar_label(bars, fmt="%.0f", fontsize=7.5, padding=2)

    fig.tight_layout()
    out = PLOTS_DIR / "02_test_comparison_by_difficulty.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"[OK] Saved {out}")


def plot_shot_style_breakdown(report: dict) -> None:
    """Plot 3: Stacked Shot Style Breakdown (Swish vs Bank-Shot vs Cloud Trick-Shot)."""
    models = [m for m in report["models"] if m["model_id"] != "random_agent"]
    if not models:
        return

    labels = [_short_label(m["model_id"]) for m in models]
    swish = np.array([m["test"]["swish_rate"] for m in models])
    bank = np.array([m["test"]["bank_shot_rate"] for m in models])
    trick = np.array([m["test"]["cloud_trick_rate"] for m in models])

    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(10, 4.8), dpi=200)
    ax.bar(x, swish, width=0.52, label="Clean Swish", color="#10b981")
    ax.bar(x, bank, width=0.52, bottom=swish, label="Backboard / Rim Bank-Shot", color="#3b82f6")
    ax.bar(x, trick, width=0.52, bottom=swish + bank, label="Cloud Bounce Trick-Shot", color="#a855f7")

    totals = swish + bank + trick
    for xi, tot in zip(x, totals):
        ax.text(xi, tot + 1.5, f"{tot:.1f}%", ha="center", fontweight="bold", fontsize=9)

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel("Test Set Hit Rate (%)")
    ax.set_ylim(0, max(100, float(np.max(totals)) + 12))
    ax.set_title("Learned Shooting Strategy Breakdown on Test Set (500 Levels)", fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="upper left")

    fig.tight_layout()
    out = PLOTS_DIR / "03_shot_style_breakdown.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"[OK] Saved {out}")


def plot_error_analysis(report: dict) -> None:
    """Plot 4: Failure Mode Distribution for the Best Model on Test Set."""
    best_id = report["best_model_id"]
    best = next(m for m in report["models"] if m["model_id"] == best_id)
    err_dict = best["test"]["error_breakdown"]
    if not err_dict:
        return

    cats = list(err_dict.keys())[::-1]
    counts = [err_dict[c] for c in cats]

    fig, ax = plt.subplots(figsize=(9.5, 4.5), dpi=200)
    bars = ax.barh(cats, counts, color="#ef4444", alpha=0.88)
    ax.bar_label(bars, padding=4, fontsize=9, fontweight="bold")
    ax.set_xlim(0, max(counts) * 1.12)
    ax.set_xlabel("Number of Missed Shots (out of 500 Test Levels)")
    ax.set_title("Error Analysis — Failure Modes of Best Model (E5: SAC Tuned)", fontweight="bold", fontsize=11)
    ax.grid(axis="x", linestyle="--", alpha=0.35)

    fig.tight_layout()
    out = PLOTS_DIR / "04_error_analysis_best_model.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"[OK] Saved {out}")


def plot_tradeoff_accuracy_vs_cost(report: dict) -> None:
    """Plot 5: Trade-off — Test Hit Rate vs Training Time & ONNX Model Size."""
    models = [m for m in report["models"] if m["model_id"] != "random_agent"]
    if not models:
        return

    offsets = {
        "baseline_ppo_sparse": (10, -14),
        "e1_ppo_shaped": (10, 4),
        "e2_sac_shaped": (10, 4),
        "e3_sac_curriculum": (10, -10),
        "e4_sac_large_net": (22, 6),
        "e5_sac_best": (-78, -32),
    }

    fig, ax = plt.subplots(figsize=(9.5, 5), dpi=200)
    for m in models:
        t_sec = m["training_time_sec"]
        acc = m["test"]["success_rate"]
        size_kb = max(20.0, m["onnx_size_kb"])
        color = COLORS.get(m["model_id"], "#3b82f6")
        ax.scatter(t_sec, acc, s=size_kb * 3.2, color=color, alpha=0.82, edgecolors="#0f172a", linewidth=1.2)
        dx, dy = offsets.get(m["model_id"], (8, 6))
        ax.annotate(
            f"{m['model_id']}\n({acc:.1f}%, {m['onnx_size_kb']:.0f} KB)",
            (t_sec, acc),
            textcoords="offset points",
            xytext=(dx, dy),
            fontsize=8.5,
        )

    ax.set_xlim(30, 760)
    ax.set_ylim(-5, 86)
    ax.set_xlabel("Training Time (seconds)")
    ax.set_ylabel("Test Set Hit Rate (%)")
    ax.set_title("Performance vs Computational Cost Trade-Off (Bubble Size = ONNX Model Size)", fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.35)

    fig.tight_layout()
    out = PLOTS_DIR / "05_tradeoff_accuracy_vs_cost.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"[OK] Saved {out}")


def plot_training_losses() -> None:
    """Plot 6: Training Critic/Value Loss & Actor/Policy Loss vs Timesteps."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5), dpi=200)

    plotted_any = False
    for name in EXPERIMENTS:
        csv_path = RESULTS_DIR / f"history_{name}.csv"
        if not csv_path.exists():
            continue
        df = pd.read_csv(csv_path)
        color = COLORS.get(name, None)
        label = EXPERIMENTS[name].display_name
        ts = df["timestep"] / 1000.0
        if "train_critic_loss" in df.columns:
            ax1.plot(ts, df["train_critic_loss"], marker="o", markersize=3.5, linewidth=2, label=label, color=color)
        if "train_actor_loss" in df.columns:
            ax2.plot(ts, df["train_actor_loss"], marker="o", markersize=3.5, linewidth=2, label=label, color=color)
        plotted_any = True

    if not plotted_any:
        plt.close(fig)
        print("[SKIP] No history_*.csv files found for Plot 6.")
        return

    ax1.set_title("Training Critic / Value Loss vs Timesteps", fontweight="bold")
    ax1.set_xlabel("Timesteps (thousands)")
    ax1.set_ylabel("Critic / Value Loss")
    ax1.grid(True, linestyle="--", alpha=0.35)

    ax2.set_title("Training Actor / Policy Loss vs Timesteps", fontweight="bold")
    ax2.set_xlabel("Timesteps (thousands)")
    ax2.set_ylabel("Actor / Policy Gradient Loss")
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.legend(loc="center right", bbox_to_anchor=(0.99, 0.68), fontsize=8.0, frameon=True)

    fig.suptitle("Training Optimization Dynamics (Logged Actor & Critic Losses)", fontsize=13, fontweight="bold")
    fig.tight_layout()
    out = PLOTS_DIR / "06_training_losses.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"[OK] Saved {out}")


def main() -> None:
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    plot_training_curves()
    plot_training_losses()

    report_path = RESULTS_DIR / "evaluation_report.json"
    if not report_path.exists():
        print("[WARN] evaluation_report.json not found. Run `python -m training.evaluate` first!")
        return

    report = json.loads(report_path.read_text(encoding="utf-8"))
    plot_test_comparison(report)
    plot_shot_style_breakdown(report)
    plot_error_analysis(report)
    plot_tradeoff_accuracy_vs_cost(report)


if __name__ == "__main__":
    main()

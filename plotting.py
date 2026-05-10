"""Plotting utilities for DFPS evaluation: fairness curves, SPR heatmaps, throughput comparisons."""

import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd


def plot_fairness_over_time(df: pd.DataFrame, save_path: str | None = None):
    """Line plot of PFI (vruntime CoV) over epochs for each scheduler."""
    fig, ax = plt.subplots(figsize=(8, 4))
    for stype, grp in df.groupby("scheduler"):
        ax.plot(grp["epoch"], grp["pfi"], label=stype.upper(), linewidth=1.2)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Performance Fairness Index (CoV)")
    ax.set_title("Fairness Convergence: DFPS vs Baselines")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=300)
    return fig


def plot_spr_estimation_error(df: pd.DataFrame, save_path: str | None = None):
    """Line plot of mean SPR estimation error over time (DFPS only)."""
    dfps = df[df["scheduler"] == "dfps"]
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(dfps["epoch"], dfps["mean_spr_error"], label="Mean SPR Error", color="tab:red")
    ax.fill_between(dfps["epoch"], 0, dfps["max_spr_error"], alpha=0.15, color="tab:red", label="Max SPR Error")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Relative SPR Error")
    ax.set_title("EMA-based SPR Estimation Convergence")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=300)
    return fig


def plot_throughput_comparison(summary: dict[str, float], save_path: str | None = None):
    """Bar chart comparing mean throughput across schedulers."""
    fig, ax = plt.subplots(figsize=(6, 4))
    names = list(summary.keys())
    vals = list(summary.values())
    colors = sns.color_palette("muted", len(names))
    ax.bar(names, vals, color=colors)
    ax.set_ylabel("Mean Throughput (IPC·epochs)")
    ax.set_title("Throughput Comparison")
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=300)
    return fig

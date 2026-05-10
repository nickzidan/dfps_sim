"""Extended DFPS experiments and visualisations for thesis evaluation."""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from dfps_sim.simulation import run_simulation, compare_schedulers, SimConfig

sns.set_theme(style="whitegrid", font_scale=1.1)
COLORS = {"cfs": "#e74c3c", "acfs": "#f39c12", "dfps": "#2ecc71"}
SAVE_DPI = 300


# ── Experiment 1: Thread-count scalability ──────────────────────────────

def exp_scalability(thread_counts=(4, 8, 16, 32, 48, 64), n_epochs=300, seed=42):
    print("\n[Exp 1] Scalability sweep...")
    rows = []
    for n in thread_counts:
        for stype in ("cfs", "acfs", "dfps"):
            cfg = SimConfig(n_threads=n, n_epochs=n_epochs, scheduler_type=stype, seed=seed)
            df = run_simulation(cfg)
            # Use last 20% of epochs for steady-state stats
            steady = df.iloc[int(len(df) * 0.8):]
            rows.append({
                "threads": n, "scheduler": stype,
                "mean_pfi": steady["pfi"].mean(),
                "std_pfi": steady["pfi"].std(),
            })
        print(f"  threads={n} done")
    return pd.DataFrame(rows)


def plot_scalability(df, save_path="exp1_scalability.png"):
    fig, ax = plt.subplots(figsize=(8, 5))
    for stype in ("cfs", "acfs", "dfps"):
        sub = df[df["scheduler"] == stype]
        ax.errorbar(sub["threads"], sub["mean_pfi"], yerr=sub["std_pfi"],
                     label=stype.upper(), color=COLORS[stype], marker="o",
                     capsize=4, linewidth=2)
    ax.set_xlabel("Number of Threads")
    ax.set_ylabel("Steady-State PFI (CoV) ↓ is better")
    ax.set_title("Experiment 1: Fairness vs Thread Count")
    ax.legend()
    fig.tight_layout()
    fig.savefig(save_path, dpi=SAVE_DPI)
    print(f"  Saved {save_path}")
    return fig


# ── Experiment 2: EMA alpha sensitivity ─────────────────────────────────

def exp_ema_sensitivity(alphas=(0.01, 0.05, 0.1, 0.2, 0.4, 0.8), n_epochs=400, seed=42):
    print("\n[Exp 2] EMA alpha sensitivity...")
    rows = []
    for alpha in alphas:
        cfg = SimConfig(n_threads=16, n_epochs=n_epochs, scheduler_type="dfps",
                        ema_alpha=alpha, seed=seed)
        df = run_simulation(cfg)
        steady = df.iloc[int(len(df) * 0.8):]
        # Convergence epoch: first epoch where mean_spr_error < 0.05
        converged = df[df["mean_spr_error"] < 0.05]
        conv_epoch = int(converged["epoch"].iloc[0]) if len(converged) > 0 else n_epochs
        rows.append({
            "alpha": alpha,
            "convergence_epoch": conv_epoch,
            "steady_pfi": steady["pfi"].mean(),
            "steady_spr_error": steady["mean_spr_error"].mean(),
        })
        print(f"  α={alpha} → converged at epoch {conv_epoch}")
    return pd.DataFrame(rows)


def plot_ema_sensitivity(df, save_path="exp2_ema_sensitivity.png"):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    ax1.bar(df["alpha"].astype(str), df["convergence_epoch"], color="#3498db", edgecolor="white")
    ax1.set_xlabel("EMA α")
    ax1.set_ylabel("Convergence Epoch")
    ax1.set_title("SPR Estimation Convergence Speed")

    ax2.plot(df["alpha"], df["steady_pfi"], "o-", color="#2ecc71", linewidth=2, label="PFI")
    ax2.set_xlabel("EMA α")
    ax2.set_ylabel("Steady-State PFI")
    ax2.set_title("Fairness vs EMA Smoothing")
    ax2r = ax2.twinx()
    ax2r.plot(df["alpha"], df["steady_spr_error"], "s--", color="#e74c3c", linewidth=2, label="SPR Error")
    ax2r.set_ylabel("Steady-State SPR Error", color="#e74c3c")
    lines1, labels1 = ax2.get_legend_handles_labels()
    lines2, labels2 = ax2r.get_legend_handles_labels()
    ax2.legend(lines1 + lines2, labels1 + labels2)

    fig.suptitle("Experiment 2: EMA Alpha Sensitivity", fontsize=14)
    fig.tight_layout()
    fig.savefig(save_path, dpi=SAVE_DPI)
    print(f"  Saved {save_path}")
    return fig


# ── Experiment 3: Workload heterogeneity ────────────────────────────────

def exp_heterogeneity(spr_ranges=((1.0, 1.2), (1.2, 2.0), (2.0, 4.0), (1.0, 4.0)),
                      n_epochs=300, seed=42):
    print("\n[Exp 3] Workload heterogeneity...")
    rows = []
    for spr_lo, spr_hi in spr_ranges:
        label = f"[{spr_lo:.1f},{spr_hi:.1f}]"
        for stype in ("cfs", "acfs", "dfps"):
            cfg = SimConfig(n_threads=16, n_epochs=n_epochs, scheduler_type=stype,
                            spr_range=(spr_lo, spr_hi), seed=seed)
            df = run_simulation(cfg)
            steady = df.iloc[int(len(df) * 0.8):]
            rows.append({
                "spr_range": label, "scheduler": stype,
                "mean_pfi": steady["pfi"].mean(),
            })
        print(f"  SPR range {label} done")
    return pd.DataFrame(rows)


def plot_heterogeneity(df, save_path="exp3_heterogeneity.png"):
    fig, ax = plt.subplots(figsize=(9, 5))
    pivot = df.pivot(index="spr_range", columns="scheduler", values="mean_pfi")
    pivot = pivot[["cfs", "acfs", "dfps"]]  # consistent order
    pivot.plot(kind="bar", ax=ax, color=[COLORS["cfs"], COLORS["acfs"], COLORS["dfps"]],
               edgecolor="white", width=0.7)
    ax.set_xlabel("SPR Range (Workload Heterogeneity)")
    ax.set_ylabel("Steady-State PFI (CoV) ↓ is better")
    ax.set_title("Experiment 3: Fairness Under Varying Asymmetry")
    ax.legend(["CFS", "ACFS", "DFPS"])
    ax.set_xticklabels(ax.get_xticklabels(), rotation=0)
    fig.tight_layout()
    fig.savefig(save_path, dpi=SAVE_DPI)
    print(f"  Saved {save_path}")
    return fig


# ── Experiment 4: Epoch length sensitivity ──────────────────────────────

def exp_epoch_length(dts=(1e-3, 2e-3, 4e-3, 8e-3, 16e-3), n_epochs=300, seed=42):
    print("\n[Exp 4] Epoch length sensitivity...")
    rows = []
    for dt in dts:
        for stype in ("cfs", "acfs", "dfps"):
            cfg = SimConfig(n_threads=16, n_epochs=n_epochs, scheduler_type=stype,
                            dt=dt, seed=seed)
            df = run_simulation(cfg)
            steady = df.iloc[int(len(df) * 0.8):]
            rows.append({
                "dt_ms": dt * 1000, "scheduler": stype,
                "mean_pfi": steady["pfi"].mean(),
            })
        print(f"  Δt={dt*1000:.0f}ms done")
    return pd.DataFrame(rows)


def plot_epoch_length(df, save_path="exp4_epoch_length.png"):
    fig, ax = plt.subplots(figsize=(8, 5))
    for stype in ("cfs", "acfs", "dfps"):
        sub = df[df["scheduler"] == stype]
        ax.plot(sub["dt_ms"], sub["mean_pfi"], "o-", label=stype.upper(),
                color=COLORS[stype], linewidth=2)
    ax.set_xlabel("Epoch Length Δt (ms)")
    ax.set_ylabel("Steady-State PFI (CoV) ↓ is better")
    ax.set_title("Experiment 4: Scheduling Granularity Tradeoff")
    ax.legend()
    fig.tight_layout()
    fig.savefig(save_path, dpi=SAVE_DPI)
    print(f"  Saved {save_path}")
    return fig


# ── Experiment 5: Fairness convergence time-series (detailed) ───────────

def exp_convergence_timeseries(n_epochs=500, seed=42):
    print("\n[Exp 5] Detailed convergence time-series...")
    cfg = SimConfig(n_threads=16, n_epochs=n_epochs, seed=seed)
    return compare_schedulers(cfg)


def plot_convergence_timeseries(df, save_path="exp5_convergence.png"):
    fig, axes = plt.subplots(1, 3, figsize=(16, 5), sharey=True)
    for ax, stype in zip(axes, ("cfs", "acfs", "dfps")):
        sub = df[df["scheduler"] == stype]
        ax.plot(sub["epoch"], sub["pfi"], color=COLORS[stype], linewidth=0.8, alpha=0.7)
        # Rolling average
        window = max(1, len(sub) // 20)
        ax.plot(sub["epoch"], sub["pfi"].rolling(window, min_periods=1).mean(),
                color=COLORS[stype], linewidth=2.5, label=f"{stype.upper()} (smoothed)")
        ax.set_xlabel("Epoch")
        ax.set_title(stype.upper())
        ax.legend(loc="upper right")
    axes[0].set_ylabel("PFI (CoV) ↓ is better")
    fig.suptitle("Experiment 5: Fairness Convergence Over Time", fontsize=14)
    fig.tight_layout()
    fig.savefig(save_path, dpi=SAVE_DPI)
    print(f"  Saved {save_path}")
    return fig


# ── Experiment 6: SPR estimation heatmap ────────────────────────────────

def exp_spr_heatmap(alphas=(0.01, 0.05, 0.1, 0.2, 0.4),
                    spr_ranges=((1.0, 1.5), (1.5, 2.5), (2.5, 4.0)),
                    n_epochs=300, seed=42):
    print("\n[Exp 6] SPR estimation accuracy heatmap...")
    rows = []
    for alpha in alphas:
        for spr_lo, spr_hi in spr_ranges:
            cfg = SimConfig(n_threads=16, n_epochs=n_epochs, scheduler_type="dfps",
                            ema_alpha=alpha, spr_range=(spr_lo, spr_hi), seed=seed)
            df = run_simulation(cfg)
            steady = df.iloc[int(len(df) * 0.8):]
            rows.append({
                "alpha": alpha,
                "spr_range": f"[{spr_lo},{spr_hi}]",
                "mean_spr_error": steady["mean_spr_error"].mean(),
            })
    return pd.DataFrame(rows)


def plot_spr_heatmap(df, save_path="exp6_spr_heatmap.png"):
    pivot = df.pivot(index="alpha", columns="spr_range", values="mean_spr_error")
    fig, ax = plt.subplots(figsize=(7, 5))
    sns.heatmap(pivot, annot=True, fmt=".4f", cmap="YlOrRd", ax=ax, linewidths=0.5)
    ax.set_xlabel("SPR Range")
    ax.set_ylabel("EMA α")
    ax.set_title("Experiment 6: SPR Estimation Error (α × Workload)")
    fig.tight_layout()
    fig.savefig(save_path, dpi=SAVE_DPI)
    print(f"  Saved {save_path}")
    return fig


# ── Main runner ─────────────────────────────────────────────────────────

def run_all():
    results = {}

    df1 = exp_scalability()
    plot_scalability(df1)
    results["scalability"] = df1

    df2 = exp_ema_sensitivity()
    plot_ema_sensitivity(df2)
    results["ema_sensitivity"] = df2

    df3 = exp_heterogeneity()
    plot_heterogeneity(df3)
    results["heterogeneity"] = df3

    df4 = exp_epoch_length()
    plot_epoch_length(df4)
    results["epoch_length"] = df4

    df5 = exp_convergence_timeseries()
    plot_convergence_timeseries(df5)
    results["convergence"] = df5

    df6 = exp_spr_heatmap()
    plot_spr_heatmap(df6)
    results["spr_heatmap"] = df6

    # Save all raw data
    for name, df in results.items():
        df.to_csv(f"{name}_results.csv", index=False)

    print("\n✅ All 6 experiments complete. CSV + PNG files saved.")
    return results


if __name__ == "__main__":
    run_all()

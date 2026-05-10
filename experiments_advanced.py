"""Advanced DFPS experiments: statistical tests, phase-change workloads, confidence intervals."""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from dfps_sim.simulation import run_simulation, SimConfig

sns.set_theme(style="whitegrid", font_scale=1.1)
COLORS = {"cfs": "#e74c3c", "acfs": "#f39c12", "dfps": "#2ecc71"}
SAVE_DPI = 300
N_SEEDS = 30

# High-contention config: 32 threads on 8 cores, wide SPR range
BASE_CFG = dict(n_threads=32, n_big=4, n_small=4, spr_range=(1.5, 4.5), weight_range=(0.5, 2.0))


# ═══════════════════════════════════════════════════════════════════════
# Experiment 7: Statistical Significance Testing
# ═══════════════════════════════════════════════════════════════════════

def exp_statistical_tests(n_seeds=N_SEEDS, n_epochs=400):
    """Run n_seeds independent simulations per scheduler and perform significance tests."""
    print(f"\n[Exp 7] Statistical significance testing ({n_seeds} seeds, {BASE_CFG['n_threads']} threads)...")
    rows = []
    for seed in range(n_seeds):
        for stype in ("cfs", "acfs", "dfps"):
            cfg = SimConfig(**BASE_CFG, n_epochs=n_epochs, scheduler_type=stype, seed=seed)
            df = run_simulation(cfg)
            steady = df.iloc[int(len(df) * 0.8):]
            rows.append({
                "seed": seed, "scheduler": stype,
                "mean_pfi": steady["pfi"].mean(),
                "mean_throughput": steady["total_throughput"].mean(),
                "mean_tp_fairness": steady["throughput_fairness"].mean(),
            })
        if (seed + 1) % 10 == 0:
            print(f"  {seed + 1}/{n_seeds} seeds done")

    results = pd.DataFrame(rows)

    # Extract per-seed metric arrays
    jfi = {s: results[results["scheduler"] == s]["mean_tp_fairness"].values for s in ("cfs", "acfs", "dfps")}
    pfi = {s: results[results["scheduler"] == s]["mean_pfi"].values for s in ("cfs", "acfs", "dfps")}
    tput = {s: results[results["scheduler"] == s]["mean_throughput"].values for s in ("cfs", "acfs", "dfps")}

    def effect_size_r(u_stat, n):
        return 1.0 - 2.0 * u_stat / (n * n)

    test_rows = []
    for metric, name, alt in [
        (jfi, "Throughput Fairness (Jain)", "greater"),
        (pfi, "PFI (CoV)", "less"),
        (tput, "Total Throughput", "greater"),
    ]:
        for baseline in ("cfs", "acfs"):
            # Wilcoxon signed-rank (paired)
            try:
                w = stats.wilcoxon(metric["dfps"], metric[baseline], alternative=alt)
                stat, pval = w.statistic, w.pvalue
            except ValueError:
                stat, pval = float("nan"), 1.0
            test_rows.append({
                "metric": name, "comparison": f"DFPS vs {baseline.upper()}",
                "test": "Wilcoxon", "statistic": stat, "p_value": pval,
            })

            # Mann-Whitney U (unpaired robustness check)
            try:
                u = stats.mannwhitneyu(metric["dfps"], metric[baseline], alternative=alt)
                u_stat, u_pval = u.statistic, u.pvalue
                eff = effect_size_r(u_stat, n_seeds)
            except ValueError:
                u_stat, u_pval, eff = float("nan"), 1.0, 0.0
            test_rows.append({
                "metric": name, "comparison": f"DFPS vs {baseline.upper()}",
                "test": "Mann-Whitney U", "statistic": u_stat, "p_value": u_pval,
                "effect_size_r": eff,
            })

    test_results = pd.DataFrame(test_rows)

    print("\n  ── Statistical Test Results ──")
    for _, row in test_results.iterrows():
        sig = "✓ SIGNIFICANT" if row["p_value"] < 0.05 else "✗ not significant"
        print(f"  {row['metric']} | {row['comparison']} ({row['test']}): "
              f"p={row['p_value']:.6f} {sig}")

    # Print descriptive stats
    print("\n  ── Descriptive Statistics ──")
    for stype in ("cfs", "acfs", "dfps"):
        sub = results[results["scheduler"] == stype]
        print(f"  {stype.upper()}: PFI={sub['mean_pfi'].mean():.4f}±{sub['mean_pfi'].std():.4f}  "
              f"Throughput={sub['mean_throughput'].mean():.2f}±{sub['mean_throughput'].std():.2f}  "
              f"Jain={sub['mean_tp_fairness'].mean():.4f}±{sub['mean_tp_fairness'].std():.4f}")

    return results, test_results


def plot_statistical_tests(results, test_results, save_path="exp7_statistical_tests.png"):
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    order = ["cfs", "acfs", "dfps"]
    metrics = [
        ("mean_tp_fairness", "Throughput Fairness (Jain's Index) ↑"),
        ("mean_pfi", "PFI (CoV) ↓ is better"),
        ("mean_throughput", "Total Throughput (IPC) ↑"),
    ]

    for ax, (col, ylabel) in zip(axes, metrics):
        sns.boxplot(data=results, x="scheduler", y=col, order=order,
                    hue="scheduler", palette=COLORS, ax=ax, width=0.5, legend=False)
        sns.stripplot(data=results, x="scheduler", y=col, order=order,
                      color="black", alpha=0.3, size=4, ax=ax)
        ax.set_xlabel("Scheduler")
        ax.set_ylabel(ylabel)
        ticks = ax.get_xticks()
        ax.set_xticks(ticks)
        ax.set_xticklabels(["CFS", "ACFS", "DFPS"])

    fig.suptitle(f"Experiment 7: Statistical Comparison ({len(results)//3} seeds, "
                 f"{BASE_CFG['n_threads']} threads)", fontsize=14)
    fig.tight_layout()
    fig.savefig(save_path, dpi=SAVE_DPI)
    print(f"  Saved {save_path}")

    # Significance table
    fig2, ax2 = plt.subplots(figsize=(14, 6))
    ax2.axis("off")
    table_data = []
    for _, row in test_results.iterrows():
        sig = "Yes ***" if row["p_value"] < 0.001 else "Yes **" if row["p_value"] < 0.01 else \
              "Yes *" if row["p_value"] < 0.05 else "No"
        eff = f"{row.get('effect_size_r', ''):.3f}" if pd.notna(row.get("effect_size_r")) else "—"
        table_data.append([
            row["metric"], row["comparison"], row["test"],
            f"{row['statistic']:.1f}", f"{row['p_value']:.6f}", sig, eff,
        ])
    table = ax2.table(
        cellText=table_data,
        colLabels=["Metric", "Comparison", "Test", "Statistic", "p-value", "Sig. (α=0.05)", "Effect r"],
        loc="center", cellLoc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(8)
    table.scale(1.0, 1.5)
    for i, (_, row) in enumerate(test_results.iterrows()):
        if row["p_value"] < 0.05:
            for j in range(7):
                table[i + 1, j].set_facecolor("#d5f5e3")
    ax2.set_title("Statistical Significance Summary", pad=20, fontsize=13)
    fig2.tight_layout()
    fig2.savefig("exp7b_significance_table.png", dpi=SAVE_DPI)
    print(f"  Saved exp7b_significance_table.png")
    return fig


# ═══════════════════════════════════════════════════════════════════════
# Experiment 8: Phase-Change Workload
# ═══════════════════════════════════════════════════════════════════════

def exp_phase_change(n_epochs=600, phase_epoch=300, seed=42):
    """Simulate a workload phase change at the midpoint and measure EMA recovery."""
    print(f"\n[Exp 8] Phase-change workload (change at epoch {phase_epoch})...")
    frames = []
    for stype in ("cfs", "acfs", "dfps"):
        cfg = SimConfig(
            **BASE_CFG, n_epochs=n_epochs, scheduler_type=stype, seed=seed,
            phase_change_epoch=phase_epoch,
            phase_change_spr_range=(3.0, 6.0),
        )
        df = run_simulation(cfg)
        frames.append(df)
        print(f"  {stype.upper()} done")
    return pd.concat(frames, ignore_index=True)


def plot_phase_change(df, phase_epoch=300, save_path="exp8_phase_change.png"):
    fig, axes = plt.subplots(3, 1, figsize=(10, 12), sharex=True)

    # Panel 1: PFI
    ax1 = axes[0]
    for stype in ("cfs", "acfs", "dfps"):
        sub = df[df["scheduler"] == stype]
        window = max(1, len(sub) // 30)
        smoothed = sub["pfi"].rolling(window, min_periods=1).mean()
        ax1.plot(sub["epoch"], smoothed, label=stype.upper(),
                 color=COLORS[stype], linewidth=2)
    ax1.axvline(x=phase_epoch, color="gray", linestyle="--", linewidth=1.5, label="Phase Change")
    ax1.set_ylabel("PFI (CoV) ↓ is better")
    ax1.set_title("Fairness Response to Workload Phase Change")
    ax1.legend()

    # Panel 2: SPR estimation error (DFPS only)
    ax2 = axes[1]
    dfps = df[df["scheduler"] == "dfps"]
    window = max(1, len(dfps) // 30)
    ax2.plot(dfps["epoch"], dfps["mean_spr_error"].rolling(window, min_periods=1).mean(),
             color=COLORS["dfps"], linewidth=2, label="Mean SPR Error")
    ax2.fill_between(dfps["epoch"], 0,
                     dfps["max_spr_error"].rolling(window, min_periods=1).mean(),
                     alpha=0.15, color=COLORS["dfps"], label="Max SPR Error")
    ax2.axvline(x=phase_epoch, color="gray", linestyle="--", linewidth=1.5)
    ax2.set_ylabel("Relative SPR Error")
    ax2.set_title("DFPS EMA Recovery After Phase Change")
    ax2.legend()

    # Annotate recovery
    post_change = dfps[dfps["epoch"] > phase_epoch]
    recovered = post_change[post_change["mean_spr_error"] < 0.05]
    if len(recovered) > 0:
        recovery_epoch = int(recovered["epoch"].iloc[0])
        ax2.annotate(f"Recovered at epoch {recovery_epoch}\n({recovery_epoch - phase_epoch} epochs)",
                     xy=(recovery_epoch, 0.05), xytext=(recovery_epoch + 40, 0.15),
                     arrowprops=dict(arrowstyle="->", color="black"),
                     fontsize=10, ha="left")

    # Panel 3: Throughput fairness
    ax3 = axes[2]
    for stype in ("cfs", "acfs", "dfps"):
        sub = df[df["scheduler"] == stype]
        window = max(1, len(sub) // 30)
        smoothed = sub["throughput_fairness"].rolling(window, min_periods=1).mean()
        ax3.plot(sub["epoch"], smoothed, label=stype.upper(),
                 color=COLORS[stype], linewidth=2)
    ax3.axvline(x=phase_epoch, color="gray", linestyle="--", linewidth=1.5)
    ax3.set_xlabel("Epoch")
    ax3.set_ylabel("Jain's Fairness Index ↑ is better")
    ax3.set_title("Throughput Fairness Response")
    ax3.legend()

    fig.tight_layout()
    fig.savefig(save_path, dpi=SAVE_DPI)
    print(f"  Saved {save_path}")
    return fig


# ═══════════════════════════════════════════════════════════════════════
# Experiment 9: Multi-Seed Confidence Intervals
# ═══════════════════════════════════════════════════════════════════════

def exp_confidence_intervals(n_seeds=N_SEEDS, n_epochs=400):
    """Run multiple seeds and compute per-epoch confidence intervals."""
    print(f"\n[Exp 9] Multi-seed confidence intervals ({n_seeds} seeds)...")
    all_frames = []
    for seed in range(n_seeds):
        for stype in ("cfs", "acfs", "dfps"):
            cfg = SimConfig(**BASE_CFG, n_epochs=n_epochs, scheduler_type=stype, seed=seed)
            df = run_simulation(cfg)
            df["seed"] = seed
            all_frames.append(df)
        if (seed + 1) % 10 == 0:
            print(f"  {seed + 1}/{n_seeds} seeds done")
    return pd.concat(all_frames, ignore_index=True)


def plot_confidence_intervals(df, save_path="exp9_confidence_intervals.png"):
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 9), sharex=True)
    n_seeds = df["seed"].nunique()

    for stype in ("cfs", "acfs", "dfps"):
        sub = df[df["scheduler"] == stype]

        grp = sub.groupby("epoch")["pfi"]
        mean, sem = grp.mean(), grp.sem()
        ci95 = 1.96 * sem
        ax1.plot(mean.index, mean.values, label=stype.upper(),
                 color=COLORS[stype], linewidth=2)
        ax1.fill_between(mean.index, (mean - ci95).values, (mean + ci95).values,
                         alpha=0.15, color=COLORS[stype])

        grp2 = sub.groupby("epoch")["throughput_fairness"]
        mean2, sem2 = grp2.mean(), grp2.sem()
        ci95_2 = 1.96 * sem2
        ax2.plot(mean2.index, mean2.values, label=stype.upper(),
                 color=COLORS[stype], linewidth=2)
        ax2.fill_between(mean2.index, (mean2 - ci95_2).values, (mean2 + ci95_2).values,
                         alpha=0.15, color=COLORS[stype])

    ax1.set_ylabel("PFI (CoV) ↓ is better")
    ax1.set_title(f"Fairness with 95% Confidence Intervals ({n_seeds} seeds)")
    ax1.legend()

    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Jain's Fairness Index ↑ is better")
    ax2.set_title(f"Throughput Fairness with 95% CI ({n_seeds} seeds)")
    ax2.legend()

    fig.tight_layout()
    fig.savefig(save_path, dpi=SAVE_DPI)
    print(f"  Saved {save_path}")
    return fig


def plot_ci_spr_error(df, save_path="exp9b_spr_ci.png"):
    """Confidence intervals for DFPS SPR estimation error."""
    dfps = df[df["scheduler"] == "dfps"]
    grouped = dfps.groupby("epoch")["mean_spr_error"]
    mean = grouped.mean()
    sem = grouped.sem()
    ci95 = 1.96 * sem

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(mean.index, mean.values, color=COLORS["dfps"], linewidth=2, label="Mean SPR Error")
    ax.fill_between(mean.index, (mean - ci95).values, (mean + ci95).values,
                    alpha=0.2, color=COLORS["dfps"], label="95% CI")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Relative SPR Error")
    ax.set_title(f"SPR Estimation Convergence with 95% CI ({dfps['seed'].nunique()} seeds)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(save_path, dpi=SAVE_DPI)
    print(f"  Saved {save_path}")
    return fig


# ═══════════════════════════════════════════════════════════════════════
# Summary Table
# ═══════════════════════════════════════════════════════════════════════

def generate_summary_table(ci_df, test_results, save_path="summary_table.png"):
    """Generate a publication-ready summary table."""
    print("\n[Summary] Generating results table...")

    rows = []
    for stype in ("cfs", "acfs", "dfps"):
        sub = ci_df[ci_df["scheduler"] == stype]
        steady = sub[sub["epoch"] > sub["epoch"].max() * 0.8]
        pfi_vals = steady.groupby("seed")["pfi"].mean()
        tp_vals = steady.groupby("seed")["total_throughput"].mean()
        jfi_vals = steady.groupby("seed")["throughput_fairness"].mean()
        row = {
            "Scheduler": stype.upper(),
            "Mean PFI ↓": f"{pfi_vals.mean():.4f} ± {pfi_vals.std():.4f}",
            "Mean Throughput ↑": f"{tp_vals.mean():.2f} ± {tp_vals.std():.2f}",
            "Jain's FI ↑": f"{jfi_vals.mean():.4f} ± {jfi_vals.std():.4f}",
        }
        if stype == "dfps":
            spr_vals = steady.groupby("seed")["mean_spr_error"].mean()
            row["SPR Error"] = f"{spr_vals.mean():.6f}"
        else:
            row["SPR Error"] = "N/A"
        rows.append(row)

    summary_df = pd.DataFrame(rows)

    fig, ax = plt.subplots(figsize=(14, 3))
    ax.axis("off")
    table = ax.table(
        cellText=summary_df.values,
        colLabels=summary_df.columns,
        loc="center", cellLoc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1.0, 2.0)
    for j in range(len(summary_df.columns)):
        table[3, j].set_facecolor("#d5f5e3")
    ax.set_title(f"Summary: Steady-State Performance ({N_SEEDS} seeds, "
                 f"{BASE_CFG['n_threads']} threads)", pad=20, fontsize=13)
    fig.tight_layout()
    fig.savefig(save_path, dpi=SAVE_DPI)
    print(f"  Saved {save_path}")

    summary_df.to_csv("summary_table.csv", index=False)
    print(f"  Saved summary_table.csv")
    return summary_df


# ═══════════════════════════════════════════════════════════════════════
# Main Runner
# ═══════════════════════════════════════════════════════════════════════

def run_all_advanced():
    print("=" * 60)
    print("  DFPS Advanced Experiments")
    print(f"  Config: {BASE_CFG['n_threads']} threads, "
          f"{BASE_CFG['n_big']}+{BASE_CFG['n_small']} cores, "
          f"SPR {BASE_CFG['spr_range']}")
    print("=" * 60)

    raw7, tests7 = exp_statistical_tests()
    plot_statistical_tests(raw7, tests7)
    raw7.to_csv("stat_test_raw.csv", index=False)
    tests7.to_csv("stat_test_results.csv", index=False)

    df8 = exp_phase_change()
    plot_phase_change(df8)
    df8.to_csv("phase_change_results.csv", index=False)

    df9 = exp_confidence_intervals()
    plot_confidence_intervals(df9)
    plot_ci_spr_error(df9)
    df9.to_csv("confidence_interval_results.csv", index=False)

    generate_summary_table(df9, tests7)

    print("\n" + "=" * 60)
    print("  All advanced experiments complete!")
    print("=" * 60)
    print("\nGenerated files:")
    for f in ["exp7_statistical_tests.png", "exp7b_significance_table.png",
              "exp8_phase_change.png", "exp9_confidence_intervals.png",
              "exp9b_spr_ci.png", "summary_table.png"]:
        print(f"  📊 {f}")
    for f in ["stat_test_raw.csv", "stat_test_results.csv", "phase_change_results.csv",
              "confidence_interval_results.csv", "summary_table.csv"]:
        print(f"  📄 {f}")


if __name__ == "__main__":
    run_all_advanced()

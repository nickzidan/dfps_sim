"""Run DFPS vs CFS vs ACFS comparison and generate evaluation plots."""

from dfps_sim.simulation import compare_schedulers, SimConfig
from dfps_sim.plotting import plot_fairness_over_time, plot_spr_estimation_error


def main():
    cfg = SimConfig(
        n_big=4, n_small=4, n_threads=16,
        n_epochs=250, dt=4e-3, ema_alpha=0.1, seed=42,
    )

    print("Running three-way scheduler comparison...")
    df = compare_schedulers(cfg)

    # Summary statistics
    for stype, grp in df.groupby("scheduler"):
        print(f"\n{stype.upper()}:")
        print(f"  Final PFI (CoV):       {grp['pfi'].iloc[-1]:.6f}")
        print(f"  Mean PFI:              {grp['pfi'].mean():.6f}")
        if stype == "dfps":
            print(f"  Final mean SPR error:  {grp['mean_spr_error'].iloc[-1]:.6f}")

    plot_fairness_over_time(df, save_path="fairness_convergence.png")
    plot_spr_estimation_error(df, save_path="spr_estimation.png")
    df.to_csv("simulation_results.csv", index=False)
    print("\nResults saved to simulation_results.csv and plots saved as PNG files.")


if __name__ == "__main__":
    main()

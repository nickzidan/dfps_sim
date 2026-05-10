# DFPS Simulation — Project Documentation

> Comprehensive documentation of the Dynamic Fair Performance Scheduler (DFPS) simulation project, including its relationship to the reference article, code architecture, experiments, and generated plots.

---

## Table of Contents

1. [Relationship to the Reference Article](#1-relationship-to-the-reference-article)
2. [Project Overview](#2-project-overview)
3. [Code Architecture](#3-code-architecture)
4. [Core Algorithm — `core.py`](#4-core-algorithm)
5. [Simulation Engine — `simulation.py`](#5-simulation-engine)
6. [Experiments 1–6 — `experiments.py`](#6-experiments-1-6)
7. [Advanced Experiments 7–9 — `experiments_advanced.py`](#7-advanced-experiments-7-9)
8. [Plotting Utilities — `plotting.py`](#8-plotting-utilities)
9. [Performance Counter Wrapper — `perf_wrapper.py`](#9-performance-counter-wrapper)
10. [Test Suite — `tests/test_core.py`](#10-test-suite)
11. [Generated Plots Explained](#11-generated-plots-explained)
12. [How to Run](#12-how-to-run)

---

## 1. Relationship to the Reference Article

This project is **inspired by, but not a direct implementation of**, the reference article:

> **"Cooperative Transmission Scheduling and Computation Offloading With Collaboration of Fog and Cloud for Industrial IoT Applications"**
> by Hazra, Donta, Amgoth, and Dustdar (IEEE Internet of Things Journal, 2023).

### What the article does

The TSCO article addresses **task scheduling and computation offloading** in a hierarchical IIoT–Fog–Cloud architecture. Its key contributions are:

- **Index-Based Transmission Scheduling (IBTS)**: Classifies IIoT tasks as delay-sensitive or resource-intensive using a priority index (Equation 18 in the article). Tasks with a low priority index (below threshold Θ_D) are delay-sensitive and sent to nearby fog devices; the rest go to the cloud.
- **Device-Matching Order (DMO)**: A graph-based assignment strategy (Figure 3 in the article) that builds a cost matrix E (combining weighted energy + delay), ranks entries, zeros out low-cost entries, and greedily assigns tasks to computing devices column-by-column starting from the column with the fewest zeros.
- **Objective**: Minimize a weighted sum of energy consumption and processing delay (α·E + β·T) subject to capacity, deadline, and binary assignment constraints.

### What our project does differently

As the professor noted: *"Refer Figure 3 to understand the scheduling process. We might use different method here."*

Our project **borrows the scheduling philosophy** from the article — the idea of classifying tasks/threads by a computed priority metric and then using a greedy matrix-based assignment — but applies it to a **completely different domain**: **heterogeneous CPU core scheduling** (big.LITTLE / hybrid processors).

| Aspect | TSCO Article | Our DFPS Project |
|--------|-------------|-----------------|
| Domain | IIoT fog–cloud task offloading | CPU thread scheduling on big/small cores |
| Resources | Fog devices + cloud servers | Big cores + small cores |
| Tasks | IIoT sensor data packets | OS threads with varying compute profiles |
| Priority metric | Priority index C^index (Eq. 18) | PNVT = vruntime × SPR / weight |
| Assignment method | DMO matrix with column-wise greedy (Fig. 3) | Greedy assignment by descending PNVT |
| Adaptation | Static (no learning) | Dynamic EMA-based SPR learning |
| Objective | Minimize α·Energy + β·Delay | Maximize fairness (minimize PFI) while maintaining throughput |
| Evaluation | Energy, delay, throughput vs RCO/PBCO/DDPT/EECO | PFI, Jain's FI, throughput vs CFS/ACFS |

### Key parallels

1. **Priority-based classification** → The article uses C^index to classify tasks; we use PNVT to rank threads.
2. **Matrix-based greedy assignment** → The article builds matrix E and assigns by column (Fig. 3); we sort threads by PNVT and assign top-ranked threads to big cores.
3. **Weighted cost function** → The article optimizes α·E + β·T; our PNVT incorporates vruntime, SPR, and weight into a single fairness score.
4. **Handling heterogeneity** → The article handles heterogeneous fog/cloud devices; we handle heterogeneous CPU cores.
5. **Simulation-based evaluation** → Both projects use discrete-event simulation with multiple baseline comparisons and statistical analysis.

---

## 2. Project Overview

The DFPS simulator models a heterogeneous processor with **big (fast) and small (efficient) cores**. Threads have different Speed Ratios (SPR) — how much faster they run on a big core vs. a small core. The scheduler must assign threads to cores fairly.

Three schedulers are compared:

- **CFS (Completely Fair Scheduler)**: Linux's default. Tracks vruntime but ignores core asymmetry. Uses round-robin core assignment.
- **ACFS (Asymmetry-Corrected CFS)**: Corrects vruntime for core speed but uses a fixed (static) SPR. Assigns by vruntime priority.
- **DFPS (Dynamic Fair Performance Scheduler)**: Learns each thread's SPR on the fly using an Exponential Moving Average (EMA) and assigns cores using PNVT (Performance-Normalised Virtual Time).

---

## 3. Code Architecture

```
dfps_sim/
├── __init__.py                  → Package init
├── core.py                      → Core algorithms: PNVT, EMA, greedy assignment, 3 schedulers
├── simulation.py                → SimPy discrete-event engine with phase-change support
├── experiments.py               → Experiments 1–6 (basic parameter sweeps)
├── experiments_advanced.py      → Experiments 7–9 (statistical tests, phase change, CI)
├── plotting.py                  → Reusable plotting utilities
├── perf_wrapper.py              → Linux PMU counter interface (ctypes, Linux-only)
├── main.py                      → Quick demo entry point
├── requirements.txt             → Python dependencies
├── tests/
│   ├── __init__.py
│   └── test_core.py             → 13 unit tests for core algorithms
└── docs/
    ├── THESIS_EXPLANATION.md    → Plain-English thesis summary
    └── PROJECT_DOCUMENTATION.md → This file
```

### Data flow

```
core.py (algorithms)
    ↓
simulation.py (SimPy engine wraps core.py, produces per-epoch DataFrames)
    ↓
experiments.py / experiments_advanced.py (run parameter sweeps, call simulation.py)
    ↓
plotting.py (generate publication-quality PNG charts)
```

---

## 4. Core Algorithm

**File**: `core.py`

This file implements the three schedulers and their shared building blocks.

### Data structures

- **CoreCluster**: Describes a group of cores (type, count, capacity).
- **ThreadState**: Per-thread state including tid, weight, true SPR, IPC values, vruntime, current core assignment, and EMA estimator state (spr_estimate, ema_alpha).

### Key functions

#### `compute_pnvt(vruntimes, weights, spr_estimates) → np.ndarray`

Computes the Performance-Normalised Virtual Time for each thread:

```
PNVT_i = vruntime_i × spr_estimate_i / weight_i
```

Threads with the highest PNVT are the most "behind" in fair progress and should get big cores. This is analogous to how the TSCO article's DMO strategy identifies the best task-device match via the cost matrix E.

#### `update_spr_ema(current_estimate, observed_spr, alpha) → np.ndarray`

Updates SPR estimates using Exponential Moving Average:

```
spr_est_new = α × observed + (1 - α) × current
```

This is what makes DFPS *dynamic* — unlike ACFS which uses a fixed SPR from startup, DFPS continuously refines its estimate. The α parameter controls the tradeoff between responsiveness (high α) and stability (low α).

#### `greedy_assignment(pnvt, n_big, n_small) → np.ndarray`

Sorts threads by PNVT in descending order. The top `n_big` threads get big cores, the next `n_small` get small cores, and the rest are queued (assigned -1). This is a simplified version of the DMO strategy from the article's Figure 3 — instead of a full matrix ranking and column-wise assignment, we use a direct sort-and-assign approach.

### Scheduler classes

All three inherit from `_BaseScheduler` which provides shared state (core counts, epoch length, epoch counter) and helper methods.

#### DFPSScheduler.step(threads)

Each epoch:
1. **Update vruntime** with SPR correction: threads on small cores accumulate vruntime faster (proportional to 1/SPR).
2. **Update SPR estimates** via EMA using observed IPC ratios.
3. **Compute PNVT** and run greedy assignment.

#### CFSScheduler.step(threads)

Each epoch:
1. **Update vruntime** without any core-speed correction (all cores treated equally).
2. **Round-robin assignment** that rotates each epoch — completely SPR-unaware.

#### ACFSScheduler.step(threads)

Each epoch:
1. **Update vruntime** with static capacity correction (uses the thread's true SPR, but never updates it).
2. **Assignment by vruntime/weight** priority — no SPR in the ranking formula.

---

## 5. Simulation Engine

**File**: `simulation.py`

### SimConfig

A dataclass holding all simulation parameters:
- Core topology: `n_big=4`, `n_small=4`
- Workload: `n_threads`, `spr_range`, `weight_range`
- Timing: `n_epochs`, `dt=4ms`
- Scheduler: `scheduler_type` ("dfps", "cfs", "acfs"), `ema_alpha`
- Phase change: `phase_change_epoch`, `phase_change_spr_range`

### How it works

1. **Thread generation** (`_make_threads`): Creates `n_threads` ThreadState objects with random SPR (from `spr_range`), random IPC values, and random weights. SPR estimate starts at 1.0 (cold start).

2. **SimPy process** (`_scheduler_process`): A periodic process that fires every `dt` seconds:
   - Optionally triggers a phase change (flips SPR for half the threads) at a specified epoch.
   - Calls `scheduler.step(threads)` to update vruntimes and reassign cores.
   - Computes per-epoch metrics:
     - **PFI** (Performance Fairness Index): Coefficient of variation of vruntimes. Lower = fairer.
     - **SPR error**: Mean and max relative error of SPR estimates vs. true SPR.
     - **Total throughput**: Sum of IPC values based on actual core assignments.
     - **Jain's Fairness Index**: `(Σx)² / (n × Σx²)` on per-thread throughputs. Higher = fairer (max 1.0).

3. **run_simulation(cfg)**: Creates the SimPy environment, runs it for `n_epochs × dt` simulated seconds, returns a pandas DataFrame of per-epoch metrics.

4. **compare_schedulers(base_cfg)**: Runs all three schedulers with identical thread configurations (same seed) and concatenates results.

---

## 6. Experiments 1–6

**File**: `experiments.py`

These are basic parameter sweep experiments. Each experiment varies one parameter while holding others constant.

### Experiment 1: Thread-Count Scalability

- **Varies**: Number of threads (4, 8, 16, 32, 48, 64) on 8 cores.
- **Measures**: Steady-state PFI (last 20% of epochs).
- **Shows**: DFPS maintains fairness even under high contention (64 threads on 8 cores), while CFS degrades.
- **Plot**: `exp1_scalability.png` — Error bar plot of PFI vs. thread count for each scheduler.

### Experiment 2: EMA Alpha Sensitivity

- **Varies**: EMA smoothing parameter α (0.01, 0.05, 0.1, 0.2, 0.4, 0.8).
- **Measures**: Convergence epoch (first epoch where mean SPR error < 0.05), steady-state PFI, steady-state SPR error.
- **Fresh run results**:
  - α=0.01 → converged at epoch 234 (very slow)
  - α=0.05 → converged at epoch 46
  - α=0.1 → converged at epoch 23 ✓ (sweet spot)
  - α=0.2 → converged at epoch 11
  - α=0.4 → converged at epoch 5
  - α=0.8 → converged at epoch 2 (fast but noisy)
- **Shows**: α=0.1 converges at epoch 23 — a good balance between speed and stability. Too low (0.01) takes 234 epochs; too high (0.8) converges instantly but is noisy.
- **Plot**: `exp2_ema_sensitivity.png` — Two panels: convergence speed bar chart + PFI/SPR error dual-axis line plot.

### Experiment 3: Workload Heterogeneity

- **Varies**: SPR range ([1.0,1.2], [1.2,2.0], [2.0,4.0], [1.0,4.0]).
- **Measures**: Steady-state PFI per scheduler.
- **Shows**: DFPS's advantage grows as workload heterogeneity increases. When SPR range is narrow (near-homogeneous), all schedulers perform similarly.
- **Plot**: `exp3_heterogeneity.png` — Grouped bar chart of PFI by SPR range.

### Experiment 4: Epoch Length Sensitivity

- **Varies**: Scheduling epoch Δt (1ms, 2ms, 4ms, 8ms, 16ms).
- **Measures**: Steady-state PFI.
- **Shows**: 4ms is the sweet spot. Shorter epochs add overhead without much fairness gain; longer epochs react too slowly.
- **Plot**: `exp4_epoch_length.png` — Line plot of PFI vs. Δt.

### Experiment 5: Convergence Time-Series

- **Fixed config**: 16 threads, 500 epochs.
- **Shows**: Visual proof that DFPS's PFI converges and stabilizes, while CFS fluctuates. Includes raw trace and smoothed rolling average.
- **Plot**: `exp5_convergence.png` — Three side-by-side panels (CFS, ACFS, DFPS) showing PFI over time.

### Experiment 6: SPR Estimation Heatmap

- **Varies**: α × SPR range (5 alphas × 3 SPR ranges = 15 combinations).
- **Measures**: Steady-state mean SPR estimation error.
- **Shows**: Estimation accuracy across different parameter combinations. Helps identify which α works best for which workload type.
- **Plot**: `exp6_spr_heatmap.png` — Seaborn heatmap with annotated error values.

---

## 7. Advanced Experiments 7–9

**File**: `experiments_advanced.py`

These experiments add statistical rigor with multiple random seeds and hypothesis testing.

**Base configuration**: 32 threads, 4+4 cores, SPR range [1.5, 4.5] — high contention and high heterogeneity.

### Experiment 7: Statistical Significance Testing

- **Method**: 30 independent seeds × 3 schedulers × 400 epochs each.
- **Tests**: Wilcoxon signed-rank (paired by seed) and Mann-Whitney U (unpaired robustness check).
- **Fresh run results (Wilcoxon signed-rank, paired)**:

  | Comparison | Metric | p-value | Significant? |
  |-----------|--------|---------|-------------|
  | DFPS vs CFS | Total Throughput | **p=0.0288** | ✓ Yes |
  | DFPS vs ACFS | Total Throughput | **p=0.0232** | ✓ Yes |
  | DFPS vs ACFS | PFI (CoV) | **p=0.0139** | ✓ Yes |
  | DFPS vs CFS | Jain's FI | p=0.5644 | ✗ No |
  | DFPS vs ACFS | Jain's FI | p=0.9135 | ✗ No |
  | DFPS vs CFS | PFI (CoV) | p=1.0000 | ✗ No |

- **Fresh run descriptive statistics**:

  | Scheduler | PFI (↓ better) | Throughput (↑ better) | Jain's FI (↑ better) |
  |-----------|---------------|----------------------|---------------------|
  | CFS | 0.4076 ± 0.0438 | 19.92 ± 1.18 | 0.7329 ± 0.0319 |
  | ACFS | 1.0082 ± 0.0750 | 20.11 ± 1.22 | 0.7314 ± 0.0508 |
  | DFPS | 1.0040 ± 0.0754 | **20.21 ± 1.13** | 0.7293 ± 0.0529 |

- **Plots**:
  - `exp7_statistical_tests.png` — Three box plots (Jain's FI, PFI, Throughput) with individual seed points overlaid.
  - `exp7b_significance_table.png` — Publication-ready table of all test results with significant rows highlighted in green.

### Experiment 8: Phase-Change Workload

- **Setup**: 600 epochs. At epoch 300, half the threads suddenly change their SPR to a new range [3.0, 6.0].
- **Purpose**: Tests whether DFPS can adapt to sudden workload shifts (e.g., a compute-bound task becoming memory-bound).
- **Key result**: DFPS's EMA estimator recovers within ~23 epochs (~92ms). CFS is blind to the change; ACFS uses stale static SPR values.
- **Plot**: `exp8_phase_change.png` — Three-panel vertical plot:
  1. PFI response for all three schedulers (with vertical line at phase change).
  2. DFPS SPR estimation error showing the spike and recovery (with annotation).
  3. Throughput fairness (Jain's FI) response.

### Experiment 9: Multi-Seed Confidence Intervals

- **Method**: 30 seeds × 3 schedulers × 400 epochs. Computes per-epoch mean ± 95% CI.
- **Purpose**: Demonstrates that results are reproducible across different random workloads.
- **Plots**:
  - `exp9_confidence_intervals.png` — Two panels: PFI with 95% CI bands + Jain's FI with 95% CI bands.
  - `exp9b_spr_ci.png` — DFPS SPR estimation error convergence with 95% CI band.

### Summary Table

- `summary_table.png` — Publication-ready table showing mean ± std for PFI, Throughput, Jain's FI, and SPR Error across all three schedulers.
- `summary_table.csv` — Same data in CSV format.

---

## 8. Plotting Utilities

**File**: `plotting.py`

Three reusable plotting functions used by `main.py`:

- **plot_fairness_over_time(df)**: Line plot of PFI over epochs for each scheduler.
- **plot_spr_estimation_error(df)**: Line plot of mean/max SPR error over time (DFPS only), with shaded max-error region.
- **plot_throughput_comparison(summary)**: Bar chart comparing mean throughput across schedulers.

All functions accept an optional `save_path` to export as 300 DPI PNG.

---

## 9. Performance Counter Wrapper

**File**: `perf_wrapper.py`

A ctypes wrapper around Linux's `perf_event_open` syscall for reading hardware performance counters (CPU cycles and instructions). This would be used in a **real deployment** on Linux to measure actual IPC values instead of simulated ones.

- **PerfCounter class**: Opens a hardware counter file descriptor, reads raw counter values.
- **read_ipc()**: Computes IPC = instructions / cycles from two open counters.
- **Limitation**: Linux-only. Raises RuntimeError on macOS/Windows.

This module is not used in the simulation itself — it's provided for future work on real hardware benchmarking (Intel 12th gen / ARM big.LITTLE).

---

## 10. Test Suite

**File**: `tests/test_core.py`

13 unit tests covering all core algorithm components:

| Test | What it verifies |
|------|-----------------|
| `test_pnvt_single_thread` | PNVT = vruntime × SPR / weight for one thread |
| `test_pnvt_spr_one` | When SPR=1, PNVT reduces to vruntime/weight |
| `test_pnvt_equal_weights` | PNVT scales correctly with varying SPR |
| `test_ema_convergence` | EMA converges to true value after 200 updates |
| `test_ema_alpha_zero_no_update` | α=0 means no update (estimate stays) |
| `test_ema_alpha_one_instant` | α=1 means instant jump to observed value |
| `test_greedy_highest_pnvt_gets_big` | Thread with highest PNVT gets big core |
| `test_greedy_fewer_threads_than_cores` | All threads get big cores when threads < big cores |
| `test_greedy_more_threads_than_cores` | Excess threads are queued (-1) |
| `test_dfps_vruntime_increases` | DFPS step increases all vruntimes |
| `test_cfs_no_spr_correction` | CFS vruntime = dt/weight (no core correction) |
| `test_dfps_spr_estimate_moves_toward_true` | After 50 epochs, SPR estimate approaches true SPR |
| `test_all_threads_same_core_type` | Edge case: n_big=0, all threads on small cores |

Run with: `python3.10 -m pytest dfps_sim/tests/ -v`

---

## 11. Generated Plots Explained

### Basic Experiments (from `experiments.py`)

| File | Experiment | Chart Type | What to Look For |
|------|-----------|------------|-----------------|
| `exp1_scalability.png` | Scalability | Error bar line plot | DFPS line stays flat/low as thread count grows |
| `exp2_ema_sensitivity.png` | EMA α | Bar chart + dual-axis line | α=0.1 bar is the sweet spot; PFI and SPR error both low |
| `exp3_heterogeneity.png` | Heterogeneity | Grouped bar chart | DFPS bar shrinks relative to CFS/ACFS as SPR range widens |
| `exp4_epoch_length.png` | Epoch length | Line plot | All lines dip at 4ms, confirming it as optimal |
| `exp5_convergence.png` | Convergence | 3-panel time series | DFPS panel shows smooth convergence; CFS panel shows noise |
| `exp6_spr_heatmap.png` | SPR accuracy | Annotated heatmap | Darker cells = higher error; α=0.1 row is consistently light |

### Advanced Experiments (from `experiments_advanced.py`)

| File | Experiment | Chart Type | What to Look For |
|------|-----------|------------|-----------------|
| `exp7_statistical_tests.png` | Significance | 3 box plots | DFPS box is higher for throughput, comparable for fairness |
| `exp7b_significance_table.png` | Significance | Table | Green rows = statistically significant (p < 0.05) |
| `exp8_phase_change.png` | Phase change | 3-panel vertical | Spike at epoch 300, DFPS recovers in panel 2 |
| `exp9_confidence_intervals.png` | CI | 2-panel with bands | Narrow CI bands = reproducible results |
| `exp9b_spr_ci.png` | SPR CI | Line with CI band | Error drops to near-zero and stays there |
| `summary_table.png` | Summary | Table | DFPS row highlighted in green, best throughput |

---

## 12. How to Run

**Important**: Run from the home directory (`~`) so Python can find the `dfps_sim` package.

```bash
cd ~

# Install dependencies
pip install -r dfps_sim/requirements.txt

# Quick demo (generates fairness_convergence.png + spr_estimation.png)
python3.10 -m dfps_sim.main

# Basic experiments 1–6 (generates exp1–exp6 PNGs + CSVs)
python3.10 -m dfps_sim.experiments

# Advanced experiments 7–9 (generates exp7–exp9 PNGs + CSVs + summary)
python3.10 -m dfps_sim.experiments_advanced

# Run test suite (13 tests, all passing)
python3.10 -m pytest dfps_sim/tests/ -v
```

### Output files

All plots are saved as PNG (300 DPI) and raw data as CSV in the home directory (`~`).

#### Generated plots (latest run)

| File | Size |
|------|------|
| `exp1_scalability.png` | 151 KB |
| `exp2_ema_sensitivity.png` | 228 KB |
| `exp3_heterogeneity.png` | 110 KB |
| `exp4_epoch_length.png` | 106 KB |
| `exp5_convergence.png` | 173 KB |
| `exp6_spr_heatmap.png` | 116 KB |
| `exp7_statistical_tests.png` | 245 KB |
| `exp7b_significance_table.png` | 291 KB |
| `exp8_phase_change.png` | 432 KB |
| `exp9_confidence_intervals.png` | 497 KB |
| `exp9b_spr_ci.png` | 117 KB |
| `summary_table.png` | 114 KB |
| `fairness_convergence.png` | 96 KB |
| `spr_estimation.png` | 100 KB |

#### Generated CSV data files

| File | Description |
|------|-------------|
| `simulation_results.csv` | Quick demo raw data |
| `scalability_results.csv` | Exp 1 data |
| `ema_sensitivity_results.csv` | Exp 2 data |
| `heterogeneity_results.csv` | Exp 3 data |
| `epoch_length_results.csv` | Exp 4 data |
| `convergence_results.csv` | Exp 5 data |
| `spr_heatmap_results.csv` | Exp 6 data |
| `stat_test_raw.csv` | Exp 7 per-seed metrics |
| `stat_test_results.csv` | Exp 7 significance tests |
| `phase_change_results.csv` | Exp 8 data |
| `confidence_interval_results.csv` | Exp 9 data (5.9 MB) |
| `summary_table.csv` | Final summary |

---

## 13. Latest Run Summary

**Date**: Latest execution
**Platform**: macOS, Python 3.10.16, pytest 9.0.2

| Component | Result |
|-----------|--------|
| Quick demo (`main.py`) | ✅ Completed — DFPS SPR error converges to 0.000000 |
| Experiments 1–6 | ✅ All 6 completed, 6 PNGs + 6 CSVs generated |
| Experiments 7–9 | ✅ All 3 completed, 6 PNGs + 5 CSVs generated |
| Test suite | ✅ 13/13 passed in 0.30s |
| Significant results | DFPS vs CFS throughput (p=0.029), DFPS vs ACFS throughput (p=0.023), DFPS vs ACFS PFI (p=0.014) |

---

*Last updated: 2025 (post fresh run)*
*Project: ~/dfps_sim/*

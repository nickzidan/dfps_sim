# DFPS — Dynamic Fair Performance Scheduler

A discrete-event simulation comparing three CPU schedulers on heterogeneous (big.LITTLE) processors.

## Schedulers

| Scheduler | Description |
|-----------|-------------|
| **CFS** | Linux's Completely Fair Scheduler — ignores core asymmetry |
| **ACFS** | Asymmetry-Corrected CFS — static SPR, never adapts |
| **DFPS** | Dynamic Fair Performance Scheduler — learns SPR via EMA, assigns by PNVT |

## Key Results (30 seeds, 32 threads, 4+4 cores)

| Scheduler | PFI (↓ better) | Throughput (↑ better) | Jain's FI (↑ better) |
|-----------|---------------|----------------------|---------------------|
| CFS | 0.408 ± 0.044 | 19.92 ± 1.18 | 0.733 ± 0.032 |
| ACFS | 1.008 ± 0.075 | 20.11 ± 1.22 | 0.731 ± 0.051 |
| **DFPS** | **1.004 ± 0.075** | **20.21 ± 1.13** | **0.729 ± 0.053** |

DFPS achieves significantly higher throughput (p=0.029 vs CFS, p=0.023 vs ACFS).

## Quick Start

```bash
cd ~
pip install -r dfps_sim/requirements.txt

# Quick demo
python3.10 -m dfps_sim.main

# All experiments (1–6)
python3.10 -m dfps_sim.experiments

# Advanced experiments (7–9, statistical tests)
python3.10 -m dfps_sim.experiments_advanced

# Tests
python3.10 -m pytest dfps_sim/tests/ -v
```

## Project Structure

```
dfps_sim/
├── core.py                  → PNVT, EMA, greedy assignment, 3 schedulers
├── simulation.py            → SimPy discrete-event engine
├── experiments.py           → Experiments 1–6 (parameter sweeps)
├── experiments_advanced.py  → Experiments 7–9 (statistical significance)
├── plotting.py              → Publication-quality chart generation
├── perf_wrapper.py          → Linux PMU counter interface (future work)
├── main.py                  → Quick demo
├── tests/test_core.py       → 13 unit tests
├── requirements.txt         → Dependencies
└── docs/
    ├── PROJECT_DOCUMENTATION.md  → Full technical documentation
    └── THESIS_EXPLANATION.md     → Plain-English thesis summary
```

## Core Algorithm

```
PNVT_i = vruntime_i × spr_estimate_i / weight_i
spr_estimate_new = α × observed + (1 - α) × current    (α = 0.1)
```

Thread with highest PNVT → assigned to big core (greedy assignment).

## Documentation

See [`docs/PROJECT_DOCUMENTATION.md`](docs/PROJECT_DOCUMENTATION.md) for full details.

## License

Academic use — thesis project.

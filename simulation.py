"""SimPy discrete-event simulation for DFPS, CFS, and ACFS on a heterogeneous processor."""

import simpy
import numpy as np
import pandas as pd
from dataclasses import dataclass
from .core import DFPSScheduler, CFSScheduler, ACFSScheduler, ThreadState


@dataclass
class SimConfig:
    n_big: int = 4
    n_small: int = 4
    n_threads: int = 8
    n_epochs: int = 250
    dt: float = 4e-3  # 4ms epoch
    ema_alpha: float = 0.1
    scheduler_type: str = "dfps"  # "dfps", "cfs", or "acfs"
    # Workload generation params
    spr_range: tuple = (1.2, 3.0)
    weight_range: tuple = (0.5, 2.0)
    seed: int = 42
    # Phase-change support: at this epoch, half the threads flip their SPR
    phase_change_epoch: int | None = None
    phase_change_spr_range: tuple = (1.5, 4.0)


def _make_threads(cfg: SimConfig, rng: np.random.Generator) -> list[ThreadState]:
    threads = []
    for tid in range(cfg.n_threads):
        spr = rng.uniform(*cfg.spr_range)
        ipc_big = rng.uniform(0.8, 2.0)
        ipc_small = ipc_big / spr
        threads.append(ThreadState(
            tid=tid,
            weight=rng.uniform(*cfg.weight_range),
            spr=spr,
            ipc_big=ipc_big,
            ipc_small=ipc_small,
            spr_estimate=1.0,  # cold start
        ))
    return threads


def _make_scheduler(cfg: SimConfig):
    kw = dict(n_big=cfg.n_big, n_small=cfg.n_small, dt=cfg.dt)
    if cfg.scheduler_type == "dfps":
        return DFPSScheduler(**kw, ema_alpha=cfg.ema_alpha)
    elif cfg.scheduler_type == "acfs":
        return ACFSScheduler(**kw)
    return CFSScheduler(**kw)


def _apply_phase_change(threads, cfg, rng):
    """Flip SPR for half the threads to simulate a workload phase change."""
    n_change = len(threads) // 2
    for t in threads[:n_change]:
        new_spr = rng.uniform(*cfg.phase_change_spr_range)
        t.spr = new_spr
        t.ipc_small = t.ipc_big / new_spr


def _scheduler_process(env: simpy.Environment, scheduler, threads, cores, records,
                       cfg=None, rng=None):
    """Periodic scheduler that fires every dt."""
    phase_changed = False
    n_big = cfg.n_big if cfg else 4

    while True:
        # Trigger phase change at the specified epoch
        if (cfg and cfg.phase_change_epoch and not phase_changed
                and scheduler.epoch >= cfg.phase_change_epoch):
            _apply_phase_change(threads, cfg, rng)
            phase_changed = True

        threads = scheduler.step(threads)

        # Model actual throughput: threads on big cores get full IPC,
        # threads on small cores get reduced IPC based on their SPR
        throughputs = []
        for t in threads:
            is_big = 0 <= t.assigned_core_id < n_big
            throughputs.append(t.ipc_big if is_big else t.ipc_small)
        total_throughput = sum(throughputs)

        # Record per-epoch metrics
        vruntimes = np.array([t.vruntime for t in threads])
        pfi = np.std(vruntimes) / np.mean(vruntimes) if np.mean(vruntimes) > 0 else 0.0
        spr_errors = [abs(t.spr_estimate - t.spr) / t.spr for t in threads]

        # Throughput fairness (Jain's fairness index)
        tp_arr = np.array(throughputs)
        tp_fairness = (np.sum(tp_arr) ** 2) / (len(tp_arr) * np.sum(tp_arr ** 2)) if len(tp_arr) > 0 else 1.0

        records.append({
            "epoch": scheduler.epoch,
            "time": env.now,
            "mean_vruntime": float(np.mean(vruntimes)),
            "std_vruntime": float(np.std(vruntimes)),
            "pfi": pfi,  # Performance Fairness Index (lower = fairer)
            "mean_spr_error": float(np.mean(spr_errors)),
            "max_spr_error": float(np.max(spr_errors)),
            "total_throughput": float(total_throughput),
            "throughput_fairness": float(tp_fairness),
        })

        yield env.timeout(scheduler.dt)


def run_simulation(cfg: SimConfig | None = None) -> pd.DataFrame:
    """Run a full DFPS/CFS/ACFS simulation and return per-epoch metrics as a DataFrame."""
    if cfg is None:
        cfg = SimConfig()

    rng = np.random.default_rng(cfg.seed)
    threads = _make_threads(cfg, rng)
    scheduler = _make_scheduler(cfg)

    # SimPy environment with core resources
    env = simpy.Environment()
    cores = {
        **{i: simpy.Resource(env, capacity=1) for i in range(cfg.n_big)},
        **{cfg.n_big + i: simpy.Resource(env, capacity=1) for i in range(cfg.n_small)},
    }

    records: list[dict] = []
    env.process(_scheduler_process(env, scheduler, threads, cores, records,
                                   cfg=cfg, rng=rng))
    env.run(until=cfg.n_epochs * cfg.dt)

    df = pd.DataFrame(records)
    df["scheduler"] = cfg.scheduler_type
    return df


def compare_schedulers(base_cfg: SimConfig | None = None) -> pd.DataFrame:
    """Run all three schedulers under identical conditions and return combined results."""
    if base_cfg is None:
        base_cfg = SimConfig()

    frames = []
    for stype in ("cfs", "acfs", "dfps"):
        cfg = SimConfig(**{**base_cfg.__dict__, "scheduler_type": stype})
        frames.append(run_simulation(cfg))
    return pd.concat(frames, ignore_index=True)

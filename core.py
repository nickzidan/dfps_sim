"""DFPS core algorithm: PNVT computation, EMA-based SPR estimation, and greedy assignment."""

import numpy as np
from dataclasses import dataclass, field


@dataclass
class CoreCluster:
    core_type: str  # "big" or "small"
    count: int
    capacity: float  # relative IPC capacity (big=1.0, small < 1.0)


@dataclass
class ThreadState:
    tid: int
    weight: float = 1.0
    spr: float = 1.0  # true speed ratio (big_ipc / small_ipc)
    ipc_big: float = 1.0
    ipc_small: float = 0.5
    vruntime: float = 0.0
    assigned_core_type: str = "big"
    assigned_core_id: int = 0
    # EMA estimator state
    spr_estimate: float = 1.0
    ema_alpha: float = 0.1


def compute_pnvt(vruntimes: np.ndarray, weights: np.ndarray, spr_estimates: np.ndarray) -> np.ndarray:
    """Compute Performance-Normalised Virtual Time for each thread.

    PNVT_i = vruntime_i * spr_estimate_i / weight_i
    """
    return vruntimes * spr_estimates / weights


def update_spr_ema(current_estimate: np.ndarray, observed_spr: np.ndarray, alpha: float = 0.1) -> np.ndarray:
    """Update SPR estimates using Exponential Moving Average.

    spr_est_new = alpha * observed + (1 - alpha) * current
    """
    return alpha * observed_spr + (1.0 - alpha) * current_estimate


def greedy_assignment(
    pnvt: np.ndarray,
    n_big: int,
    n_small: int,
) -> np.ndarray:
    """Phase 2: Assign threads to cores greedily by PNVT.

    Threads with highest PNVT (most behind in fair progress) get big cores.
    Returns array of core_ids: [0..n_big-1] = big, [n_big..n_big+n_small-1] = small.
    """
    m = len(pnvt)
    total_cores = n_big + n_small
    assignments = np.full(m, -1, dtype=np.int32)

    # Sort threads by PNVT descending — highest deficit gets big core
    order = np.argsort(-pnvt)

    for rank, tid in enumerate(order):
        if rank < min(n_big, m):
            assignments[tid] = rank  # big core id
        elif rank < min(total_cores, m):
            assignments[tid] = rank - n_big + n_big  # small core id (offset)
        # threads beyond total_cores remain unassigned (-1) — queued

    return assignments


def _round_robin_assignment(m: int, n_big: int, n_small: int) -> np.ndarray:
    """Simple round-robin: distribute threads across cores without SPR awareness."""
    total_cores = n_big + n_small
    assignments = np.full(m, -1, dtype=np.int32)
    for i in range(min(m, total_cores)):
        assignments[i] = i % total_cores
    return assignments


def _vruntime_assignment(vruntimes: np.ndarray, weights: np.ndarray,
                         n_big: int, n_small: int) -> np.ndarray:
    """ACFS assignment: highest vruntime/weight gets big core (no SPR in ranking)."""
    m = len(vruntimes)
    total_cores = n_big + n_small
    assignments = np.full(m, -1, dtype=np.int32)
    priority = vruntimes / weights
    order = np.argsort(-priority)
    for rank, tid in enumerate(order):
        if rank < min(n_big, m):
            assignments[tid] = rank
        elif rank < min(total_cores, m):
            assignments[tid] = n_big + (rank - n_big)
    return assignments


class _BaseScheduler:
    """Shared state for all scheduler variants."""

    def __init__(self, n_big: int = 4, n_small: int = 4, dt: float = 4e-3):
        self.n_big = n_big
        self.n_small = n_small
        self.dt = dt  # epoch length in seconds
        self.epoch = 0

    def _is_big(self, core_id: int) -> bool:
        return 0 <= core_id < self.n_big

    def _apply_assignments(self, threads, assignments):
        for i, t in enumerate(threads):
            t.assigned_core_id = int(assignments[i])
            t.assigned_core_type = "big" if self._is_big(assignments[i]) else "small"


class DFPSScheduler(_BaseScheduler):
    """Dynamic Fair Performance Scheduler (Algorithm 1)."""

    def __init__(self, n_big=4, n_small=4, dt=4e-3, ema_alpha=0.1):
        super().__init__(n_big, n_small, dt)
        self.ema_alpha = ema_alpha

    def step(self, threads: list[ThreadState]) -> list[ThreadState]:
        """Execute one scheduling epoch."""
        m = len(threads)
        if m == 0:
            self.epoch += 1
            return threads

        # Phase 1: update vruntime with SPR correction
        for t in threads:
            capacity = 1.0 if self._is_big(t.assigned_core_id) else (1.0 / t.spr if t.spr > 0 else 1.0)
            t.vruntime += self.dt * capacity / t.weight

        # Update SPR estimates via EMA (observed from IPC ratio)
        spr_est = np.array([t.spr_estimate for t in threads])
        observed_spr = np.array([t.ipc_big / t.ipc_small if t.ipc_small > 0 else 1.0 for t in threads])
        new_spr_est = update_spr_ema(spr_est, observed_spr, self.ema_alpha)
        for i, t in enumerate(threads):
            t.spr_estimate = float(new_spr_est[i])

        # Phase 2: greedy assignment by PNVT
        vruntimes = np.array([t.vruntime for t in threads])
        weights = np.array([t.weight for t in threads])
        spr_est = np.array([t.spr_estimate for t in threads])
        pnvt = compute_pnvt(vruntimes, weights, spr_est)
        assignments = greedy_assignment(pnvt, self.n_big, self.n_small)
        self._apply_assignments(threads, assignments)

        self.epoch += 1
        return threads


class CFSScheduler(_BaseScheduler):
    """CFS baseline: vruntime without SPR correction, round-robin core assignment."""

    def step(self, threads: list[ThreadState]) -> list[ThreadState]:
        m = len(threads)
        if m == 0:
            self.epoch += 1
            return threads

        # No SPR correction — all cores treated as equal
        for t in threads:
            t.vruntime += self.dt / t.weight

        # Round-robin assignment (SPR-unaware, rotates each epoch)
        total_cores = self.n_big + self.n_small
        assignments = np.full(m, -1, dtype=np.int32)
        for i in range(min(m, total_cores)):
            assignments[i] = (i + self.epoch) % total_cores
        self._apply_assignments(threads, assignments)

        self.epoch += 1
        return threads


class ACFSScheduler(_BaseScheduler):
    """Asymmetry-Corrected CFS: static capacity factor, vruntime-based assignment."""

    def step(self, threads: list[ThreadState]) -> list[ThreadState]:
        m = len(threads)
        if m == 0:
            self.epoch += 1
            return threads

        # vruntime with static capacity correction
        for t in threads:
            c_core = 1.0 if self._is_big(t.assigned_core_id) else (1.0 / t.spr if t.spr > 0 else 1.0)
            t.vruntime += self.dt * c_core / t.weight

        # Assignment by vruntime/weight (no SPR in ranking — just raw vruntime priority)
        vruntimes = np.array([t.vruntime for t in threads])
        weights = np.array([t.weight for t in threads])
        assignments = _vruntime_assignment(vruntimes, weights, self.n_big, self.n_small)
        self._apply_assignments(threads, assignments)

        self.epoch += 1
        return threads

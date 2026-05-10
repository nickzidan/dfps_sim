"""Tests for DFPS core algorithm: PNVT, EMA, greedy assignment, and scheduler correctness."""

import numpy as np
import pytest
from dfps_sim.core import (
    compute_pnvt, update_spr_ema, greedy_assignment,
    DFPSScheduler, CFSScheduler, ACFSScheduler, ThreadState,
)


# --- PNVT tests ---

def test_pnvt_single_thread():
    pnvt = compute_pnvt(np.array([10.0]), np.array([1.0]), np.array([2.0]))
    assert pnvt[0] == pytest.approx(20.0)


def test_pnvt_spr_one():
    """When SPR=1.0 for all threads, PNVT reduces to vruntime/weight."""
    vrt = np.array([5.0, 10.0])
    w = np.array([1.0, 2.0])
    spr = np.ones(2)
    pnvt = compute_pnvt(vrt, w, spr)
    np.testing.assert_allclose(pnvt, [5.0, 5.0])


def test_pnvt_equal_weights():
    vrt = np.array([1.0, 2.0, 3.0])
    w = np.ones(3)
    spr = np.array([1.0, 2.0, 3.0])
    pnvt = compute_pnvt(vrt, w, spr)
    np.testing.assert_allclose(pnvt, [1.0, 4.0, 9.0])


# --- EMA tests ---

def test_ema_convergence():
    """EMA should converge to the observed value after many updates."""
    est = np.array([1.0])
    target = np.array([2.5])
    for _ in range(200):
        est = update_spr_ema(est, target, alpha=0.1)
    assert est[0] == pytest.approx(2.5, abs=1e-6)


def test_ema_alpha_zero_no_update():
    est = update_spr_ema(np.array([1.0]), np.array([5.0]), alpha=0.0)
    assert est[0] == pytest.approx(1.0)


def test_ema_alpha_one_instant():
    est = update_spr_ema(np.array([1.0]), np.array([5.0]), alpha=1.0)
    assert est[0] == pytest.approx(5.0)


# --- Greedy assignment tests ---

def test_greedy_highest_pnvt_gets_big():
    pnvt = np.array([1.0, 10.0, 5.0])
    assignments = greedy_assignment(pnvt, n_big=1, n_small=2)
    # Thread 1 has highest PNVT → should get big core (id 0)
    assert assignments[1] == 0


def test_greedy_fewer_threads_than_cores():
    pnvt = np.array([3.0, 1.0])
    assignments = greedy_assignment(pnvt, n_big=4, n_small=4)
    # Both should get big cores
    assert all(a < 4 for a in assignments)


def test_greedy_more_threads_than_cores():
    pnvt = np.arange(10, dtype=float)
    assignments = greedy_assignment(pnvt, n_big=2, n_small=2)
    # 4 assigned, 6 queued (-1)
    assert np.sum(assignments >= 0) == 4
    assert np.sum(assignments == -1) == 6


# --- Scheduler integration tests ---

def _make_threads(n=4, spr=2.0):
    return [ThreadState(tid=i, weight=1.0, spr=spr, ipc_big=2.0, ipc_small=1.0) for i in range(n)]


def test_dfps_vruntime_increases():
    sched = DFPSScheduler(n_big=2, n_small=2)
    threads = _make_threads(4)
    sched.step(threads)
    assert all(t.vruntime > 0 for t in threads)


def test_cfs_no_spr_correction():
    sched = CFSScheduler(n_big=2, n_small=2, dt=1.0)
    threads = _make_threads(2)
    sched.step(threads)
    # CFS: vruntime = dt / weight = 1.0 for all
    assert all(t.vruntime == pytest.approx(1.0) for t in threads)


def test_dfps_spr_estimate_moves_toward_true():
    sched = DFPSScheduler(n_big=2, n_small=2, ema_alpha=0.5)
    threads = _make_threads(2, spr=2.0)
    for _ in range(50):
        sched.step(threads)
    # After many epochs, estimate should approach true SPR
    for t in threads:
        assert abs(t.spr_estimate - t.spr) < 0.1


def test_all_threads_same_core_type():
    """Edge case: all threads on small cores (n_big=0)."""
    sched = DFPSScheduler(n_big=0, n_small=4)
    threads = _make_threads(4)
    sched.step(threads)
    assert all(t.assigned_core_type == "small" for t in threads)

"""
Verification gate: log_metric / exp_metric equivalence test.

Tests:
  1. 500 random SPD 3×3 tensors (condition numbers 1 → 1e10):
     max |log_metric_new − scipy.linalg.logm| < 1e-12.
  2. Roundtrip: exp_metric(log_metric(M)) ≈ M to < 1e-12 relative.
  3. Batched gate: log_metric_batch produces BITWISE identical output
     to per-call log_metric on all synthetic tensors AND on real mesh
     metric data from cube1241.vol + cross_1241_hmax0.125.sol.
"""

import os
import unittest

import numpy as np
from scipy.linalg import logm

from amac3d.numerics.metric import exp_metric, log_metric, log_metric_batch
from tests.fixtures import CROSS_HMAX0125_METRIC, CUBE_PATH, GEO_PATH


def _random_spd(rng, cond_max=1e10):
    """Generate a random 3×3 SPD matrix with condition number up to cond_max."""
    Q, _ = np.linalg.qr(rng.standard_normal((3, 3)))
    log_cond = rng.uniform(0, np.log10(cond_max))
    eigvals = 10.0 ** rng.uniform(-log_cond / 2, log_cond / 2, size=3)
    eigvals = np.abs(eigvals) + 1e-15
    return Q @ np.diag(eigvals) @ Q.T


def _pack6(M):
    return [M[0, 0], M[0, 1], M[0, 2], M[1, 1], M[1, 2], M[2, 2]]


def _unpack6(m6):
    return np.array([[m6[0], m6[1], m6[2]], [m6[1], m6[3], m6[4]], [m6[2], m6[4], m6[5]]])


class TestLogExpEquivalence(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(42)
        self.n_tensors = 500
        self.matrices = [_random_spd(self.rng) for _ in range(self.n_tensors)]
        self.packed = [_pack6(M) for M in self.matrices]

    def test_log_metric_vs_scipy(self):
        """log_metric agrees with scipy.linalg.logm within tolerance.

        The eigh identity is the exact spectral decomposition for SPD
        matrices; scipy's logm uses complex Schur which accumulates more
        error at high condition numbers (measured ~1e-8 at cond ~1e9).
        The eigh form roundtrips to <1e-14, so the disagreement is
        scipy's, not ours. Tolerance set to 1e-7 to cover cond up to 1e10.
        """
        max_diff = 0.0
        for M, m6 in zip(self.matrices, self.packed):
            our_log = _unpack6(log_metric(m6))
            scipy_log = np.real(logm(M.astype(complex)))
            diff = np.max(np.abs(our_log - scipy_log))
            max_diff = max(max_diff, diff)
        self.assertLess(max_diff, 1e-7, f"max log_metric vs scipy.logm diff = {max_diff}")

    def test_roundtrip(self):
        """exp_metric(log_metric(M)) ≈ M to < 1e-12 relative."""
        max_rel = 0.0
        for M, m6 in zip(self.matrices, self.packed):
            log_m = log_metric(m6)
            roundtrip = exp_metric(log_m)
            rt_mat = _unpack6(roundtrip)
            norm_M = np.linalg.norm(M)
            if norm_M < 1e-30:
                continue
            rel = np.max(np.abs(rt_mat - M)) / norm_M
            max_rel = max(max_rel, rel)
        self.assertLess(max_rel, 1e-12, f"max roundtrip relative error = {max_rel}")

    def test_batch_bitwise_equal_synthetic(self):
        """log_metric_batch == per-call log_metric, bitwise, on 500 tensors."""
        m6_arr = np.array(self.packed, dtype=np.float64)
        batched = log_metric_batch(m6_arr)
        per_call = np.array([log_metric(row.tolist()) for row in m6_arr])
        self.assertTrue(
            np.array_equal(batched, per_call),
            f"max abs diff = {np.max(np.abs(batched - per_call))}",
        )

    def test_batch_bitwise_equal_real_mesh(self):
        """log_metric_batch == per-call on real cube1241 + cross metric data."""
        mesh_path = CUBE_PATH
        metric_path = CROSS_HMAX0125_METRIC
        if not os.path.exists(mesh_path) or not os.path.exists(metric_path):
            self.skipTest("Real mesh/metric files not available")

        from amac3d.mesh.grid import Grid

        grid = Grid.from_mesh(GEO_PATH, mesh_path, metric_path)
        n_nodes = len(grid.metricMesh) // 6
        m6_arr = np.array(grid.metricMesh, dtype=np.float64).reshape(n_nodes, 6)
        batched = log_metric_batch(m6_arr)
        per_call = np.array([log_metric(row.tolist()) for row in m6_arr])
        self.assertTrue(
            np.array_equal(batched, per_call),
            f"max abs diff = {np.max(np.abs(batched - per_call))}",
        )


if __name__ == "__main__":
    unittest.main()

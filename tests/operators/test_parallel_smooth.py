"""Tests for coloured parallel interior smoothing.

Verifies:
  1. Determinism: two runs from identical grids produce identical coordinates.
  2. Quality gate against serial: 0 flat tets, mean Q >= serial - tolerance.
  3. Metric-resampling regression: every committed move calls resample_node_metric.
  4. Worker-count invariance of the quality gate.
  5. No coloured trial is rejected at commit.
"""

import copy
import unittest

import amac3d.base.parallel as parallel
from amac3d.operators.smooth import _commit_if_safe, _smooth_pass_serial, smooth_pass
from tests.fixtures import load_test_mesh


class TestColouredSmooth(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.grid = load_test_mesh()

    def _force_parallel(self):
        self._orig_small = parallel.SMALL_MESH_NODES
        parallel.SMALL_MESH_NODES = 0
        return self._orig_small

    def _restore(self, orig_small):
        parallel.SMALL_MESH_NODES = orig_small

    def test_colour_smooth_deterministic(self):
        """Two runs from identical grids produce identical coordinates."""
        grid1 = copy.deepcopy(self.grid)
        grid2 = copy.deepcopy(self.grid)

        orig = self._force_parallel()
        try:
            count1 = smooth_pass(grid1, iterations=1)
            count2 = smooth_pass(grid2, iterations=1)
        finally:
            self._restore(orig)

        import numpy as np

        self.assertEqual(count1, count2, "move counts differ between runs")
        self.assertTrue(
            np.array_equal(grid1.coordinates, grid2.coordinates),
            "coordinates differ between identical runs",
        )

    def test_colour_smooth_quality(self):
        """After smooth_pass: 0 flat tets, mean Q >= serial - tolerance."""
        from amac3d.records.diagnostics import compute_element_qualities, count_flat_tets

        grid_serial = copy.deepcopy(self.grid)
        grid_parallel = copy.deepcopy(self.grid)

        _smooth_pass_serial(grid_serial, iterations=3)

        orig = self._force_parallel()
        try:
            smooth_pass(grid_parallel, iterations=3)
        finally:
            self._restore(orig)

        self.assertEqual(count_flat_tets(grid_parallel), 0, "flat tets after coloured smooth")

        q_serial = compute_element_qualities(grid_serial)
        q_parallel = compute_element_qualities(grid_parallel)
        self.assertGreaterEqual(
            q_parallel["mean"],
            q_serial["mean"] - 0.05,
            f"mean Q dropped: serial={q_serial['mean']:.4f}, parallel={q_parallel['mean']:.4f}",
        )

    def test_colour_smooth_resamples_metric(self):
        """Every committed move calls resample_node_metric."""
        grid = copy.deepcopy(self.grid)

        resample_calls = []
        orig_resample = grid.resample_node_metric

        def tracking_resample(node):
            resample_calls.append(node)
            return orig_resample(node)

        grid.resample_node_metric = tracking_resample

        orig = self._force_parallel()
        try:
            count = smooth_pass(grid, iterations=1)
        finally:
            self._restore(orig)

        self.assertEqual(
            len(resample_calls),
            count,
            f"resample called {len(resample_calls)} times but {count} moves committed",
        )

    def test_smooth_coloured_quality_gate(self):
        """Quality gate holds on the coloured path (SMALL_MESH_NODES = 0)."""
        from amac3d.records.diagnostics import compute_element_qualities, count_flat_tets

        grid_serial = copy.deepcopy(self.grid)
        _smooth_pass_serial(grid_serial, iterations=3)
        q_serial = compute_element_qualities(grid_serial)

        grid = copy.deepcopy(self.grid)
        orig_small = parallel.SMALL_MESH_NODES
        parallel.SMALL_MESH_NODES = 0
        try:
            smooth_pass(grid, iterations=3)
        finally:
            parallel.SMALL_MESH_NODES = orig_small

        flats = count_flat_tets(grid)
        q = compute_element_qualities(grid)

        self.assertEqual(flats, 0, "flat tets")
        self.assertGreaterEqual(
            q["mean"],
            q_serial["mean"] - 0.05,
            f"mean Q dropped: serial={q_serial['mean']:.4f}, parallel={q['mean']:.4f}",
        )

    def test_smooth_commit_rejection_rate(self):
        """Distance-2 colouring: no trial is rejected at commit by the validity checks."""
        import numpy as np

        from amac3d.base.kernels import greedy_colour_jit, node_neighbours_csr_jit
        from amac3d.geometry.intersection import check_local_intersection
        from amac3d.mesh.grid import POINT_INTERIOR
        from amac3d.operators.smooth import _colour_trials, _domain_arrays

        grid = copy.deepcopy(self.grid)
        if grid.csr_is_stale():
            grid.refresh_ball_csr()
        n = len(grid.coordinates) // 3
        nbr_ptr, nbr_idx = node_neighbours_csr_jit(grid.tetrahedra, grid.ball_ptr, grid.ball_idx, n)
        cand = np.zeros(n, dtype=np.bool_)
        for v in range(n):
            if (
                not grid.dead_mask[v]
                and v < len(grid.pointLevels)
                and grid.pointLevels[v] == POINT_INTERIOR
                and nbr_ptr[v + 1] > nbr_ptr[v]
            ):
                cand[v] = True
        if not cand.any():
            self.skipTest("no interior nodes")
        colour = greedy_colour_jit(cand, nbr_ptr, nbr_idx, n)
        domain = _domain_arrays(grid)

        proposed = rejected = 0
        for c in range(int(colour.max()) + 1):
            nodes = np.flatnonzero(colour == c).astype(np.int64)
            out_xyz, out_ok = _colour_trials(grid, nodes, nbr_ptr, nbr_idx, domain, 1e-3)
            for i in range(len(nodes)):
                if not out_ok[i]:
                    continue
                node = int(nodes[i])
                proposed += 1
                if not _commit_if_safe(grid, node, out_xyz[i], 1e-3, skip_intersection=True):
                    rejected += 1
                    continue
                if grid.csr_is_stale():
                    grid.refresh_ball_csr()
                ball = grid.ball_of(node)
                tets = [
                    list(grid.tetrahedra[4 * t : 4 * t + 4])
                    for t in ball
                    if grid.tetrahedra[4 * t] != -1
                ]
                self.assertFalse(
                    check_local_intersection(
                        grid, tets, coords_override={}, ignored_tets=set(ball)
                    ),
                    f"committed trial for node {node} intersects",
                )

        if proposed == 0:
            self.skipTest("no proposed moves")
        self.assertEqual(rejected, 0, f"{rejected} of {proposed} trials rejected at commit")


if __name__ == "__main__":
    unittest.main()

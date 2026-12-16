"""Tests for the coloured thread-parallel interior smoothing.

Verifies:
  1. The node neighbour CSR equals sorted(nodes_around_node) for every live node.
  2. The greedy distance-2 colouring colours every candidate and never gives
     candidates within graph distance 2 the same colour.
  3. Thread-count invariance: bit-identical coordinates and metrics.
  4. Quality gate against serial: 0 flat tets, no negative volume, mean Q near serial.
  5. smooth_pass equals the serial pass below parallel.SMALL_MESH_NODES
     interior nodes and the coloured pass at or above it, at any worker count.
"""

import copy
import unittest

import numba
import numpy as np

import amac3d.base.parallel as parallel
from amac3d.base.kernels import greedy_colour_jit, node_neighbours_csr_jit
from amac3d.operators.smooth import _smooth_pass_coloured, _smooth_pass_serial, smooth_pass
from amac3d.topology.cavity import nodes_around_node
from tests.fixtures import load_test_mesh


def _interior_candidates(grid):
    from amac3d.mesh.grid import POINT_INTERIOR

    n = len(grid.coordinates) // 3
    cand = np.zeros(n, dtype=np.bool_)
    for v in range(n):
        if not grid.dead_mask[v] and grid.pointLevels[v] == POINT_INTERIOR:
            cand[v] = True
    return cand


class TestSmoothColoured(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.grid = load_test_mesh()
        g = cls.grid
        if g.csr_is_stale():
            g.refresh_ball_csr()
        cls.n = len(g.coordinates) // 3
        cls.nbr_ptr, cls.nbr_idx = node_neighbours_csr_jit(
            g.tetrahedra, g.ball_ptr, g.ball_idx, cls.n
        )

    def test_neighbour_csr_matches_nodes_around_node(self):
        g = self.grid
        for v in range(self.n):
            if g.dead_mask[v]:
                continue
            got = list(self.nbr_idx[self.nbr_ptr[v] : self.nbr_ptr[v + 1]])
            self.assertEqual(got, sorted(nodes_around_node(g, v)), f"node {v}")

    def test_colouring_is_proper(self):
        cand = _interior_candidates(self.grid)
        self.assertTrue(cand.any())
        colour = greedy_colour_jit(cand, self.nbr_ptr, self.nbr_idx, self.n)
        self.assertTrue(np.all(colour[cand] >= 0))
        self.assertTrue(np.all(colour[~cand] == -1))
        for v in np.flatnonzero(cand):
            ring = set()
            for u in self.nbr_idx[self.nbr_ptr[v] : self.nbr_ptr[v + 1]]:
                ring.add(int(u))
                ring.update(int(w) for w in self.nbr_idx[self.nbr_ptr[u] : self.nbr_ptr[u + 1]])
            ring.discard(int(v))
            for u in ring:
                if cand[u]:
                    self.assertNotEqual(colour[v], colour[u], f"{v}-{u}")

    def test_thread_count_invariance(self):
        orig = numba.get_num_threads()
        results = []
        try:
            for nt in (1, min(4, numba.config.NUMBA_NUM_THREADS)):
                numba.set_num_threads(nt)
                g = copy.deepcopy(self.grid)
                moves = _smooth_pass_coloured(g, iterations=2, verbose=False)
                results.append((moves, g))
        finally:
            numba.set_num_threads(orig)
        self.assertEqual(results[0][0], results[1][0])
        self.assertTrue(np.array_equal(results[0][1].coordinates, results[1][1].coordinates))
        self.assertTrue(np.array_equal(results[0][1].metricMesh, results[1][1].metricMesh))

    def test_quality_gate(self):
        from amac3d.numerics.metric import signed_volume
        from amac3d.records.diagnostics import compute_element_qualities, count_flat_tets

        g = copy.deepcopy(self.grid)
        g_serial = copy.deepcopy(self.grid)
        moves = _smooth_pass_coloured(g, iterations=3, verbose=False)
        _smooth_pass_serial(g_serial, iterations=3, verbose=False)

        self.assertGreater(moves, 0)
        self.assertEqual(count_flat_tets(g), 0)
        for t in range(len(g.tetrahedra) // 4):
            tet = g.tetrahedra[4 * t : 4 * t + 4]
            if tet[0] == -1:
                continue
            pts = [list(g.coordinates[3 * v : 3 * v + 3]) for v in tet]
            self.assertGreater(signed_volume(*pts), 0.0, f"tet {t}")
        q_c = compute_element_qualities(g)["mean"]
        q_s = compute_element_qualities(g_serial)["mean"]
        self.assertGreaterEqual(q_c, q_s - 0.05, f"coloured={q_c:.4f}, serial={q_s:.4f}")

    def test_no_intersections_after_pass(self):
        from amac3d.geometry.intersection import check_local_intersection

        g = copy.deepcopy(self.grid)
        before = g.coordinates.copy()
        _smooth_pass_coloured(g, iterations=2, verbose=False)
        moved = np.flatnonzero(np.any((g.coordinates != before).reshape(-1, 3), axis=1))
        self.assertGreater(len(moved), 0)
        if g.csr_is_stale():
            g.refresh_ball_csr()
        for v in moved:
            ball = g.ball_of(int(v))
            tets = [
                list(g.tetrahedra[4 * t : 4 * t + 4]) for t in ball if g.tetrahedra[4 * t] != -1
            ]
            self.assertFalse(
                check_local_intersection(g, tets, coords_override={}, ignored_tets=set(ball)),
                f"ball of node {v} intersects",
            )

    def _dispatch(self, threshold):
        """smooth_pass at the given threshold."""
        g = copy.deepcopy(self.grid)
        orig_small = parallel.SMALL_MESH_NODES
        try:
            parallel.SMALL_MESH_NODES = threshold
            moves = smooth_pass(g, iterations=2, verbose=False)
        finally:
            parallel.SMALL_MESH_NODES = orig_small
        return moves, g

    def _assert_same(self, ref, got):
        self.assertEqual(ref[0], got[0])
        self.assertTrue(np.array_equal(ref[1].coordinates, got[1].coordinates))
        self.assertTrue(np.array_equal(ref[1].metricMesh, got[1].metricMesh))

    def test_small_mesh_dispatches_to_serial(self):
        n_int = int(_interior_candidates(self.grid).sum())
        g_ref = copy.deepcopy(self.grid)
        ref = (_smooth_pass_serial(g_ref, iterations=2, verbose=False), g_ref)
        self._assert_same(ref, self._dispatch(n_int + 1))

    def test_large_mesh_dispatches_to_coloured(self):
        g_ref = copy.deepcopy(self.grid)
        ref = (_smooth_pass_coloured(g_ref, iterations=2, verbose=False), g_ref)
        self._assert_same(ref, self._dispatch(0))


if __name__ == "__main__":
    unittest.main()

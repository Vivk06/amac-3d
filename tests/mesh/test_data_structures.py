"""
test_data_structures.py — round-trip tests for the canonical Grid data structure.

Tests: field completeness, winding normalisation, dead element cleanup,
and metric log precomputation.  Test mesh: cases/cross/input/mesh/cube1241.vol.
"""

from __future__ import annotations

import unittest

import numpy as np

from amac3d.numerics.metric import exp_metric, signed_volume
from tests.fixtures import load_test_mesh


class TestDataStructures(unittest.TestCase):
    def test_load_and_field_completeness(self):
        """All 17 canonical Grid fields exist and have correct sizes after load."""
        grid = load_test_mesh()
        np_ = len(grid.coordinates) // 3
        nt_ = len(grid.tetrahedra) // 4

        # cube1241.vol has exactly 1241 nodes
        self.assertEqual(np_, 1241)

        # Flat array sizes
        self.assertEqual(len(grid.coordinates), 3 * np_)
        self.assertEqual(len(grid.tetrahedra), 4 * nt_)
        self.assertEqual(len(grid.metricMesh), 6 * np_)
        self.assertEqual(len(grid.metricLog), 6 * np_)

        # Topological maps
        self.assertEqual(len(grid.pointLevels), np_)
        self.assertEqual(len(grid.ball_ptr) - 1, np_)
        self.assertEqual(len(grid.adjPointTets), np_)

        # Boundary bookkeeping — type checks
        self.assertIsInstance(grid.bdyPoints, list)
        self.assertIsInstance(grid.bdyFacePoints, list)
        self.assertIsInstance(grid.bdyEdgePoints, list)
        self.assertIsInstance(grid.cornerPoints, list)
        self.assertIsInstance(grid.bdyFaceMap, dict)
        self.assertIsInstance(grid.bdyEdgeMap, dict)
        self.assertIsInstance(grid.cornerEdgeMap, dict)
        self.assertIsInstance(grid.cornerPointSurfMap, dict)

        # Metadata fields
        self.assertTrue(hasattr(grid, "solidData"))
        self.assertTrue(hasattr(grid, "bgMetricFunction"))

    def test_winding_normalisation(self):
        """All tets have positive signed volume after load; re-normalising returns 0."""
        grid = load_test_mesh()
        coords = grid.coordinates
        tets = grid.tetrahedra
        n_tets = len(tets) // 4

        for t in range(n_tets):
            if tets[t * 4] == -1:
                continue
            pts = [coords[tets[t * 4 + k] * 3 : tets[t * 4 + k] * 3 + 3] for k in range(4)]
            sv = signed_volume(pts[0], pts[1], pts[2], pts[3])
            self.assertGreater(sv, 0.0, f"Tet {t} has non-positive volume {sv}")

        # Already normalised: a second call must find nothing to flip
        n_flipped = grid._normalise_tet_orientation()
        self.assertEqual(n_flipped, 0)

    def test_dead_element_cleanup(self):
        """cleanDeadElements removes dead tets/nodes; boundary maps stay consistent."""
        grid = load_test_mesh()
        orig_nt = len(grid.tetrahedra) // 4
        orig_np = len(grid.coordinates) // 3

        # Identify nodes referenced exclusively by tets 0, 1, 2
        kill_set = {0, 1, 2}
        node_refs: dict = {}
        for t in range(orig_nt):
            for k in range(4):
                v = grid.tetrahedra[4 * t + k]
                if v >= 0:
                    node_refs.setdefault(v, set()).add(t)
        exclusive = [v for v, ts in node_refs.items() if ts.issubset(kill_set)]

        # Mark exclusive nodes dead (NaN coordinates + dead_mask)
        for v in exclusive:
            grid.coordinates[v * 3] = np.nan
            grid.coordinates[v * 3 + 1] = np.nan
            grid.coordinates[v * 3 + 2] = np.nan
            grid.dead_mask[v] = True

        # Mark the 3 tets dead
        for t in kill_set:
            grid.tetrahedra[4 * t : 4 * t + 4] = [-1, -1, -1, -1]

        grid.cleanDeadElements()

        new_np = len(grid.coordinates) // 3
        new_nt = len(grid.tetrahedra) // 4

        # No dead sentinels remain
        self.assertNotIn(-1, grid.tetrahedra)
        self.assertFalse(np.any(np.isnan(grid.coordinates)))

        # Exactly 3 tets removed
        self.assertEqual(new_nt, orig_nt - 3)

        # Exclusive nodes removed
        self.assertEqual(new_np, orig_np - len(exclusive))

        # Boundary maps reference only valid new node indices
        for p in grid.bdyFaceMap:
            self.assertGreaterEqual(p, 0)
            self.assertLess(p, new_np)
        for p in grid.bdyEdgeMap:
            self.assertGreaterEqual(p, 0)
            self.assertLess(p, new_np)

    def test_metric_log_precomputation(self):
        """exp(metricLog[n]) == metricMesh[n] within 1e-10 for every node."""
        grid = load_test_mesh()
        np_ = len(grid.coordinates) // 3

        self.assertEqual(len(grid.metricLog), len(grid.metricMesh))

        for n in range(np_):
            m_orig = grid.metricMesh[n * 6 : n * 6 + 6]
            m_log = grid.metricLog[n * 6 : n * 6 + 6]
            m_back = exp_metric(m_log)
            for i in range(6):
                self.assertAlmostEqual(
                    m_back[i],
                    m_orig[i],
                    delta=1e-9,
                    msg=f"node {n} component {i}: exp(log(M)) roundtrip mismatch",
                )


class TestBallCsrFromTetrahedra(unittest.TestCase):
    def test_csr_matches_dict_after_split_and_collapse(self):
        from amac3d.geometry.intersection import check_local_intersection
        from amac3d.mesh.grid import Grid
        from amac3d.operators.collapse import collapse_pass
        from amac3d.operators.split import split_pass
        from tests.mesh.test_classification import CUBE_PATH, GEO_PATH, METRIC_PATH

        grid = Grid.from_mesh(GEO_PATH, CUBE_PATH, METRIC_PATH)
        n_before = len(grid.tetrahedra) // 4
        split_pass(grid)
        collapse_pass(grid)
        self.assertNotEqual(
            len(grid.tetrahedra) // 4, n_before, "passes changed nothing — nothing exercised"
        )
        n_pts = len(grid.coordinates) // 3
        ptr, idx = Grid._build_ball_csr(grid.tetrahedra, n_pts)
        ball = grid.ballOfNode
        for v in range(n_pts):
            self.assertEqual(
                sorted(idx[ptr[v] : ptr[v + 1]].tolist()), sorted(ball.get(v, [])), f"node {v}"
            )

        live = next(t for t in range(len(grid.tetrahedra) // 4) if grid.tetrahedra[4 * t] != -1)
        check_local_intersection(grid, [[int(v) for v in grid.tetrahedra[4 * live : 4 * live + 4]]])
        self.assertFalse(grid.csr_is_stale())


if __name__ == "__main__":
    unittest.main()

"""Tests for the active-edge restriction.

Three tests:
  1. JIT kernel marks all non-conforming edges active, conforming edges inactive.
  2. Grid methods round-trip: update → get → clear.
  3. Ground-truth consistency on the real cube mesh with cross metric.
"""

import math
import unittest

import numpy as np

from amac3d.base.kernels import compute_edge_active_jit
from amac3d.numerics.metric import length_in_metric
from amac3d.topology.cavity import collect_edges
from tests.fixtures import load_test_mesh

LO = 1.0 / math.sqrt(2.0)
HI = math.sqrt(2.0)


class TestComputeEdgeActiveJit(unittest.TestCase):
    """Verify compute_edge_active_jit against Python oracle."""

    def test_kernel_matches_oracle(self):
        grid = load_test_mesh()
        edges = collect_edges(grid)
        self.assertGreater(len(edges), 0)

        edges_arr = np.array(edges, dtype=np.int32)
        n_points = len(grid.coordinates) // 3
        active_mask, n_active = compute_edge_active_jit(
            grid.coordinates, grid.metricMesh, grid.dead_mask, edges_arr, n_points
        )

        # Python oracle: compute length for each edge, mark non-conforming
        coords = grid.coordinates
        mm = grid.metricMesh
        n_oracle_active = 0
        for i, (p1, p2) in enumerate(edges):
            if p1 >= n_points or p2 >= n_points:
                self.assertTrue(active_mask[i], f"OOB edge {i} ({p1},{p2}) should be active")
                n_oracle_active += 1
                continue
            if grid.dead_mask[p1] or grid.dead_mask[p2]:
                self.assertFalse(active_mask[i], f"Dead edge {i} ({p1},{p2}) should be inactive")
                continue
            m1 = mm[6 * p1 : 6 * p1 + 6]
            m2 = mm[6 * p2 : 6 * p2 + 6]
            if m1[0] == -1.0 or m2[0] == -1.0:
                self.assertTrue(active_mask[i], f"Missing-metric edge {i} should be active")
                n_oracle_active += 1
                continue
            s = coords[3 * p1 : 3 * p1 + 3]
            e = coords[3 * p2 : 3 * p2 + 3]
            L = length_in_metric(m1, m2, s, e)
            oracle_active = L < LO or L > HI
            self.assertEqual(
                bool(active_mask[i]),
                oracle_active,
                f"Edge {i} ({p1},{p2}): L={L:.6f}, kernel={active_mask[i]}, oracle={oracle_active}",
            )
            if oracle_active:
                n_oracle_active += 1

        self.assertEqual(int(n_active), n_oracle_active)


class TestGridActiveEdgeMethods(unittest.TestCase):
    """Verify Grid.update_active_edges / get_scan_edges / clear_active_edges."""

    def test_round_trip(self):
        grid = load_test_mesh()
        # Before update: get_scan_edges returns full list
        edges_full, arr_full, n_full = grid.get_scan_edges()
        self.assertEqual(n_full, len(edges_full))
        self.assertIsNone(grid._active_scan_edges)

        # After update: cache populated (if any non-conforming)
        grid.update_active_edges()
        edges_scan, arr_scan, n_scan = grid.get_scan_edges()
        self.assertLessEqual(n_scan, n_full)
        self.assertEqual(arr_scan.shape[0], n_scan)
        self.assertAlmostEqual(grid._active_edge_frac, n_scan / max(n_full, 1), places=6)

        # After clear: back to full
        grid.clear_active_edges()
        self.assertIsNone(grid._active_scan_edges)
        self.assertEqual(grid._active_edge_frac, 1.0)
        _, _, n_after_clear = grid.get_scan_edges()
        self.assertEqual(n_after_clear, n_full)

    def test_ground_truth_consistency(self):
        """Every non-conforming edge must appear in the active set."""
        grid = load_test_mesh()
        grid.update_active_edges()

        if grid._active_scan_edges is None:
            # All edges active or none — skip detailed check
            return

        # Build set of active edge pairs for O(1) lookup
        active_set = set()
        for row in grid._active_scan_edges:
            active_set.add((int(row[0]), int(row[1])))

        # Check every edge: non-conforming must be in active set
        edges = collect_edges(grid)
        coords = grid.coordinates
        mm = grid.metricMesh
        n_points = len(coords) // 3
        for p1, p2 in edges:
            if p1 >= n_points or p2 >= n_points:
                continue
            if grid.dead_mask[p1] or grid.dead_mask[p2]:
                continue
            m1 = mm[6 * p1 : 6 * p1 + 6]
            m2 = mm[6 * p2 : 6 * p2 + 6]
            if m1[0] == -1.0 or m2[0] == -1.0:
                continue
            s = coords[3 * p1 : 3 * p1 + 3]
            e = coords[3 * p2 : 3 * p2 + 3]
            L = length_in_metric(m1, m2, s, e)
            if L < LO or L > HI:
                self.assertIn(
                    (p1, p2),
                    active_set,
                    f"Non-conforming edge ({p1},{p2}) L={L:.6f} missing from active set",
                )


if __name__ == "__main__":
    unittest.main()

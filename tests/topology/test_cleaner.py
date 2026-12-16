"""
test_cleaner.py — Unit tests for mesh cleaner and duplicate/degenerate element removal.
"""

from __future__ import annotations

import unittest

from amac3d.mesh.grid import Grid
from amac3d.topology.cleanup import clean_mesh


class TestMeshCleaner(unittest.TestCase):
    """Test duplicate and degenerate element removal."""

    def test_remove_duplicate_tetrahedra(self):
        """Verify that duplicate tetrahedra are detected and removed."""
        # 5 points
        points = [
            0.0,
            0.0,
            0.0,  # 0
            1.0,
            0.0,
            0.0,  # 1
            0.0,
            1.0,
            0.0,  # 2
            0.0,
            0.0,
            1.0,  # 3
            0.0,
            0.0,
            -1.0,  # 4
        ]
        # tet0 (0,1,2,3), tet1 (0,1,2,4), tet2 (3,2,1,0) [duplicate of tet0]
        tets = [0, 1, 2, 3, 0, 1, 2, 4, 3, 2, 1, 0]
        mesh_obj = {"points": points, "tetrahedra": tets, "edgeSegments": []}
        grid = Grid(mesh_obj)

        # Initially, there should be 3 tets
        self.assertEqual(len(grid.tetrahedra) // 4, 3)

        # Run clean_mesh
        removed = clean_mesh(grid)
        self.assertEqual(removed, 1)

        # Now, only 2 tets should remain (the duplicate is gone)
        self.assertEqual(len(grid.tetrahedra) // 4, 2)

        # Verify the remaining tets are tet0 and tet1
        rem_tets = [tuple(sorted(grid.tetrahedra[4 * i : 4 * i + 4])) for i in range(2)]
        self.assertIn((0, 1, 2, 3), rem_tets)
        self.assertIn((0, 1, 2, 4), rem_tets)

    def test_remove_degenerate_tetrahedra(self):
        """Verify that degenerate tetrahedra (e.g. sharing vertex indices) are removed."""
        points = [
            0.0,
            0.0,
            0.0,  # 0
            1.0,
            0.0,
            0.0,  # 1
            0.0,
            1.0,
            0.0,  # 2
            0.0,
            0.0,
            1.0,  # 3
        ]
        # tet0 (0,1,2,3), tet1 (0,1,1,3) [degenerate], tet2 (0,0,0,0) [degenerate]
        tets = [0, 1, 2, 3, 0, 1, 1, 3, 0, 0, 0, 0]
        mesh_obj = {"points": points, "tetrahedra": tets, "edgeSegments": []}
        grid = Grid(mesh_obj)

        self.assertEqual(len(grid.tetrahedra) // 4, 3)

        removed = clean_mesh(grid)
        self.assertEqual(removed, 2)

        # Only 1 tet remains
        self.assertEqual(len(grid.tetrahedra) // 4, 1)
        # Verify vertices (order might be flipped by winding normalisation)
        self.assertEqual(sorted(grid.tetrahedra), [0, 1, 2, 3])


if __name__ == "__main__":
    unittest.main()

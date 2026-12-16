"""
Tests for Michal-Krakos collapse rejection criteria.

Tests:
    test_interior_edge_no_face_rejection — collapsing an interior edge
        is not blocked by the face-quality filter (Krakos (d) skips
        interior faces).
    test_boundary_crease_rejects_fold — a collapse that would fold a
        boundary face past the crease threshold is rejected by
        check_boundary_crease.

Run:
    python -m unittest tests.operators.test_collapse_rejections -v
"""

import unittest

from amac3d.base.adjacency import pack_face
from amac3d.operators.collapse import check_boundary_crease


class _MinGrid:
    """Minimal grid stub for check_boundary_crease tests."""

    def __init__(self, coords, tets, face_surf_map):
        import numpy as np

        self.coordinates = coords
        self.tetrahedra = np.array(tets, dtype=np.int32)
        self.faceSurfMap = face_surf_map
        self.dead_mask = np.zeros(len(coords) // 3, dtype=np.bool_)


class TestCollapseRejections(unittest.TestCase):
    def test_interior_edge_no_face_rejection(self):
        """Collapsing an interior edge triggers no interior-face rejection.

        Build two tets sharing an interior face. The interior edge's
        incident faces are all interior (not in faceSurfMap), so the
        Krakos (d) filter skips them and check_boundary_crease sees no
        boundary faces — it should return True (no fold).
        """
        #   4 tets forming a small interior cavity around edge (0,1).
        #   Nodes 0,1 are interior; 2,3,4 form the ring.
        #   No faces are in faceSurfMap → pure interior edge.
        coords = [
            0.0,
            0.0,
            0.0,  # 0 (pc)
            1.0,
            0.0,
            0.0,  # 1 (po)
            0.5,
            1.0,
            0.0,  # 2
            0.5,
            0.0,
            1.0,  # 3
            0.5,
            -1.0,
            0.0,  # 4
        ]
        tets = [
            0,
            1,
            2,
            3,  # tet 0
            0,
            1,
            3,
            4,  # tet 1
            0,
            1,
            4,
            2,  # tet 2
        ]
        face_surf_map = {}  # no boundary faces at all

        grid = _MinGrid(coords, tets, face_surf_map)

        pc, po = 0, 1
        ball_pc = [0, 1, 2]
        result = check_boundary_crease(grid, pc, po, ball_pc)
        self.assertTrue(result, "Interior edge should not be rejected by crease check")

    def test_boundary_crease_rejects_fold(self):
        """A normal-fold collapse is rejected by check_boundary_crease.

        Construct a boundary face (0,2,3) on the surface. Collapsing
        node 0 into node 1 (located on the opposite side of edge 2-3)
        would flip the face normal by ~180°, which the crease check
        should detect and reject.
        """
        #   Node 0 sits above the plane z=0.
        #   Node 1 sits below the plane z=0 (on the opposite side).
        #   Face (0,2,3) is a boundary face in faceSurfMap.
        #   Replacing 0→1 flips the face normal from +z to -z.
        coords = [
            0.5,
            0.5,
            1.0,  # 0 (pc) — above z=0
            0.5,
            0.5,
            -1.0,  # 1 (po) — below z=0
            0.0,
            0.0,
            0.0,  # 2
            1.0,
            0.0,
            0.0,  # 3
            0.5,
            1.0,
            0.0,  # 4
        ]
        tets = [
            0,
            1,
            2,
            3,  # tet 0 — contains the edge
            0,
            1,
            3,
            4,  # tet 1
        ]
        # Mark face (0,2,3) as boundary
        face_surf_map = {
            pack_face(0, 2, 3): 1,
        }

        grid = _MinGrid(coords, tets, face_surf_map)

        pc, po = 0, 1
        ball_pc = [0, 1]
        result = check_boundary_crease(grid, pc, po, ball_pc)
        self.assertFalse(
            result, "Collapse that flips a boundary normal should be rejected by crease check"
        )


if __name__ == "__main__":
    unittest.main()

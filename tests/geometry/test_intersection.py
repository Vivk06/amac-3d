"""
test_intersection.py — Unit tests for geometric intersection and local self-intersection check.
"""

from __future__ import annotations

import sys
import unittest

from amac3d.geometry.intersection import (
    check_local_intersection,
    point_in_tet,
    segment_triangle_intersect,
    signed_volume,
)
from amac3d.mesh.grid import Grid
from amac3d.numerics.metric import signed_volume as _metric_signed_volume


class TestIntersection(unittest.TestCase):
    """Test geometric intersection tests and local checker."""

    def test_signed_volume_matches_metric_convention(self):
        """intersection.signed_volume must be the canonical metric.signed_volume.

        The value correctness of signed_volume itself is covered by
        test_quality.TestSignedVolume. This guards against the module ever
        re-inlining a divergent copy (the old reference-vertex-a convention
        returned the opposite sign for the same argument order).
        """
        tets = [
            ([0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]),
            ([0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]),
            ([1.0, 2.0, 3.0], [4.0, 0.0, 1.0], [0.0, 5.0, 2.0], [2.0, 1.0, 6.0]),
        ]
        for a, b, c, d in tets:
            self.assertEqual(
                signed_volume(a, b, c, d),
                _metric_signed_volume(a, b, c, d),
                msg=f"convention divergence on tet {(a, b, c, d)}",
            )

    def test_segment_triangle_intersect(self):
        """Verify segment-triangle intersection."""
        # Triangle in XY plane
        a = [0.0, 0.0, 0.0]
        b = [2.0, 0.0, 0.0]
        c = [0.0, 2.0, 0.0]

        # Segment piercing the triangle along Z axis
        p0 = [0.5, 0.5, -1.0]
        p1 = [0.5, 0.5, 1.0]
        self.assertTrue(segment_triangle_intersect(p0, p1, a, b, c))

        # Segment not piercing (parallel)
        p2 = [0.5, 0.5, 1.0]
        p3 = [1.5, 1.5, 1.0]
        self.assertFalse(segment_triangle_intersect(p2, p3, a, b, c))

        # Segment sharing a vertex of the triangle (boundary case)
        p4 = [0.0, 0.0, -1.0]
        p5 = [0.0, 0.0, 1.0]
        self.assertFalse(segment_triangle_intersect(p4, p5, a, b, c))

    def test_point_in_tet(self):
        """Verify point-in-tet check."""
        a = [0.0, 0.0, 0.0]
        b = [1.0, 0.0, 0.0]
        c = [0.0, 1.0, 0.0]
        d = [0.0, 0.0, 1.0]

        # Centroid
        centroid = [0.25, 0.25, 0.25]
        self.assertTrue(point_in_tet(centroid, a, b, c, d))

        # Outside point
        outside = [1.0, 1.0, 1.0]
        self.assertFalse(point_in_tet(outside, a, b, c, d))

    def test_check_local_intersection(self):
        """Verify local intersection check in Grid context."""
        # Three tets: 0 and 1 share face (0,1,2); tet 2 shares only vertex 3
        # with tet 0 and no vertices with tet 1.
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
            1.0,  # 3 (top)
            0.0,
            0.0,
            -1.0,  # 4 (bottom)
            -1.0,
            0.0,
            0.0,  # 5
            0.0,
            -1.0,
            0.0,  # 6
            0.0,
            0.0,
            2.0,  # 7
        ]
        tets = [
            0,
            1,
            2,
            3,  # tet 0: base
            0,
            1,
            2,
            4,  # tet 1: shares face (0,1,2) with tet 0
            3,
            5,
            6,
            7,  # tet 2: shares only vertex 3 with tet 0
        ]
        mesh_obj = {"points": points, "tetrahedra": tets, "edgeSegments": []}
        grid = Grid(mesh_obj)
        grid.pointLevels = [0] * 8

        grid.ballOfNode = {
            0: [0, 1],
            1: [0, 1],
            2: [0, 1],
            3: [0, 2],
            4: [1],
            5: [2],
            6: [2],
            7: [2],
        }

        # Case 1: No movement, valid mesh — face-sharing tets do not intersect.
        self.assertFalse(
            check_local_intersection(grid, tets_to_check=[[0, 1, 2, 4]], ignored_tets={1})
        )

        # Case 2: Face-sharing pairs (≥1 shared vertex) are skipped by
        # the topological early-out — the signed-volume gate independently
        # rejects the fold that would make them interpenetrate.
        new_coords = {4: [0.25, 0.25, 0.25]}
        self.assertFalse(
            check_local_intersection(
                grid, tets_to_check=[[0, 1, 2, 4]], coords_override=new_coords, ignored_tets={1}
            )
        )

        # Case 3: Genuine intersection between non-adjacent tets.
        # Simulate a smooth-like call: check all tets incident to node 3
        # (tets 0 and 2) against candidates. Tet 1 is a candidate (via
        # ball[0,1,2]) sharing 0 verts with tet 2 → full test runs.
        # Move node 7 down through tet 1's face (0,1,2) in the z=0 plane.
        new_coords_3 = {7: [0.25, 0.25, -0.5]}
        self.assertTrue(
            check_local_intersection(
                grid,
                tets_to_check=[[0, 1, 2, 3], [3, 5, 6, 7]],
                coords_override=new_coords_3,
                ignored_tets={0, 2},
            )
        )


if __name__ == "__main__":
    sys.exit(unittest.main())

"""
test_ported_core.py — core geometry (projection.py) and smoothing (smooth.py) tests.

These tests exercise ``projection.py`` and ``smooth.py`` directly.

Tests:
    1. test_surface_projection_accuracy  — boundary nodes project back to
       themselves with max dist < 1e-6, mean < 1e-8.
    2. test_bezier_patch_construction    — control points are finite; corners
       match vertex positions exactly.
    3. test_smooth_tet_node_quality_improvement — quality holds/improves; no
       inversions created.
    4. test_domain_clamping             — out-of-domain point clamped exactly.
    5. test_pliant_force_symmetry       — total force at symmetric centroid is
       zero within 1e-10.

Test mesh: cases/cross/input/mesh/cube1241.vol.
"""

from __future__ import annotations

import math
import unittest

from amac3d.geometry.projection import (
    build_bezier_patch,
    compute_vertex_normals,
    project_to_surface,
)
from amac3d.operators.smooth import (
    _clamp_to_domain,
    _compute_pliant_force,
    _evaluate_node_quality,
    smooth_tet_node,
)
from tests.fixtures import load_test_mesh


class TestPortedCore(unittest.TestCase):
    def test_surface_projection_accuracy(self):
        """
        Boundary surface nodes project onto themselves: max dist < 1e-6,
        mean dist < 1e-8.
        """
        grid = load_test_mesh()
        coords = grid.coordinates

        distances = []
        for p in grid.bdyFacePoints:
            surf_id = grid.bdyFaceMap.get(p, -1)
            if surf_id == -1:
                continue
            orig = [coords[p * 3], coords[p * 3 + 1], coords[p * 3 + 2]]
            proj = project_to_surface(orig, grid, surf_id)
            d = math.sqrt(sum((orig[k] - proj[k]) ** 2 for k in range(3)))
            distances.append(d)

        self.assertGreater(len(distances), 0, "No bdyFacePoints found in mesh")
        max_dist = max(distances)
        mean_dist = sum(distances) / len(distances)

        self.assertLess(max_dist, 1e-6, f"Max projection distance {max_dist:.2e} exceeds 1e-6")
        self.assertLess(mean_dist, 1e-8, f"Mean projection distance {mean_dist:.2e} exceeds 1e-8")

    def test_bezier_patch_construction(self):
        """
        build_bezier_patch produces finite control points; corner control points
        match the input vertex positions exactly.
        """
        grid = load_test_mesh()
        coords = grid.coordinates
        tets = grid.tetrahedra

        # Find first boundary face (appears in exactly one tet)
        from collections import defaultdict

        face_count = defaultdict(int)
        n_tets = len(tets) // 4
        for t in range(n_tets):
            base = 4 * t
            tet = [tets[base + k] for k in range(4)]
            if tet[0] == -1:
                continue
            for fi in [(1, 2, 3), (0, 2, 3), (0, 1, 3), (0, 1, 2)]:
                f = tuple(sorted([tet[fi[0]], tet[fi[1]], tet[fi[2]]]))
                face_count[f] += 1

        bdy_face = next(f for f, c in face_count.items() if c == 1)
        v0, v1, v2 = bdy_face

        p0 = coords[v0 * 3 : v0 * 3 + 3]
        p1 = coords[v1 * 3 : v1 * 3 + 3]
        p2 = coords[v2 * 3 : v2 * 3 + 3]

        v_normals = compute_vertex_normals(grid)
        n0 = v_normals.get(v0, [0.0, 0.0, 1.0])
        n1 = v_normals.get(v1, [0.0, 0.0, 1.0])
        n2 = v_normals.get(v2, [0.0, 0.0, 1.0])

        patch = build_bezier_patch(p0, p1, p2, n0, n1, n2)

        # All 10 control points must be finite
        for slot in (
            "b300",
            "b030",
            "b003",
            "b210",
            "b120",
            "b021",
            "b012",
            "b102",
            "b201",
            "b111",
        ):
            cp = getattr(patch, slot)
            self.assertEqual(len(cp), 3, f"{slot} must have 3 components")
            for i, val in enumerate(cp):
                self.assertTrue(math.isfinite(val), f"{slot}[{i}] = {val} is not finite")

        # Corner control points coincide with input positions
        for i in range(3):
            self.assertAlmostEqual(patch.b300[i], p0[i], delta=1e-15, msg=f"b300[{i}] mismatch")
            self.assertAlmostEqual(patch.b030[i], p1[i], delta=1e-15, msg=f"b030[{i}] mismatch")
            self.assertAlmostEqual(patch.b003[i], p2[i], delta=1e-15, msg=f"b003[{i}] mismatch")

    def test_smooth_tet_node_quality_improvement(self):
        """
        smooth_tet_node does not degrade quality or create inversions.
        """
        grid = load_test_mesh()
        levels = grid.pointLevels

        # Find an interior node (level 0) with a non-empty ball
        node = None
        for n in range(len(levels)):
            if levels[n] == 0 and len(grid.ball_of(n)) > 0:
                node = n
                break

        self.assertIsNotNone(node, "No interior node found in mesh")

        old_q = _evaluate_node_quality(grid, node)
        smooth_tet_node(grid, node)
        new_q = _evaluate_node_quality(grid, node)

        self.assertGreaterEqual(new_q, 0.0, "smooth_tet_node created an inverted tet")
        self.assertGreater(
            new_q, old_q - 1e-6, f"Quality degraded: old={old_q:.6f}, new={new_q:.6f}"
        )

    def test_domain_clamping(self):
        """
        _clamp_to_domain snaps (1.01, 0.5, 0.5) to (1.0, 0.5, 0.5) for the
        unit cube.  solidData must be populated from cube.geo.
        """
        grid = load_test_mesh()
        self.assertIsNotNone(grid.solidData, "solidData not populated")
        self.assertIn("surfaceList", grid.solidData, "solidData missing 'surfaceList'")

        result = _clamp_to_domain(grid, [1.01, 0.5, 0.5])

        self.assertAlmostEqual(
            result[0], 1.0, delta=1e-10, msg=f"x clamped to {result[0]}, expected 1.0"
        )
        self.assertAlmostEqual(
            result[1], 0.5, delta=1e-10, msg=f"y changed to {result[1]}, expected 0.5"
        )
        self.assertAlmostEqual(
            result[2], 0.5, delta=1e-10, msg=f"z changed to {result[2]}, expected 0.5"
        )

    def test_pliant_force_symmetry(self):
        """
        For a node at the origin surrounded by 6 symmetric neighbours at
        metric distance 1.0, the total pliant force is zero within 1e-10.
        """

        # Minimal mock grid with identity metric
        class _MockGrid:
            def __init__(self):
                # Node 0: (0,0,0), nodes 1-6: (±1,0,0), (0,±1,0), (0,0,±1)
                self.coordinates = [
                    0.0,
                    0.0,
                    0.0,  # node 0
                    1.0,
                    0.0,
                    0.0,  # node 1
                    -1.0,
                    0.0,
                    0.0,  # node 2
                    0.0,
                    1.0,
                    0.0,  # node 3
                    0.0,
                    -1.0,
                    0.0,  # node 4
                    0.0,
                    0.0,
                    1.0,  # node 5
                    0.0,
                    0.0,
                    -1.0,  # node 6
                ]
                identity = [1.0, 0.0, 0.0, 1.0, 0.0, 1.0]
                import numpy as np

                self.metricMesh = np.array(identity * 7, dtype=np.float64)
                self.dead_mask = np.zeros(7, dtype=np.bool_)

        mock = _MockGrid()
        total = [0.0, 0.0, 0.0]
        for nb in range(1, 7):
            f = _compute_pliant_force(mock, 0, nb)
            for k in range(3):
                total[k] += f[k]

        magnitude = math.sqrt(sum(total[k] ** 2 for k in range(3)))
        self.assertLess(
            magnitude, 1e-10, f"Total pliant force magnitude {magnitude:.2e} exceeds 1e-10"
        )


if __name__ == "__main__":
    unittest.main()

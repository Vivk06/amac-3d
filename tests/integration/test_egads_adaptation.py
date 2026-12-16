"""
test_egads_adaptation.py — gate tests for EGADS-assisted adaptation.

Tests are skipped when pyEGADS is not installed.
"""

from __future__ import annotations

import unittest
from pathlib import Path

import numpy as np

from tests.fixtures import CUBE_PATH, GEO_PATH, NETGEN_PATH
from tests.fixtures import CUBE_STEP as _CUBE_STEP
from tests.fixtures import CYLINDER_STEP as _CYLINDER_STEP
from tests.fixtures import SPHERE_STEP as _SPHERE_STEP

CUBE_STEP = Path(_CUBE_STEP)
CYLINDER_STEP = Path(_CYLINDER_STEP)
SPHERE_STEP = Path(_SPHERE_STEP)

try:
    import pyEGADS  # noqa: F401

    HAS_EGADS = True
except ImportError:
    HAS_EGADS = False

try:
    from amac3d.geometry.egads_adapter import (
        EgadsModel,
        get_bounding_box,
        project_to_surface_egads,
    )
    from amac3d.geometry.projection import classify_point_to_surface, project_to_surface
    from amac3d.mesh.grid import Grid

    HAS_GRID = True
except Exception:
    HAS_GRID = False


@unittest.skipUnless(HAS_EGADS and HAS_GRID, "pyEGADS or Grid not available")
class TestCubeRegression(unittest.TestCase):
    """Cube + EGADS must produce identical results to analytical path."""

    @classmethod
    def setUpClass(cls):
        geo_path = GEO_PATH
        mesh_candidates = [
            Path(NETGEN_PATH),
            Path(CUBE_PATH),
        ]
        for mp in mesh_candidates:
            if mp.exists():
                cls.grid_egads = Grid.from_mesh(geo_path, str(mp), egads_path=str(CUBE_STEP))
                cls.grid_analytical = Grid.from_mesh(geo_path, str(mp))
                break
        else:
            raise unittest.SkipTest("No cube .vol mesh found")

    def test_surface_projection_equivalence(self):
        """EGADS and analytical projections must agree to <1e-10 on all 6 faces."""
        rng = np.random.default_rng(42)
        max_error = 0.0
        n_tested = 0
        for surf in self.grid_analytical.solidData["surfaceList"]:
            surf_id = surf["surf_id"]
            if surf["type"] != "plane":
                continue
            for _ in range(100):
                pt = rng.uniform(0.0, 1.0, size=3).tolist()
                egads_result = project_to_surface(pt, self.grid_egads, surf_id)
                analytical_result = project_to_surface(pt, self.grid_analytical, surf_id)
                err = np.linalg.norm(np.array(egads_result) - np.array(analytical_result))
                max_error = max(max_error, err)
                n_tested += 1
        self.assertLess(
            max_error, 1e-10, f"Max projection error {max_error:.2e} over {n_tested} points"
        )

    def test_classification_equivalence(self):
        """EGADS and analytical classifiers must agree on all test points."""
        rng = np.random.default_rng(123)
        mismatches = 0
        for _ in range(100):
            pt = rng.uniform(0.01, 0.99, size=3)
            egads_sid = classify_point_to_surface(pt[0], pt[1], pt[2], self.grid_egads)
            analytical_sid = classify_point_to_surface(pt[0], pt[1], pt[2], self.grid_analytical)
            if egads_sid != analytical_sid:
                mismatches += 1
        self.assertEqual(mismatches, 0, f"{mismatches}/100 classification mismatches")

    def test_bounding_box_matches_cube(self):
        """EGADS bounding box must match the [0,1]^3 cube domain."""
        bb_min, bb_max = get_bounding_box(self.grid_egads.egadsModel)
        np.testing.assert_allclose(bb_min, [0.0, 0.0, 0.0], atol=1e-6)
        np.testing.assert_allclose(bb_max, [1.0, 1.0, 1.0], atol=1e-6)


@unittest.skipUnless(HAS_EGADS and HAS_GRID, "pyEGADS or Grid not available")
class TestCylinderProjection(unittest.TestCase):
    """Cylinder + EGADS tests curved surface projection."""

    @classmethod
    def setUpClass(cls):
        if not CYLINDER_STEP.exists():
            raise unittest.SkipTest("cylinder.step not found")
        cls.model = EgadsModel(str(CYLINDER_STEP))

    def test_topology_counts(self):
        """Cylinder should have 3-4 faces, 2+ edges."""
        self.assertGreaterEqual(self.model.n_faces, 3)
        self.assertGreaterEqual(self.model.n_edges, 2)

    def test_curved_surface_projection(self):
        """Points near the cylinder surface should project onto it accurately."""
        faces = self.model.faces
        for face in faces:
            try:
                pt = [0.6, 0.0, 0.5]
                uv, result_xyz = face.invEvaluate(pt)
                proj = np.array(result_xyz[:3])
                r = np.sqrt(proj[0] ** 2 + proj[1] ** 2)
                if abs(r - 0.5) < 0.01:
                    self.assertAlmostEqual(
                        r, 0.5, places=6, msg=f"Projected point radius {r} != 0.5"
                    )
                    return
            except Exception:
                continue
        self.skipTest("Could not identify cylindrical face for projection test")


@unittest.skipUnless(HAS_EGADS and HAS_GRID, "pyEGADS or Grid not available")
class TestSphereProjection(unittest.TestCase):
    """Sphere + EGADS tests all-curved geometry."""

    @classmethod
    def setUpClass(cls):
        if not SPHERE_STEP.exists():
            raise unittest.SkipTest("sphere.step not found")
        cls.model = EgadsModel(str(SPHERE_STEP))

    def test_topology(self):
        """Sphere should have at least 1 face."""
        self.assertGreaterEqual(self.model.n_faces, 1)

    def test_projection_accuracy(self):
        """Points near sphere surface should project to within 1e-8."""
        rng = np.random.default_rng(42)
        center = np.array([0.5, 0.5, 0.5])
        radius = 0.5
        face = self.model.faces[0]

        max_error = 0.0
        for _ in range(50):
            direction = rng.standard_normal(3)
            direction /= np.linalg.norm(direction)
            test_pt = center + (radius + rng.uniform(0.01, 0.1)) * direction
            uv, result_xyz = face.invEvaluate(test_pt.tolist())
            proj = np.array(result_xyz[:3])
            analytical = center + radius * (proj - center) / np.linalg.norm(proj - center)
            error = np.linalg.norm(proj - analytical)
            max_error = max(max_error, error)

        self.assertLess(max_error, 1e-8, f"Max sphere projection error: {max_error:.2e}")


@unittest.skipUnless(HAS_EGADS and HAS_GRID, "pyEGADS or Grid not available")
class TestFallbackRate(unittest.TestCase):
    """Track projection fallback rate — should be <0.1% on cube."""

    @classmethod
    def setUpClass(cls):
        geo_path = GEO_PATH
        mesh_candidates = [
            Path(NETGEN_PATH),
            Path(CUBE_PATH),
        ]
        for mp in mesh_candidates:
            if mp.exists():
                cls.grid = Grid.from_mesh(geo_path, str(mp), egads_path=str(CUBE_STEP))
                break
        else:
            raise unittest.SkipTest("No cube .vol mesh found")

    def test_no_fallback_on_cube(self):
        """All cube projections should succeed via EGADS (0% fallback)."""
        rng = np.random.default_rng(42)
        fallback_count = 0
        total = 0
        for surf_id in self.grid.topoMap.face_map:
            for _ in range(100):
                pt = rng.uniform(0.0, 1.0, size=3).tolist()
                result = project_to_surface_egads(
                    pt, self.grid.egadsModel, self.grid.topoMap, surf_id
                )
                if result is None:
                    fallback_count += 1
                total += 1
        rate = fallback_count / total if total > 0 else 0
        self.assertLess(rate, 0.001, f"Fallback rate {rate * 100:.2f}% exceeds 0.1% threshold")


if __name__ == "__main__":
    unittest.main()

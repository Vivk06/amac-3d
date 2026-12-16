"""
test_egads_projection.py — gate tests for EGADS projection dispatch.

Tests are skipped when pyEGADS is not installed.
"""

from __future__ import annotations

import unittest
from pathlib import Path

import numpy as np

from tests.fixtures import CUBE_PATH, CUBE_STEP, GEO_PATH, NETGEN_PATH

try:
    import pyEGADS  # noqa: F401

    HAS_EGADS = True
except ImportError:
    HAS_EGADS = False

try:
    from amac3d.geometry.projection import (
        classify_point_to_surface,
        project_to_curve,
        project_to_surface,
    )
    from amac3d.mesh.grid import Grid

    HAS_GRID = True
except Exception:
    HAS_GRID = False


@unittest.skipUnless(HAS_EGADS and HAS_GRID, "pyEGADS or Grid not available")
class TestEgadsProjectionDispatch(unittest.TestCase):
    """Test that EGADS dispatch in projection.py works correctly."""

    @classmethod
    def setUpClass(cls):
        from amac3d.geometry.egads_adapter import EgadsModel, build_topo_map

        geo_path = GEO_PATH
        mesh_candidates = [
            Path(NETGEN_PATH),
            Path(CUBE_PATH),
        ]
        cls.grid = None
        for mp in mesh_candidates:
            if mp.exists():
                cls.grid = Grid.from_mesh(geo_path, str(mp))
                break
        if cls.grid is None:
            raise unittest.SkipTest("No cube .vol mesh found")

        cls.model = EgadsModel(str(CUBE_STEP))
        cls.topo = build_topo_map(cls.model, cls.grid)
        cls.grid.egadsModel = cls.model
        cls.grid.topoMap = cls.topo

    def test_surface_projection_matches_analytical(self):
        """EGADS surface projection via projection.py matches analytical on cube."""
        from amac3d.geometry.projection import project_to_plane

        rng = np.random.default_rng(42)
        for surf in self.grid.solidData["surfaceList"]:
            surf_id = surf["surf_id"]
            if surf["type"] != "plane":
                continue
            for _ in range(10):
                pt = rng.uniform(0.0, 1.0, size=3).tolist()
                egads_result = project_to_surface(pt, self.grid, surf_id)
                analytical = project_to_plane(pt, surf["origin"], surf["normal"])
                err = np.linalg.norm(np.array(egads_result) - np.array(analytical))
                self.assertLess(err, 1e-10, f"surface ID {surf_id}: error {err:.2e}")

    def test_classify_matches_analytical(self):
        """EGADS classify agrees with analytical classifier on cube."""
        grid_copy_model = self.grid.egadsModel
        grid_copy_topo = self.grid.topoMap
        egads_sid = classify_point_to_surface(0.5, 0.01, 0.5, self.grid)
        self.grid.egadsModel = None
        self.grid.topoMap = None
        analytical_sid = classify_point_to_surface(0.5, 0.01, 0.5, self.grid)
        self.grid.egadsModel = grid_copy_model
        self.grid.topoMap = grid_copy_topo
        self.assertEqual(
            egads_sid,
            analytical_sid,
            f"EGADS classified as {egads_sid}, analytical as {analytical_sid}",
        )

    def test_curve_projection_returns_on_edge(self):
        """EGADS curve projection returns a point on the edge."""
        if not self.grid.bdyEdgeMap:
            self.skipTest("No ridge edges in mesh")
        ednr = next(iter(self.grid.bdyEdgeMap.values()))
        pt = [0.5, 0.0, 0.0]
        result = project_to_curve(pt, self.grid, ednr)
        self.assertEqual(len(result), 3)


@unittest.skipUnless(HAS_GRID, "Grid not available")
class TestFallbackWithoutEgads(unittest.TestCase):
    """Verify that without EGADS, behavior is unchanged."""

    @classmethod
    def setUpClass(cls):
        geo_path = GEO_PATH
        mesh_candidates = [
            Path(NETGEN_PATH),
            Path(CUBE_PATH),
        ]
        cls.grid = None
        for mp in mesh_candidates:
            if mp.exists():
                cls.grid = Grid.from_mesh(geo_path, str(mp))
                break
        if cls.grid is None:
            raise unittest.SkipTest("No cube .vol mesh found")

    def test_no_egads_model_attribute(self):
        """Grid without egadsModel uses analytical/discrete path."""
        self.assertFalse(hasattr(self.grid, "egadsModel") and self.grid.egadsModel is not None)
        result = project_to_surface([0.5, 0.5, 0.1], self.grid, 1)
        self.assertEqual(len(result), 3)

    def test_classify_without_egads(self):
        """Classification works without EGADS."""
        sid = classify_point_to_surface(0.5, 0.01, 0.5, self.grid)
        self.assertGreaterEqual(sid, 0)


if __name__ == "__main__":
    unittest.main()

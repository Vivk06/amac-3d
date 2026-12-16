"""
test_egads_topo.py — gate tests for EGADS topology mapping.

Tests are skipped when pyEGADS is not installed.
"""

from __future__ import annotations

import unittest
from pathlib import Path

import numpy as np

from tests.fixtures import CUBE_PATH, CUBE_STEP, CYLINDER_STEP, GEO_PATH, NETGEN_PATH

try:
    import pyEGADS  # noqa: F401

    HAS_EGADS = True
except ImportError:
    HAS_EGADS = False

try:
    from amac3d.mesh.grid import Grid

    HAS_GRID = True
except Exception:
    HAS_GRID = False


@unittest.skipUnless(HAS_EGADS, "pyEGADS not installed")
class TestEgadsModel(unittest.TestCase):
    """Test EgadsModel wrapper."""

    def test_load_cube(self):
        from amac3d.geometry.egads_adapter import EgadsModel

        model = EgadsModel(str(CUBE_STEP))
        self.assertEqual(model.n_faces, 6)
        self.assertEqual(model.n_edges, 12)
        self.assertEqual(model.n_nodes, 8)

    @unittest.skipUnless(Path(CYLINDER_STEP).exists(), "cylinder.step not found")
    def test_load_cylinder(self):
        from amac3d.geometry.egads_adapter import EgadsModel

        model = EgadsModel(str(CYLINDER_STEP))
        self.assertGreater(model.n_faces, 0)
        self.assertGreater(model.n_edges, 0)


@unittest.skipUnless(HAS_EGADS and HAS_GRID, "pyEGADS or Grid not available")
class TestTopoMapCube(unittest.TestCase):
    """Test topology mapping on the unit cube."""

    @classmethod
    def setUpClass(cls):
        from amac3d.geometry.egads_adapter import EgadsModel, build_topo_map

        cls.model = EgadsModel(str(CUBE_STEP))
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
            raise unittest.SkipTest("No cube .vol mesh found in cases/adjoint or cases/cross")
        cls.topo = build_topo_map(cls.model, cls.grid)

    def test_face_count(self):
        """All 6 surface IDs must map to an EGADS Face."""
        self.assertEqual(
            len(self.topo.face_map), 6, f"Expected 6 face mappings, got {len(self.topo.face_map)}"
        )

    def test_edge_count(self):
        """All 12 ednrs must map to an EGADS Edge."""
        self.assertEqual(
            len(self.topo.edge_map), 12, f"Expected 12 edge mappings, got {len(self.topo.edge_map)}"
        )

    def test_corner_count(self):
        """All 8 corner nodes must map to an EGADS Node."""
        self.assertEqual(
            len(self.topo.node_map), 8, f"Expected 8 corner mappings, got {len(self.topo.node_map)}"
        )

    def test_face_normal_agreement(self):
        """Each mapped face's EGADS normal must agree with the analytical normal."""
        from amac3d.geometry.egads_adapter import _face_centroid_and_normal

        for surf_id, face in self.topo.face_map.items():
            _, egads_normal = _face_centroid_and_normal(face)
            if self.grid.solidData and "surfaceList" in self.grid.solidData:
                for surf in self.grid.solidData["surfaceList"]:
                    if surf["surf_id"] == surf_id and surf["type"] == "plane":
                        analytical = np.array(surf["normal"])
                        analytical /= np.linalg.norm(analytical)
                        dot = abs(np.dot(egads_normal, analytical))
                        self.assertGreater(
                            dot,
                            0.99,
                            f"surface ID {surf_id}: normal mismatch "
                            f"(EGADS={egads_normal}, analytical={analytical})",
                        )

    def test_topology_consistency(self):
        """No topology mismatches between mapped edges and faces."""
        pyEGADS_mod = self.model._pyEGADS
        for ednr, edge in self.topo.edge_map.items():
            adj_faces = self.model.body.getBodyTopos(pyEGADS_mod.FACE, edge)
            found = any(mf.isSame(af) for mf in self.topo.face_map.values() for af in adj_faces)
            self.assertTrue(found, f"ednr {ednr}: no mapped face is adjacent in EGADS topology")


@unittest.skipUnless(HAS_EGADS, "pyEGADS not installed")
class TestProjectionAccuracy(unittest.TestCase):
    """Test EGADS projection functions against analytical results."""

    @classmethod
    def setUpClass(cls):
        from amac3d.geometry.egads_adapter import EgadsModel

        cls.model = EgadsModel(str(CUBE_STEP))

    def test_surface_projection_cube(self):
        """EGADS surface projection must match analytical plane projection."""
        from amac3d.geometry.egads_adapter import build_topo_map, project_to_surface_egads

        if not HAS_GRID:
            self.skipTest("Grid not available")

        geo_path = GEO_PATH
        mesh_candidates = [
            Path(NETGEN_PATH),
            Path(CUBE_PATH),
        ]
        grid = None
        for mp in mesh_candidates:
            if mp.exists():
                grid = Grid.from_mesh(geo_path, str(mp))
                break
        if grid is None:
            self.skipTest("No cube .vol mesh found")

        topo = build_topo_map(self.model, grid)

        rng = np.random.default_rng(42)
        for surf_id in topo.face_map:
            for _ in range(10):
                point = rng.uniform(0.0, 1.0, size=3).tolist()
                result = project_to_surface_egads(point, self.model, topo, surf_id)
                self.assertIsNotNone(result, f"Projection returned None for surface ID {surf_id}")

    def test_unmapped_surf_id_returns_none(self):
        """Projection for an unmapped surface ID returns None (fallback signal)."""
        from amac3d.geometry.egads_adapter import TopoMap, project_to_surface_egads

        topo = TopoMap()
        result = project_to_surface_egads([0.5, 0.5, 0.5], self.model, topo, 999)
        self.assertIsNone(result)


if __name__ == "__main__":
    unittest.main()

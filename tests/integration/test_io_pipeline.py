"""
test_io_pipeline.py — tests for I/O pipeline validation.

Tests:
    1. test_msh_roundtrip              — Grid → export .msh → validate_msh_file
    2. test_vol_conversion             — .msh → convert_msh_to_vol → validate_vol_file
    3. test_vol_with_edges             — .msh → outer convert(with_edges=True) → validate_vol_file
    4. test_boundary_tag_preservation  — .msh preserves 6 distinct surface physical IDs
    5. test_quality_preservation_through_io — signed volumes positive after roundtrip

Test mesh: cases/cross/input/mesh/cube1241.vol.
"""

from __future__ import annotations

import os
import tempfile
import unittest

from amac3d.mesh.mesh_io import (
    convert_msh_to_vol as _inner_convert,
)
from amac3d.mesh.mesh_io import (
    export_mesh,
    import_mesh,
    validate_msh_file,
    validate_vol_file,
)
from amac3d.numerics.metric import signed_volume
from tests.fixtures import GEO_PATH, load_test_mesh
from tools.convert_mesh import convert_msh_to_vol as _outer_convert

N_NODES = 1241
N_SURF_IDS = 6


class TestIOPipeline(unittest.TestCase):
    def test_msh_roundtrip(self):
        """Grid → export .msh → validate_msh_file: counts match, file is valid."""
        grid = load_test_mesh()
        n_tets_expected = sum(
            1 for t in range(len(grid.tetrahedra) // 4) if grid.tetrahedra[t * 4] != -1
        )

        with tempfile.TemporaryDirectory() as d:
            base = os.path.join(d, "mesh")
            export_mesh(grid, base, "msh")
            result = validate_msh_file(base + ".msh")

        self.assertFalse(result["errors"], f"validate_msh_file errors: {result['errors']}")
        self.assertTrue(result["valid"])
        self.assertEqual(result["n_nodes"], N_NODES)
        self.assertEqual(result["n_tets"], n_tets_expected)
        self.assertGreater(result["n_tris"], 0)

    def test_vol_conversion(self):
        """Grid → export .msh → convert_msh_to_vol → validate_vol_file: structure intact."""
        grid = load_test_mesh()

        with tempfile.TemporaryDirectory() as d:
            base = os.path.join(d, "mesh")
            export_mesh(grid, base, "msh")
            vol_path = base + ".vol"
            _inner_convert(base + ".msh", vol_path)
            result = validate_vol_file(vol_path)

        self.assertFalse(result["errors"], f"validate_vol_file errors: {result['errors']}")
        self.assertTrue(result["valid"])
        self.assertEqual(result["n_points"], N_NODES)
        self.assertGreater(result["n_volume_elements"], 0)
        self.assertGreater(result["n_surface_elements"], 0)

    def test_vol_with_edges(self):
        """tools.convert_mesh with with_edges=True produces edge segments in .vol."""
        grid = load_test_mesh()

        with tempfile.TemporaryDirectory() as d:
            base = os.path.join(d, "mesh")
            export_mesh(grid, base, "msh")
            vol_path = base + "_edges.vol"
            _outer_convert(base + ".msh", vol_path, geo_path=GEO_PATH, with_edges=True)
            result = validate_vol_file(vol_path)

        self.assertFalse(result["errors"], f"validate_vol_file errors: {result['errors']}")
        self.assertTrue(result["valid"])
        self.assertTrue(
            result["has_edge_segments"], "Expected has_edge_segments=True with with_edges=True"
        )

    def test_boundary_tag_preservation(self):
        """Exported .msh retains all 6 distinct surface physical IDs (not all-1)."""
        grid = load_test_mesh()

        with tempfile.TemporaryDirectory() as d:
            base = os.path.join(d, "mesh")
            export_mesh(grid, base, "msh")
            result = validate_msh_file(base + ".msh")

        self.assertTrue(result["valid"])
        surf_ids = result["surf_phys_ids"]
        self.assertEqual(
            len(surf_ids),
            N_SURF_IDS,
            f"Expected {N_SURF_IDS} distinct surface IDs, got {sorted(surf_ids)}",
        )

    def test_quality_preservation_through_io(self):
        """Signed volumes remain positive and tet count unchanged after roundtrip."""
        grid = load_test_mesh()
        coords = grid.coordinates
        tets = grid.tetrahedra
        n_tets = len(tets) // 4

        orig_svols = []
        for t in range(n_tets):
            if tets[t * 4] == -1:
                continue
            pts = [coords[tets[t * 4 + k] * 3 : tets[t * 4 + k] * 3 + 3] for k in range(4)]
            orig_svols.append(signed_volume(pts[0], pts[1], pts[2], pts[3]))

        self.assertGreater(min(orig_svols), 0.0, "Original mesh has inverted tetrahedra")

        with tempfile.TemporaryDirectory() as d:
            base = os.path.join(d, "mesh")
            export_mesh(grid, base, "msh")
            vol_path = base + "_reimport.vol"
            _inner_convert(base + ".msh", vol_path)
            data = import_mesh(vol_path)

        ri_coords = data["points"]
        ri_tets = data["tetrahedra"]
        n_tets_ri = len(ri_tets) // 4

        self.assertEqual(
            n_tets_ri,
            len(orig_svols),
            f"Tet count changed after roundtrip: {len(orig_svols)} → {n_tets_ri}",
        )

        ri_svols = []
        for t in range(n_tets_ri):
            pts = [ri_coords[ri_tets[t * 4 + k] * 3 : ri_tets[t * 4 + k] * 3 + 3] for k in range(4)]
            ri_svols.append(signed_volume(pts[0], pts[1], pts[2], pts[3]))

        self.assertGreater(
            min(ri_svols),
            0.0,
            f"Reimported mesh has inverted tets (min sv={min(ri_svols):.2e})",
        )
        self.assertAlmostEqual(
            min(ri_svols),
            min(orig_svols),
            delta=1e-14,
            msg=(
                f"Min signed volume changed after roundtrip: "
                f"{min(orig_svols):.16e} vs {min(ri_svols):.16e}"
            ),
        )


if __name__ == "__main__":
    unittest.main()

"""
test_surface_tags.py — surface-tag audit and surface-tag regression guards.

Which tests guard which behaviour:

  * **Audit sanity** — ``TestSurfaceTagAudit.test_input_cube_tags_clean``
    proves the auditor in ``tools/audit_surface_tags.py`` reports a known-good
    Netgen input mesh as perfectly tagged. If this fails, every later gate is
    meaningless.
  * **Sentinel hygiene** — ``test_sentinel_never_exported`` (a ``-1`` poked
    into ``bdyFaceMap`` can no longer reach an exported descriptor);
    ``test_split_never_stores_sentinel`` / ``test_collapse_deregisters_bdyfacemap``.
  * **faceSurfMap import/compaction** — ``TestFaceSurfMap``.
  * **faceSurfMap operator maintenance** — ``TestFaceSurfMapMaintenance``.
  * **Consumers read faceSurfMap first** — ``TestConsumerFaceSurfMap``,
    ``TestClassifyUsesFaceTag``.
  * **Converter robustness** — ``TestConverterRobustness`` (geometric face-classification repair,
    negative-id guard, io round-trip).
  * **Fixed-state integration pin** — ``test_configout_bridge3_clean``
    asserts a freshly regenerated ``cases/adjoint/output/default/bridge_3.vol`` audits clean
    (no negative ``surfnr`` descriptor).

Artifact-dependent tests skip when their ``output/`` file is absent, so a clean
checkout still passes.
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import unittest

from amac3d.base.adjacency import pack_face, unpack_face
from amac3d.drivers.adapt import adapt
from amac3d.mesh.mesh_io import _boundary_faces, export_vol, import_mesh
from amac3d.operators.collapse import collapse_pass
from amac3d.operators.split import split_pass
from tests.fixtures import (
    ADJOINT_RUN,
    CROSS_METRIC,
    CUBE_PATH,
    CYLINDER_RUN,
    GEO_PATH,
    METRIC_PATH,
    load_test_mesh,
)
from tools.audit_surface_tags import audit_vol, geo_face_surface, load_geo_surfaces

_REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

CUBE_VOL = CUBE_PATH
REORDER_METRIC = METRIC_PATH

_CONFIGOUT_B3 = os.path.join(ADJOINT_RUN, "bridge_3.vol")


class TestSurfaceTagAudit(unittest.TestCase):
    # ── Audit sanity ─────────────────────────────────────────────────

    def test_input_cube_tags_clean(self):
        """The auditor reports the pristine Netgen input mesh as fully correct."""
        report = audit_vol(CUBE_VOL, GEO_PATH)
        self.assertEqual(report["n_descriptors"], 6)
        self.assertEqual(report["negative_surfnr"], [])
        self.assertEqual(report["mismatched_faces"], 0)
        self.assertEqual(report["off_geometry_faces"], 0)

    # ── Fixed-state integration pin ──────────────────────────────────

    @unittest.skipUnless(
        os.path.exists(_CONFIGOUT_B3), "cases/adjoint/output/default/bridge_3.vol not present"
    )
    def test_configout_bridge3_clean(self):
        """A freshly regenerated default cube example bridge audits clean (was: surfnr=-2).

        Pins the end-to-end fix: the leaked -1 sentinel (7 descriptors, negative
        surfnr) is gone. Requires a regenerated artifact; a stale
        pre-fix file will fail this on purpose.
        """
        report = audit_vol(_CONFIGOUT_B3, GEO_PATH)
        self.assertEqual(report["n_descriptors"], 6)
        self.assertEqual(report["negative_surfnr"], [])
        self.assertEqual(
            report["mismatched_faces"], 0, f"corner bleed remains: {report['mismatch_detail']}"
        )

    def test_sentinel_never_exported(self):
        """A -1 poisoned into bdyFaceMap can no longer reach an exported descriptor.

        Pick a boundary
        face whose first vertex carries a valid surf-id, poison that node's map
        entry with -1, export, and audit: the writer's validity filter drops the
        sentinel, so the descriptor set stays clean.
        """
        grid = load_test_mesh()

        target = None
        for tri in _boundary_faces(grid.tetrahedra):
            if tri[0] in grid.bdyFaceMap:
                target = tri[0]
                break
        self.assertIsNotNone(target, "no boundary face with a mapped first vertex")
        grid.bdyFaceMap[target] = -1

        with tempfile.TemporaryDirectory() as d:
            vol_path = os.path.join(d, "leak.vol")
            export_vol(grid, vol_path)
            report = audit_vol(vol_path, GEO_PATH)

        self.assertEqual(report["negative_surfnr"], [])
        self.assertEqual(report["n_descriptors"], 6)

    # ── Map hygiene through operators ────────────────────────────────

    def test_split_never_stores_sentinel(self):
        """After a split pass, no -1/None survives in bdyFaceMap or bdyEdgeMap."""
        grid = load_test_mesh()
        split_pass(grid)
        self.assertTrue(
            all(v is not None and v >= 0 for v in grid.bdyFaceMap.values()),
            "bdyFaceMap holds an invalid surf-id after split_pass",
        )
        self.assertTrue(
            all(v is not None and v >= 0 for v in grid.bdyEdgeMap.values()),
            "bdyEdgeMap holds an invalid ednr after split_pass",
        )

    def test_collapse_deregisters_bdyfacemap(self):
        """After a collapse pass, bdyFaceMap holds no None (deregistration uses pop)."""
        grid = load_test_mesh()
        collapse_pass(grid)
        self.assertTrue(
            all(v is not None for v in grid.bdyFaceMap.values()),
            "bdyFaceMap holds a None after collapse_pass",
        )


class TestFaceSurfMap(unittest.TestCase):
    """Per-face surface map: import, storage, compaction."""

    def _oracle_disagreements(self, grid, surfaces):
        """Count faceSurfMap entries whose surface ID differs from the geo oracle."""
        co = grid.coordinates
        dis = 0
        for key, sid in grid.faceSurfMap.items():
            a, b, c = unpack_face(key)
            pa, pb, pc = co[3 * a : 3 * a + 3], co[3 * b : 3 * b + 3], co[3 * c : 3 * c + 3]
            if geo_face_surface(pa, pb, pc, surfaces) != sid:
                dis += 1
        return dis

    def test_facesurfmap_populated_from_vol(self):
        """Cube grid: 768 face entries, 0 disagreements with the geometric-classification oracle."""
        grid = load_test_mesh()
        surfaces = load_geo_surfaces(GEO_PATH)
        self.assertEqual(len(grid.faceSurfMap), 768)
        self.assertEqual(self._oracle_disagreements(grid, surfaces), 0)

    def test_facesurfmap_survives_compaction(self):
        """Marking an interior tet dead + compacting preserves the map's oracle-correctness."""
        grid = load_test_mesh()
        surfaces = load_geo_surfaces(GEO_PATH)

        # Pick a genuinely interior tet (all four faces shared → no -1 adjacency).
        interior = None
        for t in range(len(grid.adjacents) // 4):
            if grid.tetrahedra[4 * t] != -1 and all(
                grid.adjacents[4 * t + f] != -1 for f in range(4)
            ):
                interior = t
                break
        self.assertIsNotNone(interior, "no interior tet found")
        grid.tetrahedra[4 * interior : 4 * interior + 4] = [-1, -1, -1, -1]
        grid.cleanDeadElements()

        # Interior death leaves the boundary intact → all 768 faces persist, still correct.
        self.assertEqual(len(grid.faceSurfMap), 768)
        self.assertEqual(self._oracle_disagreements(grid, surfaces), 0)

    def test_import_mesh_backward_compatible(self):
        """The four original import_mesh keys keep their identity and lengths."""
        mesh = import_mesh(CUBE_VOL)
        for key in ("points", "bdytriangles", "tetrahedra", "edgeSegments"):
            self.assertIn(key, mesh)
        self.assertEqual(len(mesh["points"]), 1241 * 3)
        self.assertEqual(len(mesh["bdytriangles"]), 768 * 3)
        # Additive keys present and parallel (one tag per triangle).
        self.assertEqual(len(mesh["bdyTriangleTags"]), len(mesh["bdytriangles"]) // 3)
        self.assertEqual(len(mesh["faceDescriptors"]), 6)


class TestFaceSurfMapMaintenance(unittest.TestCase):
    """faceSurfMap stays complete + correct through operators."""

    def _audit_live_boundary(self, grid):
        """Return (missing_count, oracle_disagreements) over every live boundary face."""
        surfaces = load_geo_surfaces(GEO_PATH)
        co = grid.coordinates
        missing = 0
        disagree = 0
        for face in _boundary_faces(grid.tetrahedra):
            a, b, c = face[0], face[1], face[2]
            key = pack_face(a, b, c)
            if key not in grid.faceSurfMap:
                missing += 1
                continue
            oracle = geo_face_surface(
                co[3 * a : 3 * a + 3], co[3 * b : 3 * b + 3], co[3 * c : 3 * c + 3], surfaces
            )
            if oracle is not None and grid.faceSurfMap[key] != oracle:
                disagree += 1
        return missing, disagree

    def test_facesurfmap_after_split_pass(self):
        """Cube + cross metric, one split pass: 100% presence, 0 oracle disagreements."""
        grid = load_test_mesh(metric_path=CROSS_METRIC)
        split_pass(grid)
        missing, disagree = self._audit_live_boundary(grid)
        self.assertEqual(missing, 0, f"{missing} live boundary faces unmapped after split")
        self.assertEqual(disagree, 0, f"{disagree} oracle disagreements after split")

    def test_facesurfmap_after_collapse_pass(self):
        """Cube + reorder metric, one collapse pass: 100% presence, 0 disagreements."""
        grid = load_test_mesh(metric_path=REORDER_METRIC)
        collapse_pass(grid)
        missing, disagree = self._audit_live_boundary(grid)
        self.assertEqual(missing, 0, f"{missing} live boundary faces unmapped after collapse")
        self.assertEqual(disagree, 0, f"{disagree} oracle disagreements after collapse")

    def test_facesurfmap_after_full_iteration(self):
        """One full ABCD iteration (swap on): map stays complete + correct, no debug assert."""
        grid = load_test_mesh(metric_path=CROSS_METRIC)
        with tempfile.TemporaryDirectory() as d:
            adapt(grid, iterations=1, output_dir=d, enable_swap=True)
        missing, disagree = self._audit_live_boundary(grid)
        self.assertEqual(missing, 0, f"{missing} live boundary faces unmapped after adapt")
        self.assertEqual(disagree, 0, f"{disagree} oracle disagreements after adapt")


def _parse_msh_face_tags(msh_path):
    """{sorted (a,b,c) 0-based: physical id} for every triangle in a Gmsh 2.2 .msh."""
    tags = {}
    in_elems = False
    with open(msh_path) as f:
        for line in f:
            s = line.split()
            if not s:
                continue
            if s[0] == "$Elements":
                in_elems = True
                continue
            if s[0] == "$EndElements":
                break
            if in_elems and len(s) >= 8 and s[1] == "2":  # element type 2 = triangle
                phys = int(s[3])
                nodes = tuple(sorted(int(n) - 1 for n in s[5:8]))
                tags[nodes] = phys
    return tags


def _parse_vol_face_surf_ids(vol_path):
    """{sorted (a,b,c) 0-based: surf_id} for a Netgen .vol (surf_id = descriptor surfnr + 1)."""
    from tools.audit_surface_tags import parse_vol

    _pts, surf_elems, fds = parse_vol(vol_path)
    out = {}
    for fd_idx, _bc, a, b, c in surf_elems:
        surfnr = fds[fd_idx - 1][0] if 1 <= fd_idx <= len(fds) else -1
        out[tuple(sorted((a, b, c)))] = surfnr + 1
    return out


class TestConsumerFaceSurfMap(unittest.TestCase):
    """Consumers read faceSurfMap first: adapted exports are clean."""

    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.mkdtemp()
        grid = load_test_mesh(metric_path=CROSS_METRIC)
        adapt(grid, iterations=1, output_dir=cls._tmp, enable_swap=True)
        cls._vol = os.path.join(cls._tmp, "adapted.vol")
        cls._msh = os.path.join(cls._tmp, "adapted")  # export_mesh appends .msh
        export_vol(grid, cls._vol)
        from amac3d.mesh.mesh_io import export_mesh

        export_mesh(grid, cls._msh, "msh")

    @classmethod
    def tearDownClass(cls):
        import shutil

        shutil.rmtree(cls._tmp, ignore_errors=True)

    def test_adapted_export_vol_clean(self):
        """Adapted cube exports a .vol with 0 mismatches, 6 descriptors, no negative surfnr."""
        report = audit_vol(self._vol, GEO_PATH)
        self.assertEqual(report["negative_surfnr"], [])
        self.assertEqual(report["n_descriptors"], 6)
        self.assertEqual(
            report["mismatched_faces"], 0, f"corner bleed remains: {report['mismatch_detail']}"
        )

    def test_adapted_export_msh_tags_match_vol(self):
        """.msh physical ids agree per-face with the .vol surface tags (0 disagreements)."""
        msh_tags = _parse_msh_face_tags(self._msh + ".msh")
        vol_tags = _parse_vol_face_surf_ids(self._vol)
        self.assertEqual(set(msh_tags), set(vol_tags), "boundary face sets differ")
        disagree = [k for k in msh_tags if msh_tags[k] != vol_tags[k]]
        self.assertEqual(disagree, [], f"{len(disagree)} per-face tag disagreements")


class TestClassifyUsesFaceTag(unittest.TestCase):
    """classify_point_to_surface returns the face's own tag, not a neighbour's."""

    def test_classify_point_uses_face_tag(self):
        """At a corner face (all ridge/corner vertices), classify returns the oracle surface."""
        from amac3d.geometry.projection import classify_point_to_surface

        grid = load_test_mesh()
        surfaces = load_geo_surfaces(GEO_PATH)
        co = grid.coordinates

        target = None
        for f in _boundary_faces(grid.tetrahedra):
            if all(grid.pointLevels[v] >= 2 for v in (f[0], f[1], f[2])):
                target = (f[0], f[1], f[2])
                break
        self.assertIsNotNone(target, "no all-ridge/corner boundary face on cube")

        a, b, c = target
        pa, pb, pc = co[3 * a : 3 * a + 3], co[3 * b : 3 * b + 3], co[3 * c : 3 * c + 3]
        oracle = geo_face_surface(pa, pb, pc, surfaces)
        self.assertIsNotNone(oracle, "corner face has no unique analytical surface")
        cen = [(pa[i] + pb[i] + pc[i]) / 3.0 for i in range(3)]
        got = classify_point_to_surface(cen[0], cen[1], cen[2], grid)
        self.assertEqual(got, oracle, "classify_point_to_surface did not use the face's own tag")


_CYLINDER_B3_MSH = os.path.join(CYLINDER_RUN, "bridge_3.msh")
_CONVERTER = os.path.join(_REPO, "tools", "convert_mesh.py")

_NEG_TAG_MSH = """$MeshFormat
2.2 0 8
$EndMeshFormat
$Nodes
4
1 0 0 0
2 1 0 0
3 0 1 0
4 0 0 1
$EndNodes
$Elements
2
1 2 2 -1 1 1 2 3
2 4 2 1 1 1 2 3 4
$EndElements
"""


class TestConverterRobustness(unittest.TestCase):
    """Converter classifies/repairs surface tags with geometric face classification."""

    @unittest.skipUnless(
        os.path.exists(_CYLINDER_B3_MSH), "cases/cylinder/output/july2026/bridge_3.msh not present"
    )
    def test_converter_repairs_bad_tags(self):
        """Standalone converter with --geo retags a bad-tagged bridge to a clean .vol."""
        with tempfile.TemporaryDirectory() as d:
            out_vol = os.path.join(d, "repaired.vol")
            proc = subprocess.run(
                [sys.executable, _CONVERTER, _CYLINDER_B3_MSH, out_vol, "--geo", GEO_PATH],
                capture_output=True,
                text=True,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertTrue(os.path.exists(out_vol))
            report = audit_vol(out_vol, GEO_PATH)
            self.assertEqual(
                report["mismatched_faces"],
                0,
                f"repair left mismatches: {report['mismatch_detail']}",
            )
            self.assertEqual(report["n_descriptors"], 6)
            self.assertEqual(report["negative_surfnr"], [])

    def test_converter_rejects_negative_phys_id(self):
        """A -1 surface tag with no --geo must fail loudly, never write a negative surfnr."""
        with tempfile.TemporaryDirectory() as d:
            msh = os.path.join(d, "neg.msh")
            out_vol = os.path.join(d, "neg.vol")
            with open(msh, "w") as f:
                f.write(_NEG_TAG_MSH)
            proc = subprocess.run(
                [sys.executable, _CONVERTER, msh, out_vol], capture_output=True, text=True
            )
            self.assertNotEqual(proc.returncode, 0, "converter accepted a non-positive physical id")
            self.assertFalse(os.path.exists(out_vol), "a .vol was written despite the bad tag")
            # The library converter guards identically (raises before writing).
            from amac3d.mesh.mesh_io import convert_msh_to_vol

            with self.assertRaises(ValueError):
                convert_msh_to_vol(msh, os.path.join(d, "lib.vol"))

    def test_io_convert_msh_roundtrip(self):
        """export_mesh an adapted cube → io.convert_msh_to_vol → audit clean."""
        from amac3d.mesh.mesh_io import convert_msh_to_vol, export_mesh

        with tempfile.TemporaryDirectory() as d:
            grid = load_test_mesh(metric_path=CROSS_METRIC)
            adapt(grid, iterations=1, output_dir=d, enable_swap=True)
            msh = os.path.join(d, "adapted")
            export_mesh(grid, msh, "msh")
            out_vol = os.path.join(d, "roundtrip.vol")
            convert_msh_to_vol(msh + ".msh", out_vol)
            report = audit_vol(out_vol, GEO_PATH)
            self.assertEqual(
                report["mismatched_faces"], 0, f"roundtrip mismatches: {report['mismatch_detail']}"
            )
            self.assertEqual(report["negative_surfnr"], [])


if __name__ == "__main__":
    unittest.main()

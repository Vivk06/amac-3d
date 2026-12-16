"""
test_classification.py — tests for node/element classification.

Goal: no *misclassified* node — i.e. no node whose boundary level
disagrees with the mesh topology — and no interior face in the .vol surface
display segment.  A node is a *boundary node* iff it lies on at least one
boundary face (a triangular face shared by exactly one live tetrahedron).

    misclassified-as-surface  : pointLevels[n] >= 1 but n is not on any
                                boundary face (an interior node drawn/exported
                                as a surface element).
    misclassified-as-interior : pointLevels[n] == 0 but n is on a boundary face.

The pieces under test:
    - grid.py    : ``reclassify_node`` recomputes a node's level from topology
                   and repairs its boundary-set registration.
    - split.py   : ``bdy_edge_subdivide`` reconciles each new node via
                   ``reclassify_node`` so an interior chord midpoint between two
                   boundary endpoints is never registered as a surface node.
    - collapse.py: ``collapse_edge`` reclassifies the surviving node.
    - mesh_io.py / tools.convert_mesh : both .msh → .vol converters repair the surface
                   element list against the volume boundary, dropping interior
                   faces from the surface display segment.

Tests:
    1. test_reclassify_demotes_interior_node      — a corrupted interior node
       tagged surface is demoted and deregistered.
    2. test_reclassify_promotes_boundary_node     — a boundary node forced to
       interior is promoted back and re-registered.
    3. test_split_pass_zero_misclassified         — split_pass on the cube
       leaves zero misclassified nodes.
    4. test_collapse_pass_zero_misclassified      — collapse_pass on the cube
       leaves zero misclassified nodes.
    5. test_converters_drop_interior_surface_faces — both converters turn a
       .msh whose surface list contains an interior face into a .vol whose
       surface segment is exactly the volume boundary (zero interior nodes).

Test mesh: cases/cross/input/mesh/cube1241.vol (+ cube.geo, cases/adjoint adj_metric_reorder.sol).
"""

from __future__ import annotations

import os
import tempfile
import unittest
from collections import defaultdict

from amac3d.mesh.grid import Grid
from amac3d.mesh.mesh_io import convert_msh_to_vol as _inner_convert
from amac3d.operators.collapse import collapse_pass
from amac3d.operators.split import split_pass
from tests.fixtures import CUBE_PATH, GEO_PATH, METRIC_PATH
from tools.convert_mesh import convert_msh_to_vol as _outer_convert

# ──────────────── Topology helpers ─────────────────────────────────


def _boundary_nodes_from_tets(tet_iter):
    """Set of nodes on a face shared by exactly one tet, from (a,b,c,d) tuples."""
    fc = defaultdict(int)
    for a, b, c, d in tet_iter:
        for face in (
            tuple(sorted((b, c, d))),
            tuple(sorted((a, c, d))),
            tuple(sorted((a, b, d))),
            tuple(sorted((a, b, c))),
        ):
            fc[face] += 1
    bn = set()
    for f, k in fc.items():
        if k == 1:
            bn.update(f)
    return bn


def _grid_live_tets(grid):
    t = grid.tetrahedra
    for i in range(len(t) // 4):
        b = 4 * i
        if t[b] != -1:
            yield (t[b], t[b + 1], t[b + 2], t[b + 3])


def _count_misclassified(grid):
    """(interior_as_surface, boundary_as_interior) over live, non-dead nodes."""
    bn = _boundary_nodes_from_tets(_grid_live_tets(grid))
    levels = grid.pointLevels
    coords = grid.coordinates
    n_pts = len(coords) // 3
    as_surface = as_interior = 0
    for n in range(n_pts):
        if grid.dead_mask[n]:
            continue
        lv = levels[n] if n < len(levels) else 0
        if lv == -1:
            continue
        on_bdy = n in bn
        if lv >= 1 and not on_bdy:
            as_surface += 1
        elif lv == 0 and on_bdy:
            as_interior += 1
    return as_surface, as_interior


# ──────────────── .vol parsing for converter test ──────────────────


def _parse_vol(path):
    surf, tets = [], []
    with open(path) as f:
        lines = [ln.rstrip("\n") for ln in f]
    i, n = 0, len(lines)
    while i < n:
        tok = lines[i].strip()
        if tok == "surfaceelements":
            cnt = int(lines[i + 1].strip())
            for j in range(cnt):
                p = lines[i + 2 + j].split()
                np_ = int(p[4])
                surf.append(tuple(int(x) for x in p[5 : 5 + np_]))
            i += 2 + cnt
            continue
        if tok == "volumeelements":
            cnt = int(lines[i + 1].strip())
            for j in range(cnt):
                p = lines[i + 2 + j].split()
                np_ = int(p[1])
                tets.append(tuple(int(x) for x in p[2 : 2 + np_]))
            i += 2 + cnt
            continue
        i += 1
    return surf, tets


# Outer tet (1,2,3,4) with an INTERIOR center node 5 split into 4 sub-tets.
# Node 5 lies on no boundary face.  Face (1,2,5) is interior but deliberately
# listed as a surface triangle — the misclassification under test.
_DIRTY_MSH = """$MeshFormat
2.2 0 8
$EndMeshFormat
$Nodes
5
1 0.0 0.0 0.0
2 1.0 0.0 0.0
3 0.0 1.0 0.0
4 0.0 0.0 1.0
5 0.25 0.25 0.25
$EndNodes
$Elements
9
1 2 2 1 1 1 2 5
2 2 2 1 1 1 2 3
3 2 2 1 1 1 2 4
4 2 2 1 1 1 3 4
5 2 2 1 1 2 3 4
6 4 2 1 1 1 2 3 5
7 4 2 1 1 1 2 4 5
8 4 2 1 1 1 3 4 5
9 4 2 1 1 2 3 4 5
$EndElements
"""


class TestClassification(unittest.TestCase):
    # ── reclassify_node primitive ────────────────────────────────────

    def test_reclassify_demotes_interior_node(self):
        """A corrupted interior node tagged surface is demoted and purged."""
        grid = Grid.from_mesh(GEO_PATH, CUBE_PATH, METRIC_PATH)
        self.assertEqual(_count_misclassified(grid), (0, 0))

        bn = _boundary_nodes_from_tets(_grid_live_tets(grid))
        interior = next(
            n
            for n in range(len(grid.coordinates) // 3)
            if grid.coordinates[n * 3] is not None and n not in bn and grid.pointLevels[n] == 0
        )

        # Corrupt: pretend the interior node is a surface node.
        grid.pointLevels[interior] = 1
        grid.bdyPoints.append(interior)
        grid.bdyFacePoints.append(interior)
        grid.bdyFaceMap[interior] = 1
        self.assertEqual(_count_misclassified(grid)[0], 1, "setup error: corruption not detected")

        level = grid.reclassify_node(interior)
        self.assertEqual(level, 0, "reclassify_node did not demote interior node")
        self.assertEqual(grid.pointLevels[interior], 0)
        self.assertNotIn(interior, grid.bdyFaceMap)
        self.assertNotIn(interior, grid.bdyPoints)
        self.assertEqual(_count_misclassified(grid), (0, 0))

    def test_reclassify_promotes_boundary_node(self):
        """A boundary node wrongly marked interior is promoted and registered."""
        grid = Grid.from_mesh(GEO_PATH, CUBE_PATH, METRIC_PATH)
        bn = _boundary_nodes_from_tets(_grid_live_tets(grid))
        surf_node = next(
            n for n in range(len(grid.coordinates) // 3) if n in bn and grid.pointLevels[n] == 1
        )

        # Corrupt: pretend the surface node is interior.
        grid.pointLevels[surf_node] = 0
        if surf_node in grid.bdyPoints:
            grid.bdyPoints[grid.bdyPoints.index(surf_node)] = -1
        grid.bdyPointsSet.discard(surf_node)
        grid.bdyFaceMap.pop(surf_node, None)
        self.assertEqual(_count_misclassified(grid)[1], 1, "setup error: corruption not detected")

        level = grid.reclassify_node(surf_node)
        self.assertGreaterEqual(level, 1, "reclassify_node did not promote node")
        self.assertIn(surf_node, grid.bdyPoints)
        self.assertEqual(_count_misclassified(grid), (0, 0))

    # ── Operator-level checks: zero misclassified nodes ──────────────

    def test_split_pass_zero_misclassified(self):
        """split_pass on the cube leaves zero misclassified nodes."""
        grid = Grid.from_mesh(GEO_PATH, CUBE_PATH, METRIC_PATH)
        self.assertEqual(_count_misclassified(grid), (0, 0))
        n_before = sum(1 for _ in _grid_live_tets(grid))
        split_pass(grid)
        self.assertGreater(
            sum(1 for _ in _grid_live_tets(grid)),
            n_before,
            "split_pass created no tets — nothing exercised",
        )
        self.assertEqual(
            _count_misclassified(grid),
            (0, 0),
            "split_pass left nodes whose level disagrees with topology",
        )

    def test_collapse_pass_zero_misclassified(self):
        """collapse_pass on the cube leaves zero misclassified nodes."""
        grid = Grid.from_mesh(GEO_PATH, CUBE_PATH, METRIC_PATH)
        self.assertEqual(_count_misclassified(grid), (0, 0))
        collapse_pass(grid)
        grid.cleanDeadElements()
        self.assertEqual(
            _count_misclassified(grid),
            (0, 0),
            "collapse_pass left nodes whose level disagrees with topology",
        )

    def test_boundary_face_cache_matches_fresh_scan(self):
        """After a split pass the cached classification equals a fresh scan."""
        import random

        from amac3d.geometry.projection import classify_point_to_surface

        grid = Grid.from_mesh(GEO_PATH, CUBE_PATH, METRIC_PATH)
        split_pass(grid)
        rng = random.Random(7)
        pts = [(rng.random(), rng.random(), rng.random()) for _ in range(200)]
        grid._bdy_faces_cache = None
        fresh = [classify_point_to_surface(x, y, z, grid) for x, y, z in pts]
        self.assertIsNotNone(grid._bdy_faces_cache)
        cached = [classify_point_to_surface(x, y, z, grid) for x, y, z in pts]
        self.assertEqual(cached, fresh)
        grid._bdy_faces_cache = None
        rescanned = [classify_point_to_surface(x, y, z, grid) for x, y, z in pts]
        self.assertEqual(rescanned, fresh)

    @staticmethod
    def _reference_bdy_faces(grid):
        tets = grid.tetrahedra
        face_count = defaultdict(int)
        for t in range(len(tets) // 4):
            base = 4 * t
            tet = [tets[base + k] for k in range(4)]
            for fi in [(1, 2, 3), (0, 2, 3), (0, 1, 3), (0, 1, 2)]:
                f = tuple(sorted([tet[fi[0]], tet[fi[1]], tet[fi[2]]]))
                face_count[f] += 1
        return [f for f, c in face_count.items() if c == 1]

    def test_boundary_face_list_matches_python_scan(self):
        """The vectorised boundary-face list equals the Python scan, in order."""
        from amac3d.geometry.projection import _boundary_face_list

        grid = Grid.from_mesh(GEO_PATH, CUBE_PATH, METRIC_PATH)
        got = _boundary_face_list(grid)
        self.assertEqual(got, self._reference_bdy_faces(grid))
        self.assertTrue(all(type(v) is int for f in got for v in f))
        split_pass(grid)
        grid._bdy_faces_cache = None
        self.assertEqual(_boundary_face_list(grid), self._reference_bdy_faces(grid))
        for t in (0, 5, 17, 40):
            grid.tetrahedra[4 * t : 4 * t + 4] = -1
        grid._bdy_faces_cache = None
        self.assertEqual(_boundary_face_list(grid), self._reference_bdy_faces(grid))

    # ── Converter repair: interior faces out of the surface segment ──

    def test_converters_drop_interior_surface_faces(self):
        """Both .msh→.vol converters repair the surface segment to the boundary.

        The input .msh lists interior face (1,2,5) — touching interior node 5 —
        as a surface triangle.  After conversion the .vol surface segment must
        be exactly the volume boundary: no surface element off the boundary and
        no interior node (node 5) drawn as surface.
        """
        with tempfile.TemporaryDirectory() as d:
            msh = os.path.join(d, "dirty.msh")
            with open(msh, "w") as f:
                f.write(_DIRTY_MSH)

            for label, convert in (("io", _inner_convert), ("convert_mesh", _outer_convert)):
                vol = os.path.join(d, f"{label}.vol")
                convert(msh, vol)
                surf, tets = _parse_vol(vol)
                boundary = _boundary_nodes_from_tets(tets)
                bf = set()
                fc = defaultdict(int)
                for a, b, c, dd in tets:
                    for face in (
                        tuple(sorted((b, c, dd))),
                        tuple(sorted((a, c, dd))),
                        tuple(sorted((a, b, dd))),
                        tuple(sorted((a, b, c))),
                    ):
                        fc[face] += 1
                bf = {f for f, k in fc.items() if k == 1}

                non_boundary = [t for t in surf if tuple(sorted(t)) not in bf]
                surf_nodes = set(v for t in surf for v in t)
                interior_as_surface = surf_nodes - boundary

                self.assertEqual(
                    non_boundary,
                    [],
                    f"[{label}] surface segment still lists interior faces: {non_boundary}",
                )
                self.assertEqual(
                    interior_as_surface,
                    set(),
                    f"[{label}] interior node(s) still in surface segment: {interior_as_surface}",
                )


if __name__ == "__main__":
    unittest.main()

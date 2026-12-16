"""
test_hanging_nodes.py — tests for hanging-node (T-junction) freedom.

A hanging node is a boundary node lying strictly inside a boundary edge it is
not an endpoint of — a non-conforming T-junction.  These can only appear if an
edge is split in some incident tets but not all.  The Recent Engine's
subdivide_shell operates on the complete shell (shell_of_edge =
ballOfNode[p1] ∩ ballOfNode[p2]), so a correctly registered ballOfNode yields
zero hanging nodes, including for open-fan boundary splits.

Tests:
    1. test_detector_flags_known_tjunction — positive control: a hand-built
       T-junction is detected (the detector is not vacuously zero).
    2. test_initial_meshes_conforming     — cube and netgen load with 0 hanging.
    3. test_no_hanging_after_split_cube    — 2 split passes on cube → 0 hanging,
       and open-fan boundary splits actually occur (path is exercised).
    4. test_no_hanging_after_split_netgen  — split pass on netgen → 0 hanging.

Test meshes: cases/cross/input/mesh/cube1241.vol,
cases/adjoint/input/mesh/netgen_prev.vol.
"""

from __future__ import annotations

import os
import unittest
from collections import defaultdict

import numpy as np

from amac3d.mesh.grid import Grid
from amac3d.operators.collapse import collapse_pass
from amac3d.operators.smooth import smooth_pass
from amac3d.operators.split import count_hanging_nodes, split_pass
from amac3d.operators.swap import local_reconnection
from tests.fixtures import CUBE_PATH, GEO_PATH, METRIC_PATH, NETGEN_PATH


def _count_overshared_faces(grid) -> int:
    """Count faces incident to more than two live tets (non-manifold overlap)."""
    tets = grid.tetrahedra
    counts = defaultdict(int)
    for t in range(len(tets) // 4):
        if tets[4 * t] == -1:
            continue
        v = (tets[4 * t], tets[4 * t + 1], tets[4 * t + 2], tets[4 * t + 3])
        for f in ((v[1], v[2], v[3]), (v[0], v[2], v[3]), (v[0], v[1], v[3]), (v[0], v[1], v[2])):
            counts[tuple(sorted(f))] += 1
    return sum(1 for c in counts.values() if c > 2)


class _FlatMesh:
    """Minimal stand-in exposing the flat arrays count_hanging_nodes reads."""

    def __init__(self, coordinates, tetrahedra):
        self.coordinates = coordinates
        self.tetrahedra = np.array(tetrahedra, dtype=np.int32)


class TestHangingNodes(unittest.TestCase):
    def test_detector_flags_known_tjunction(self):
        """Positive control: a node placed mid-edge of a boundary edge is flagged."""
        # Tet A = (0,1,2,3): edge (0,1) lies on boundary faces (0,1,2),(0,1,3).
        # Tets B,C introduce node 4 = midpoint of edge (0,1) as a boundary
        # vertex, creating a genuine T-junction on edge (0,1).
        coords = [
            0.0,
            0.0,
            0.0,  # 0
            2.0,
            0.0,
            0.0,  # 1
            0.0,
            2.0,
            0.0,  # 2
            0.0,
            0.0,
            2.0,  # 3
            1.0,
            0.0,
            0.0,  # 4  (midpoint of 0-1)
            1.0,
            0.0,
            -2.0,  # 5
        ]
        tets = [
            0,
            1,
            2,
            3,
            0,
            4,
            2,
            5,
            4,
            1,
            2,
            5,
        ]
        mesh = _FlatMesh(coords, tets)
        self.assertGreaterEqual(
            count_hanging_nodes(mesh),
            1,
            "Detector failed to flag a hand-built T-junction (node 4 on edge 0-1)",
        )

    def test_initial_meshes_conforming(self):
        """Both input meshes are conforming on load: zero hanging nodes."""
        for path in (CUBE_PATH, NETGEN_PATH):
            grid = Grid.from_mesh(GEO_PATH, path, METRIC_PATH)
            self.assertEqual(
                count_hanging_nodes(grid),
                0,
                f"Input mesh {os.path.basename(path)} has hanging nodes on load",
            )

    def test_no_hanging_after_split_cube(self):
        """Two split passes on the cube produce zero hanging nodes.

        Also asserts boundary (open-fan) edges are actually split, so the
        open-fan code path is genuinely exercised — a vacuous 0 is impossible.
        """
        grid = Grid.from_mesh(GEO_PATH, CUBE_PATH, METRIC_PATH)
        self.assertEqual(count_hanging_nodes(grid), 0)

        n_bdy_before = sum(1 for p in grid.bdyPoints if True)
        split_pass(grid)
        self.assertEqual(
            count_hanging_nodes(grid),
            0,
            "Hanging nodes appeared after first split pass on cube",
        )
        # Boundary points grew → boundary (open-fan) edges were split.
        n_bdy_after = sum(1 for p in grid.bdyPoints if True)
        self.assertGreater(
            n_bdy_after,
            n_bdy_before,
            "No boundary edges were split — open-fan path not exercised",
        )

        split_pass(grid)
        self.assertEqual(
            count_hanging_nodes(grid),
            0,
            "Hanging nodes appeared after second split pass on cube",
        )

    def test_no_hanging_after_split_netgen(self):
        """A split pass on the netgen mesh produces zero hanging nodes."""
        grid = Grid.from_mesh(GEO_PATH, NETGEN_PATH, METRIC_PATH)
        self.assertEqual(count_hanging_nodes(grid), 0)
        split_pass(grid)
        self.assertEqual(
            count_hanging_nodes(grid),
            0,
            "Hanging nodes appeared after split pass on netgen mesh",
        )


class TestSwapManifold(unittest.TestCase):
    """
    Regression for the edge-swap manifold bug: get_edge_swap_configs could
    accept a re-triangulation whose tets overlap mesh outside the shell
    (non-convex equatorial ring), producing faces shared by >2 tets, which
    cascaded into non-manifold boundary edges and hanging nodes over the
    full adapt cycle.  perform_edge_swap now rejects such configs.
    """

    def _prepped_cube(self) -> Grid:
        # Reproduce the mesh state the swap pass sees inside adapt(): a
        # coarsen + smooth + refine sequence that creates poor-quality tets.
        grid = Grid.from_mesh(GEO_PATH, CUBE_PATH, METRIC_PATH)
        collapse_pass(grid)
        grid.cleanDeadElements()
        smooth_pass(grid)
        split_pass(grid)
        return grid

    def test_swap_creates_no_overlapping_tets(self):
        """A swap pass produces zero faces shared by >2 tets."""
        grid = self._prepped_cube()
        self.assertEqual(_count_overshared_faces(grid), 0, "Mesh already corrupt before swap")
        local_reconnection(grid, criterion="min-dihedral", max_passes=1, verbose=False)
        grid.cleanDeadElements()
        self.assertEqual(
            _count_overshared_faces(grid),
            0,
            "Edge swap created tetrahedra overlapping non-shell mesh (faces shared by >2 tets)",
        )

    def test_swap_creates_no_hanging_nodes(self):
        """A swap pass leaves the boundary conforming (zero hanging nodes)."""
        grid = self._prepped_cube()
        local_reconnection(grid, criterion="min-dihedral", max_passes=1, verbose=False)
        grid.cleanDeadElements()
        self.assertEqual(
            count_hanging_nodes(grid),
            0,
            "Swap pass introduced hanging nodes (boundary T-junctions)",
        )


if __name__ == "__main__":
    unittest.main()

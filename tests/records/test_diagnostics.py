# tests/test_diagnostics.py
"""Mesh diagnostics, migrated from run/diagnose_flat.py and
run/diagnose_protrusions.py.

The original scripts hardcoded the cube ([0,1]^3, specific bridge/vtk files) and
reimplemented signed-volume and mesh parsing inline. Here the same checks are
expressed as parameterizable unittest cases that reuse amac3d/metric.signed_volume,
amac3d/metric.volume_abs, and Grid.from_mesh — no reimplementation.
"""

import glob
import os
import tempfile
import unittest

from amac3d.mesh.grid import Grid
from amac3d.mesh.mesh_io import convert_msh_to_vol
from amac3d.numerics.metric import signed_volume, volume_abs
from tests.fixtures import ADJOINT_RUN, CUBE_PATH, GEO_PATH, METRIC_PATH

CUBE_MESH = CUBE_PATH

# Default bounds for the unit cube: (lo_corner, hi_corner)
UNIT_CUBE_BOUNDS = ((0.0, 0.0, 0.0), (1.0, 1.0, 1.0))


def _live_tets(grid):
    """Yield (tet_index, pa, pb, pc, pd) for every live tet, skipping the
    -1 dead-tet sentinel."""
    tets = grid.tetrahedra
    coords = grid.coordinates
    for ti in range(len(tets) // 4):
        a, b, c, d = tets[4 * ti : 4 * ti + 4]
        if a == -1:
            continue
        yield (
            ti,
            coords[3 * a : 3 * a + 3],
            coords[3 * b : 3 * b + 3],
            coords[3 * c : 3 * c + 3],
            coords[3 * d : 3 * d + 3],
        )


def check_flat_tets(grid, flat_eps=1e-10):
    """Return list of (tet_index, volume) for flat/degenerate tets
    (absolute volume below flat_eps)."""
    flats = []
    for ti, pa, pb, pc, pd in _live_tets(grid):
        vol = volume_abs(pa, pb, pc, pd)
        if vol < flat_eps:
            flats.append((ti, vol))
    return flats


def check_inverted_tets(grid):
    """Return list of (tet_index, signed_volume) for tets with signed
    volume < 0 (inverted orientation)."""
    inverted = []
    for ti, pa, pb, pc, pd in _live_tets(grid):
        sv = signed_volume(pa, pb, pc, pd)
        if sv < 0:
            inverted.append((ti, sv))
    return inverted


def check_protrusions(grid, bounds=UNIT_CUBE_BOUNDS, tol=1e-9):
    """Return list of (node_index, (x, y, z)) for live nodes with any
    coordinate outside bounds by more than tol."""
    lo, hi = bounds
    coords = grid.coordinates
    protrusions = []
    for ni in range(len(coords) // 3):
        x, y, z = coords[3 * ni : 3 * ni + 3]
        if x is None:  # dead node sentinel [None, None, None]
            continue
        p = (x, y, z)
        if any(p[k] < lo[k] - tol or p[k] > hi[k] + tol for k in range(3)):
            protrusions.append((ni, p))
    return protrusions


class TestFlatTetDiagnostic(unittest.TestCase):
    """Parameterizable flat-tet diagnostic, replacing run/diagnose_flat.py."""

    def _run(self, grid, flat_eps=1e-10):
        flats = check_flat_tets(grid, flat_eps)
        inverted = check_inverted_tets(grid)
        return flats, inverted

    def test_cube_baseline_no_flat_tets(self):
        grid = Grid.from_mesh(GEO_PATH, CUBE_MESH, METRIC_PATH)
        flats, inverted = self._run(grid)
        self.assertEqual(
            len(flats), 0, f"Expected 0 flat tets in baseline cube; got {len(flats)}: {flats[:5]}"
        )
        self.assertEqual(
            len(inverted), 0, f"Expected 0 inverted tets; got {len(inverted)}: {inverted[:5]}"
        )


class TestProtrusionDiagnostic(unittest.TestCase):
    """Parameterizable protrusion diagnostic, replacing run/diagnose_protrusions.py."""

    def _run(self, grid, bounds=UNIT_CUBE_BOUNDS, tol=1e-9):
        return check_protrusions(grid, bounds, tol)

    def test_cube_baseline_no_protrusions(self):
        grid = Grid.from_mesh(GEO_PATH, CUBE_MESH, METRIC_PATH)
        protrusions = self._run(grid)
        self.assertEqual(
            len(protrusions),
            0,
            f"Expected 0 protrusions in baseline cube; got {len(protrusions)}: {protrusions[:5]}",
        )


def _latest_bridge_msh():
    """Return the highest-numbered `cases/adjoint/output/default/bridge_N.msh`, or None.

    `adapt.py` writes one bridge per outer pass (`bridge_0.msh`, `bridge_1.msh`,
    ...); there is no `bridge_final.msh`. The last one written is the adapted
    result to audit."""
    candidates = glob.glob(os.path.join(ADJOINT_RUN, "bridge_*.msh"))

    def _idx(path):
        stem = os.path.splitext(os.path.basename(path))[0]  # "bridge_N"
        try:
            return int(stem.rsplit("_", 1)[1])
        except IndexError, ValueError:
            return -1

    return max(candidates, key=_idx) if candidates else None


def _load_adapted_grid(msh_path):
    """Load an adapted Gmsh `.msh` into a Grid for geometric diagnostics.

    `Grid.from_mesh`/`import_mesh` read Netgen `.vol` only — a `.msh` silently
    parses to an empty mesh, then `Grid.from_mesh` dies in the octree build.
    Bridge through `io.convert_msh_to_vol` into a temp `.vol`, then load. No
    metric is attached: the flat/inverted/protrusion checks are purely
    geometric (coordinates + tetrahedra), and the baseline cube metric does not
    match the adapted node count anyway.
    """
    fd, vol_path = tempfile.mkstemp(suffix=".vol")
    os.close(fd)
    try:
        convert_msh_to_vol(msh_path, vol_path)
        return Grid.from_mesh(GEO_PATH, vol_path, metric_path=None)
    finally:
        os.remove(vol_path)


ADAPTED_MESH = _latest_bridge_msh()


@unittest.skipUnless(
    ADAPTED_MESH is not None,
    "no adapted mesh present — run `python -m run cases/adjoint/input/configs/adjoint.toml default --threads 4` first",
)
class TestAdaptedMeshDiagnostics(unittest.TestCase):
    """The post-adaptation checks the original run/ scripts actually performed.

    Note: `Grid.from_mesh` runs `_normalise_tet_orientation` on load, so
    `check_inverted_tets` is a weak post-condition here (winding is repaired on
    the way in). The flat-tet and protrusion checks retain full value."""

    def test_adapted_no_flat_or_inverted_tets(self):
        grid = _load_adapted_grid(ADAPTED_MESH)
        self.assertEqual(len(check_flat_tets(grid)), 0)
        self.assertEqual(len(check_inverted_tets(grid)), 0)

    def test_adapted_no_protrusions(self):
        grid = _load_adapted_grid(ADAPTED_MESH)
        self.assertEqual(len(check_protrusions(grid)), 0)


if __name__ == "__main__":
    unittest.main()

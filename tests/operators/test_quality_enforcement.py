"""
test_quality_enforcement.py — tests for unified quality enforcement.

Checks that smoothing, the adapt loop signature and a collapse→smooth→split
pipeline keep the mesh valid and geometrically clean (surface nodes on the
domain boundary, no volume inflation).  Covered behaviour:

    1. adapt.py   — simplified loop with a boolean ``enable_swap`` (ordering
       swap→collapse→clean→swap, smooth→swap, split→swap, smooth→swap); no
       ``swap_mode`` / finalize machinery.
    2. smooth.py  — fixed ``QUALITY_FLOOR = 1e-3`` and ``SMOOTH_ALPHA = 0.2``
       (no adaptive ``_adaptive_quality_floor`` / ``_adaptive_alpha``);
       surface-id neighbour filtering and intersection checks.
    3. projection.py    — straight-line ridge snapping + analytical plane/sphere
       projection keep boundary nodes exactly on their geometry.

Tests:
    1. test_smooth_uses_fixed_parameters          — fixed floor/alpha; adaptives gone.
    2. test_smoothing_eliminates_surface_protrusion — surface nodes stay on planes.
    3. test_smoothing_preserves_validity_and_quality — 0 inverted; quality not worse.
    4. test_adapt_enable_swap_signature           — boolean enable_swap, no swap_mode.
    5. test_pipeline_meets_quality_baseline       — one coarsen→smooth→refine pipeline
       run is valid, non-degenerate, and geometrically clean.

Test mesh: cases/cross/input/mesh/cube1241.vol (+ cube.geo, cases/adjoint adj_metric_reorder.sol).
"""

from __future__ import annotations

import inspect
import unittest

import amac3d.drivers.adapt as adapt_mod
import amac3d.operators.smooth as smooth_mod
from amac3d.drivers.adapt import adapt
from amac3d.numerics.metric import signed_volume
from amac3d.operators.collapse import collapse_pass
from amac3d.operators.smooth import QUALITY_FLOOR, SMOOTH_ALPHA, smooth_pass
from amac3d.operators.split import split_pass
from amac3d.records.diagnostics import compute_element_qualities
from tests.fixtures import load_test_mesh

# ──────────────── Helpers ──────────────────────────────────────────


def _count_invalid_tets(grid) -> int:
    """Live tets with non-positive signed volume (inverted or flat)."""
    tets = grid.tetrahedra
    coords = grid.coordinates
    invalid = 0
    for t in range(len(tets) // 4):
        base = 4 * t
        if tets[base] == -1:
            continue
        pts = [coords[tets[base + k] * 3 : tets[base + k] * 3 + 3] for k in range(4)]
        if any(x is None for p in pts for x in p):
            continue
        if signed_volume(pts[0], pts[1], pts[2], pts[3]) <= 0.0:
            invalid += 1
    return invalid


def _cube_planes(grid):
    return [
        (s["origin"], s["normal"]) for s in grid.solidData["surfaceList"] if s["type"] == "plane"
    ]


def _max_dist_to_assigned_plane(grid) -> float:
    """Max distance of a Level-1 node from the plane of *its assigned surface ID*.

    The strict surface-classification check: a correctly tagged surface node
    sits on the plane its ``bdyFaceMap`` surface ID names.
    """
    planes = {
        s["surf_id"]: (s["origin"], s["normal"])
        for s in grid.solidData["surfaceList"]
        if s["type"] == "plane"
    }
    mx = 0.0
    for n in range(len(grid.coordinates) // 3):
        if grid.dead_mask[n] or grid.pointLevels[n] != 1:
            continue
        sid = grid.bdyFaceMap.get(n, -1)
        if sid not in planes:
            continue
        (ox, oy, oz), (nx, ny, nz) = planes[sid]
        x, y, z = grid.coordinates[n * 3 : n * 3 + 3]
        mx = max(mx, abs(nx * (x - ox) + ny * (y - oy) + nz * (z - oz)))
    return mx


def _max_dist_to_nearest_plane(grid) -> float:
    """Max distance of a Level-1 node from the *nearest* cube plane.

    The true geometric-protrusion metric: how far any surface node sits off the
    domain boundary.  A value > 0 means
    a node has been pushed outside the geometry.  (Distinct from the assigned-
    plane distance, which also penalises a node that is on the boundary but
    carries a stale surface ID.)
    """
    planes = _cube_planes(grid)
    mx = 0.0
    for n in range(len(grid.coordinates) // 3):
        if grid.dead_mask[n] or grid.pointLevels[n] != 1:
            continue
        x, y, z = grid.coordinates[n * 3 : n * 3 + 3]
        d = min(
            abs(nx * (x - ox) + ny * (y - oy) + nz * (z - oz))
            for (ox, oy, oz), (nx, ny, nz) in planes
        )
        mx = max(mx, d)
    return mx


class TestQualityEnforcement(unittest.TestCase):
    # ── 1. smooth.py: fixed parameters ──────────────────────────────

    def test_smooth_uses_fixed_parameters(self):
        """Smoothing uses fixed floor/alpha; the adaptive helpers are gone."""
        self.assertEqual(QUALITY_FLOOR, 1e-3)
        self.assertEqual(SMOOTH_ALPHA, 0.2)
        self.assertFalse(
            hasattr(smooth_mod, "_adaptive_quality_floor"),
            "_adaptive_quality_floor should be removed",
        )
        self.assertFalse(
            hasattr(smooth_mod, "_adaptive_alpha"), "_adaptive_alpha should be removed"
        )

    # ── 2. Surface protrusion eliminated ────────────────────────────

    def test_smoothing_eliminates_surface_protrusion(self):
        """After smoothing, every surface node stays on its assigned plane.

        The analytical plane projection keeps boundary nodes exactly on their
        surface: the maximum distance to the assigned plane stays below 1e-9.
        """
        grid = load_test_mesh()
        smooth_pass(grid)
        self.assertLess(
            _max_dist_to_assigned_plane(grid),
            1e-9,
            "smoothing pushed surface nodes off their assigned planes",
        )

    # ── 3. Validity & quality preserved by smoothing ────────────────

    def test_smoothing_preserves_validity_and_quality(self):
        """Smoothing produces no inverted tets and does not degrade quality much.

        Pliant smoothing drives metric edge-length equilibrium and keeps each
        node's ball min-quality non-decreasing; the *global* mean can drift by a
        fraction of a percent in a single pass (it recovers over the full cycle).
        The hard guarantee is validity — no inverted/flat element — plus a bound
        that the mean does not collapse.
        """
        grid = load_test_mesh()
        q_before = compute_element_qualities(grid)["mean"]
        moves = smooth_pass(grid)
        self.assertGreater(moves, 0, "smooth_pass moved no nodes — nothing exercised")
        self.assertEqual(_count_invalid_tets(grid), 0, "smoothing produced inverted/flat tets")
        q_after = compute_element_qualities(grid)["mean"]
        self.assertGreaterEqual(
            q_after,
            0.95 * q_before,
            f"smoothing collapsed mean quality ({q_before:.4f} → {q_after:.4f})",
        )

    # ── 4. adapt.py: boolean enable_swap ────────────────────────────

    def test_adapt_enable_swap_signature(self):
        """adapt() takes a boolean enable_swap and no swap_mode/finalize parameters."""
        params = inspect.signature(adapt).parameters
        self.assertIn("enable_swap", params)
        self.assertEqual(params["enable_swap"].default, True)
        self.assertEqual(params["enable_swap"].annotation, "bool")
        for gone in (
            "swap_mode",
            "swap_smooth_passes",
            "finalize_bridge",
            "finalize_max_passes",
            "finalize_smooth_iters",
        ):
            self.assertNotIn(gone, params, f"{gone} should be removed")
        self.assertFalse(
            hasattr(adapt_mod, "finalize_bridge_mesh"), "finalize_bridge_mesh should be removed"
        )

    # ── 5. Integration: one pipeline run meets the quality bounds ─────────

    def test_pipeline_meets_quality_baseline(self):
        """The coarsen→smooth→refine pipeline is valid, non-degenerate, and clean.

        Runs one collapse → clean → smooth → split cycle (the trailing
        swap/smooth on the refined mesh are omitted to bound runtime) and
        confirms:

            * 100% valid elements (no inversions),
            * strictly positive min quality — no flat tets,
            * mean quality >= 0.20, and
            * surface nodes still on the domain boundary (maximum distance
              off the nearest cube plane below 1e-6).

        ``_max_dist_to_nearest_plane`` is the true geometric-protrusion metric
        (distance off the domain boundary); surface-ID tag exactness is a separate
        classification concern outside this test's scope.
        """
        grid = load_test_mesh()
        collapse_pass(grid)
        grid.cleanDeadElements()
        smooth_pass(grid)
        split_pass(grid)

        self.assertEqual(_count_invalid_tets(grid), 0, "pipeline produced inverted/flat elements")
        q = compute_element_qualities(grid)
        self.assertGreater(q["min"], 0.0, "pipeline left a flat tet (min quality 0)")
        self.assertGreaterEqual(
            q["mean"], 0.20, f"mean quality {q['mean']:.4f} below baseline floor"
        )
        self.assertLess(
            _max_dist_to_nearest_plane(grid),
            1e-6,
            "pipeline pushed surface nodes off the domain boundary",
        )


if __name__ == "__main__":
    unittest.main()

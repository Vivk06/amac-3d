"""
test_element_validity.py — tests for element validity (signed volume).

Goal: every tetrahedron produced by an edge-primitive operation must be
*valid* — i.e. have strictly positive signed volume.  ``signed_volume`` preserves
sign (unlike ``volume_abs``), so a non-positive value flags an inverted or flat
(degenerate) element.  Note this is stricter than ``report.count_flat_tets``,
which uses the *absolute* volume and therefore cannot detect inversions.

The operators already carry the validity machinery; these tests verify it:
    - split.py    : ``subdivide_shell`` auto-fixes winding (flips the last two
                    vertices when a sub-tet comes out negative); ``split_quality``
                    rejects sub-tets with signed_volume < 1e-12.
    - collapse.py : ``collapse_tet_quality`` rejects a collapse whose surviving
                    tets have signed_volume < 1e-12 (inversion guard).
    - swap.py     : ``get_edge_swap_configs`` rejects configs with sv <= 0 and
                    ``perform_edge_swap`` / face-swap flip winding post-swap.

Tests:
    1. test_split_pass_all_elements_valid    — split_pass on the cube leaves
       every live tet with signed_volume > 0.
    2. test_collapse_pass_all_elements_valid  — collapse_pass on the cube leaves
       every live tet with signed_volume > 0.
    3. test_swap_pass_all_elements_valid      — a swap pass (on a prepped cube)
       leaves every live tet with signed_volume > 0.
    4. test_subdivide_shell_auto_fixes_winding — positive control: subdividing an
       inverted parent tet yields only positive-volume sub-tets (the auto-fix
       branch is non-vacuous).
    5. test_collapse_tet_quality_rejects_inversion — positive control:
       collapse_tet_quality returns 0 when the collapse would invert a tet.

Test mesh: cases/cross/input/mesh/cube1241.vol.
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import re
import tempfile
import unittest

import numpy as np

from amac3d.drivers.adapt import MAX_COLLAPSE_SWEEPS, adapt
from amac3d.mesh.grid import Grid, validate_mesh
from amac3d.numerics.metric import signed_volume
from amac3d.operators.collapse import collapse_len_quality, collapse_pass, collapse_tet_quality
from amac3d.operators.smooth import smooth_pass
from amac3d.operators.split import split_pass, subdivide_shell
from amac3d.operators.swap import local_reconnection
from tests.fixtures import CUBE_PATH, GEO_PATH, METRIC_PATH


def _count_invalid_tets(grid) -> int:
    """Number of live tets with non-positive signed volume (inverted or flat).

    A valid tetrahedron has strictly positive signed volume under the engine's
    orientation convention.  Dead tets (sentinel -1) and tets touching a dead
    node (coordinate None) are skipped.
    """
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


def _n_live_tets(grid) -> int:
    tets = grid.tetrahedra
    return sum(1 for t in range(len(tets) // 4) if tets[4 * t] != -1)


class _Stub:
    """Minimal grid stand-in exposing only the attributes an operator reads."""


class TestElementValidity(unittest.TestCase):
    # ── Operator-level checks: 100% valid elements after each operation ──

    def test_split_pass_all_elements_valid(self):
        """Every live tet has positive signed volume after a split pass."""
        grid = Grid.from_mesh(GEO_PATH, CUBE_PATH, METRIC_PATH)
        self.assertEqual(
            _count_invalid_tets(grid), 0, "Input cube mesh already has invalid elements"
        )
        before = _n_live_tets(grid)
        split_pass(grid)
        # The pass must have actually done work, else the 0 is vacuous.
        self.assertGreater(
            _n_live_tets(grid), before, "split_pass created no tets — nothing exercised"
        )
        self.assertEqual(
            _count_invalid_tets(grid),
            0,
            "split_pass produced tets with non-positive signed volume",
        )

    def test_collapse_pass_all_elements_valid(self):
        """Every live tet has positive signed volume after a collapse pass."""
        grid = Grid.from_mesh(GEO_PATH, CUBE_PATH, METRIC_PATH)
        self.assertEqual(_count_invalid_tets(grid), 0)
        collapse_pass(grid)
        self.assertEqual(
            _count_invalid_tets(grid),
            0,
            "collapse_pass produced tets with non-positive signed volume",
        )

    def test_swap_pass_all_elements_valid(self):
        """Every live tet has positive signed volume after a swap pass.

        The cube is first coarsened + smoothed + refined to reproduce the
        poor-quality state the swap pass sees inside adapt(), so local
        reconnection actually performs swaps.
        """
        grid = Grid.from_mesh(GEO_PATH, CUBE_PATH, METRIC_PATH)
        collapse_pass(grid)
        grid.cleanDeadElements()
        smooth_pass(grid)
        split_pass(grid)
        self.assertEqual(_count_invalid_tets(grid), 0, "Mesh already invalid before swap pass")
        local_reconnection(grid, criterion="min-dihedral", max_passes=1, verbose=False)
        grid.cleanDeadElements()
        self.assertEqual(
            _count_invalid_tets(grid),
            0,
            "swap pass produced tets with non-positive signed volume",
        )

    # ── Positive controls: the validity checks are non-vacuous ──────────

    def test_subdivide_shell_auto_fixes_winding(self):
        """An inverted parent tet yields only positive sub-tets after split.

        The parent (A, B, C, D) has negative signed volume under the engine's
        convention.  ``subdivide_shell`` splits edge (A, B); both sub-tets would
        be negative were it not for the winding auto-fix, which flips the last
        two vertices.  We assert the input really is inverted (non-vacuous) and
        that every output tet ends up positive.
        """
        coords = [
            0.0,
            0.0,
            0.0,  # 0 = A
            1.0,
            0.0,
            0.0,  # 1 = B
            0.0,
            1.0,
            0.0,  # 2 = C
            0.0,
            0.0,
            1.0,
        ]  # 3 = D
        grid = _Stub()
        grid.coordinates = list(coords)
        grid.tetrahedra = np.array([0, 1, 2, 3], dtype=np.int32)
        grid.ballOfNode = {0: [0], 1: [0], 2: [0], 3: [0]}
        grid.dead_mask = np.zeros(4, dtype=np.bool_)

        parent_sv = signed_volume(coords[0:3], coords[3:6], coords[6:9], coords[9:12])
        self.assertLess(parent_sv, 0.0, "Test setup error: parent tet is not inverted")

        # Split edge (A, B) at its midpoint.
        subdivide_shell(grid, 0, 1, [0.5, 0.0, 0.0], [0], metric=None)

        svs = []
        for t in range(len(grid.tetrahedra) // 4):
            base = 4 * t
            if grid.tetrahedra[base] == -1:
                continue
            p = [
                grid.coordinates[grid.tetrahedra[base + k] * 3 : grid.tetrahedra[base + k] * 3 + 3]
                for k in range(4)
            ]
            svs.append(signed_volume(p[0], p[1], p[2], p[3]))

        self.assertEqual(len(svs), 2, "Expected exactly two sub-tets")
        self.assertTrue(
            all(s > 0.0 for s in svs),
            f"subdivide_shell did not auto-fix winding; sub-tet volumes={svs}",
        )

    def test_collapse_tet_quality_rejects_inversion(self):
        """collapse_tet_quality returns 0 when the collapse inverts a tet.

        Tet (pc, X, Y, Z) is valid (positive volume).  Collapsing pc into po
        replaces pc with po, giving (po, X, Y, Z) which has negative volume.
        The signed-volume gate in collapse_tet_quality must reject it.
        """
        grid = _Stub()
        grid.coordinates = [
            1.0,
            1.0,
            1.0,  # 0 = pc
            1.0,
            0.0,
            0.0,  # 1 = X
            0.0,
            1.0,
            0.0,  # 2 = Y
            0.0,
            0.0,
            1.0,  # 3 = Z
            0.0,
            0.0,
            0.0,
        ]  # 4 = po
        grid.tetrahedra = np.array([0, 1, 2, 3], dtype=np.int32)
        grid.metricMesh = np.array([1.0, 0.0, 0.0, 1.0, 0.0, 1.0] * 5, dtype=np.float64)
        grid.pointLevels = [0] * 5
        grid.dead_mask = np.zeros(5, dtype=np.bool_)
        grid.bdyPoints = []
        grid.bdyFaceMap = {}
        grid.bdyEdgeMap = {}

        pre = signed_volume(
            grid.coordinates[0:3],
            grid.coordinates[3:6],
            grid.coordinates[6:9],
            grid.coordinates[9:12],
        )
        post = signed_volume(
            grid.coordinates[12:15],
            grid.coordinates[3:6],
            grid.coordinates[6:9],
            grid.coordinates[9:12],
        )
        self.assertGreater(pre, 0.0, "Test setup: pre-collapse tet must be valid")
        self.assertLess(post, 0.0, "Test setup: collapse must invert the tet")

        result = collapse_tet_quality(grid, pc=0, po=4, ball_pc=[0], shell=[])
        self.assertEqual(
            result,
            0,
            "collapse_tet_quality accepted a collapse that inverts a tet",
        )

    # ── removal_flags neighbour-clearing is removed ──────────────────────

    @staticmethod
    def _ident_grid(points, tets):
        """Grid with identity metrics and all-interior classification."""
        grid = Grid({"points": points, "tetrahedra": tets, "edgeSegments": []})
        n = len(grid.coordinates) // 3
        grid.metricMesh = np.array([1.0, 0.0, 0.0, 1.0, 0.0, 1.0] * n, dtype=np.float64)
        grid.metricLog = grid._assign_node_metric_log()
        grid.pointLevels = [0] * n
        return grid

    def test_collapse_throughput_increases(self):
        """Multiple non-conflicting collapses proceed within one pass.

        A stack of tiny-spaced triangles gives many short vertical edges in
        distinct sub-regions.  The old ``removal_flags`` neighbour-clearing
        blocked all-but-one per pass; with it removed the tet-colour guard
        still permits several simultaneous collapses.
        """
        nlayers, h = 10, 0.05
        points = []
        for i in range(nlayers):
            z = i * h
            points += [0.0, 0.0, z, 1.0, 0.0, z, 0.0, 1.0, z]
        tets = []
        for i in range(nlayers - 1):
            a0, b0, c0 = 3 * i, 3 * i + 1, 3 * i + 2
            a1, b1, c1 = 3 * (i + 1), 3 * (i + 1) + 1, 3 * (i + 1) + 2
            tets += [a0, b0, c0, a1, b0, c0, a1, b1, c0, a1, b1, c1]

        grid = self._ident_grid(points, tets)
        n_collapses = collapse_pass(grid)
        self.assertGreaterEqual(
            n_collapses,
            2,
            "collapse_pass did not perform multiple collapses in one pass",
        )

    def test_no_orphan_nodes_post_collapse(self):
        """The mesh stays valid after multi-collapse in a single pass."""
        nlayers, h = 10, 0.05
        points = []
        for i in range(nlayers):
            z = i * h
            points += [0.0, 0.0, z, 1.0, 0.0, z, 0.0, 1.0, z]
        tets = []
        for i in range(nlayers - 1):
            a0, b0, c0 = 3 * i, 3 * i + 1, 3 * i + 2
            a1, b1, c1 = 3 * (i + 1), 3 * (i + 1) + 1, 3 * (i + 1) + 2
            tets += [a0, b0, c0, a1, b0, c0, a1, b1, c0, a1, b1, c1]

        grid = self._ident_grid(points, tets)
        collapse_pass(grid)
        result = validate_mesh(grid)
        self.assertEqual(result["degenerate_tets"], 0)
        self.assertEqual(result["negative_volume_tets"], 0)

    def test_link_condition_still_enforced(self):
        """A link-condition-violating edge is never collapsed.

        u and v share a third common neighbour w through tets that do not
        contain edge (u, v), so ``common_neighbours`` exceeds the shell ring.
        The only short edge is (u, v); no collapse may occur.
        """
        points = [
            0.0,
            0.0,
            0.0,  # 0 = u
            0.1,
            0.0,
            0.0,  # 1 = v  (short edge u-v)
            0.05,
            1.0,
            0.0,  # 2 = a
            0.05,
            0.5,
            1.0,  # 3 = b
            0.05,
            0.5,
            -1.0,  # 4 = w
        ]
        tets = [0, 1, 2, 3, 0, 4, 2, 3, 1, 4, 2, 3]
        grid = self._ident_grid(points, tets)
        n_collapses = collapse_pass(grid)
        self.assertEqual(
            n_collapses,
            0,
            "collapse_pass collapsed an edge that violates the link condition",
        )

    # ── collapse_len_quality upper-length bound is relaxed 3.0 → 4.0 ────────

    @staticmethod
    def _len_quality_grid(po_neighbour_dist):
        """One-tet grid: pc=0, po=1 (short edge), pn=2 at metric distance
        ``po_neighbour_dist`` from po (identity metrics → Euclidean).
        """
        points = [
            0.0,
            0.0,
            0.0,  # 0 = pc
            0.0,
            0.0,
            0.1,  # 1 = po (short edge pc-po)
            po_neighbour_dist,
            0.0,
            0.1,  # 2 = pn (dist(po, pn) = arg)
            0.0,
            0.2,
            0.05,  # 3 = filler (close to po)
        ]
        tets = [0, 1, 2, 3]
        return TestElementValidity._ident_grid(points, tets)

    def test_len_quality_boundary(self):
        """L=3.5 (between old 3.0 and new 4.0 bound) is now accepted."""
        grid = self._len_quality_grid(3.5)
        edges = [(0, 1)]
        self.assertEqual(
            collapse_len_quality(grid, edges, u_idx=0, pc=0),
            1,
            "collapse_len_quality rejected a post-collapse edge of length 3.5 "
            "that the relaxed 4.0 bound should accept",
        )

    def test_len_quality_still_rejects_extreme(self):
        """Collapse that worsens the local max beyond the 4.0 cap is rejected.

        pc is placed close to pn so the pre-collapse edge is short (~2.5),
        but po is far from pn (4.5). The no-worse clause does not apply
        because new_max (4.5) > old_max (~2.5), and 4.5 > 4.0 cap.
        """
        points = [
            2.0,
            0.0,
            0.1,  # 0 = pc (close to pn)
            0.0,
            0.0,
            0.1,  # 1 = po (far from pn)
            4.5,
            0.0,
            0.1,  # 2 = pn
            0.0,
            0.2,
            0.05,  # 3 = filler
        ]
        tets = [0, 1, 2, 3]
        grid = TestElementValidity._ident_grid(points, tets)
        edges = [(0, 1)]
        self.assertEqual(
            collapse_len_quality(grid, edges, u_idx=0, pc=0),
            0,
            "collapse_len_quality accepted a collapse that worsens "
            "the local max from ~2.5 to 4.5 (above the 4.0 cap)",
        )

    # ── multi-sweep collapse converts tet-colour deferrals ────────────────

    def test_multi_sweep_exceeds_single_sweep(self):
        """A second collapse sweep collapses edges deferred by tet-colour.

        In a tall stacked chain every vertical edge is short, but adjacent
        collapses share tets, so a single pass colours a tet and defers its
        neighbour (a ``tet_colour_conflict``, not an illegal collapse).  A
        fresh sweep starts with fresh ``tet_colour``/``removal_flags`` and
        converts those deferrals into collapses — so the two-sweep total
        strictly exceeds the first sweep alone.
        """
        nlayers, h = 20, 0.05
        points = []
        for i in range(nlayers):
            z = i * h
            points += [0.0, 0.0, z, 1.0, 0.0, z, 0.0, 1.0, z]
        tets = []
        for i in range(nlayers - 1):
            a0, b0, c0 = 3 * i, 3 * i + 1, 3 * i + 2
            a1, b1, c1 = 3 * (i + 1), 3 * (i + 1) + 1, 3 * (i + 1) + 2
            tets += [a0, b0, c0, a1, b0, c0, a1, b1, c0, a1, b1, c1]

        grid = self._ident_grid(points, tets)

        n_first = collapse_pass(grid)
        grid.cleanDeadElements()
        n_second = collapse_pass(grid)
        grid.cleanDeadElements()

        self.assertGreater(
            n_second,
            0,
            "second sweep collapsed nothing — tet-colour deferrals did not convert",
        )
        self.assertGreater(
            n_first + n_second,
            n_first,
            "two-sweep total did not exceed the single-sweep count",
        )
        result = validate_mesh(grid)
        self.assertEqual(result["degenerate_tets"], 0)
        self.assertEqual(result["negative_volume_tets"], 0)

    def test_sweep_loop_terminates_and_mesh_valid(self):
        """adapt()'s Phase A runs the bounded sweep loop and leaves a valid mesh.

        The stacked chain has only short vertical edges (collapse) and
        conforming diagonals, so ``adapt`` for one iteration exercises the new
        multi-sweep Phase A cheaply.  The loop is bounded by
        ``MAX_COLLAPSE_SWEEPS`` (the ``Sweeps:`` summary lists one count per
        sweep), and the mesh stays free of degenerate and negative-volume tets.
        """
        nlayers, h = 20, 0.05
        points = []
        for i in range(nlayers):
            z = i * h
            points += [0.0, 0.0, z, 1.0, 0.0, z, 0.0, 1.0, z]
        tets = []
        for i in range(nlayers - 1):
            a0, b0, c0 = 3 * i, 3 * i + 1, 3 * i + 2
            a1, b1, c1 = 3 * (i + 1), 3 * (i + 1) + 1, 3 * (i + 1) + 2
            tets += [a0, b0, c0, a1, b0, c0, a1, b1, c0, a1, b1, c1]

        grid = self._ident_grid(points, tets)

        buf = io.StringIO()
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(buf):
            adapt(grid, 1, output_dir=tmp, enable_swap=False, bridge_format="msh")
        out = buf.getvalue()

        self.assertIn(
            "[A2] Collapse pass (multi-sweep)",
            out,
            "Phase A did not use the multi-sweep collapse loop",
        )
        m = re.search(r"Sweeps: ([\d +]+) = \d+ collapses", out)
        self.assertIsNotNone(m, "no multi-sweep summary line printed")
        n_sweeps = len(m.group(1).split("+"))
        self.assertGreaterEqual(n_sweeps, 1, "no collapse sweep ran")
        self.assertLessEqual(
            n_sweeps,
            MAX_COLLAPSE_SWEEPS,
            f"sweep loop ran {n_sweeps} times, exceeding the "
            f"MAX_COLLAPSE_SWEEPS={MAX_COLLAPSE_SWEEPS} cap",
        )
        result = validate_mesh(grid)
        self.assertEqual(result["degenerate_tets"], 0)
        self.assertEqual(result["negative_volume_tets"], 0)

    # ── post-split collapse (C1b) inside adapt Phase C ────────────────────

    @staticmethod
    def _run_chain_adapt():
        """Run adapt() for one iteration on the interior-only stacked chain.

        The chain has only short vertical edges and conforming diagonals, so
        adapt exercises Phase A collapse, Phase C split, and the new C1b
        post-split collapse cheaply (~0.1 s). Returns
        ``(stdout, adaptation_history[0])``.
        """
        nlayers, h = 20, 0.05
        points = []
        for i in range(nlayers):
            z = i * h
            points += [0.0, 0.0, z, 1.0, 0.0, z, 0.0, 1.0, z]
        tets = []
        for i in range(nlayers - 1):
            a0, b0, c0 = 3 * i, 3 * i + 1, 3 * i + 2
            a1, b1, c1 = 3 * (i + 1), 3 * (i + 1) + 1, 3 * (i + 1) + 2
            tets += [a0, b0, c0, a1, b0, c0, a1, b1, c0, a1, b1, c1]

        grid = TestElementValidity._ident_grid(points, tets)
        buf = io.StringIO()
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(buf):
            adapt(grid, 1, output_dir=tmp, enable_swap=False, bridge_format="msh")
            with open(os.path.join(tmp, "adaptation_history.json")) as f:
                record = json.load(f)[0]
        return buf.getvalue(), record

    def test_post_split_collapse_runs(self):
        """adapt's Phase C runs the C1b post-split collapse and it is recorded."""
        out, record = self._run_chain_adapt()
        self.assertIn(
            "[C1b] Post-split collapse (multi-sweep)",
            out,
            "Phase C did not run the post-split collapse loop",
        )
        self.assertGreater(record["n_collapses"], 0, "iteration record shows no collapses")

    def test_iteration_record_collapses_updated(self):
        """n_collapses accumulates both Phase A and the C1b post-split sweeps.

        With swap disabled, one iteration prints exactly two multi-sweep
        summary lines (``Sweeps: ... = N collapses``): the first is Phase A,
        the second is the C1b post-split collapse. The recorded
        ``n_collapses`` must equal their sum (accumulation not clobbered) and
        be at least the Phase A count.
        """
        out, record = self._run_chain_adapt()

        totals = [int(t) for t in re.findall(r"Sweeps: [\d +]+ = (\d+) collapses", out)]
        self.assertEqual(
            len(totals),
            2,
            f"expected 2 multi-sweep summary lines (A2, C1b), got {len(totals)}",
        )
        a_sum, c_sum = totals

        self.assertGreater(c_sum, 0, "C1b collapsed no post-split debris on this case")
        self.assertEqual(
            record["n_collapses"],
            a_sum + c_sum,
            f"recorded n_collapses ({record['n_collapses']}) != Phase A ({a_sum}) + C1b ({c_sum})",
        )
        self.assertGreaterEqual(
            record["n_collapses"],
            a_sum,
            "recorded n_collapses dropped below the Phase A count",
        )


if __name__ == "__main__":
    unittest.main()

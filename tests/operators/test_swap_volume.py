"""
test_swap_volume.py — swap must not fold the mesh.

The measured volume inflation (a tet signed-volume sum of 1.19–1.40
on a domain whose true enclosed volume is exactly 1.0) was traced *entirely* to
the swap pass: a non-convex equatorial ring (edge swap) or a reflex tet pair
(2→3 face swap) produced tetrahedra that are each individually positive — after
winding normalisation — yet geometrically overlap, double-covering the domain.
Collapse, smooth, and split inject no folds.

The fix (amac3d/swap.py):
    A. The swap evaluator/committer no longer force-flips a negative candidate
       tet to positive to make it "valid" (that masked inversions). Edge-swap
       configs are already built positive; the redundant flips are removed.
    B. ``_swap_conserves_volume`` gates every accept point: a fold-free
       reconnection tiles the *same* cavity, so the new tets' total volume must
       equal the replaced tets' cavity volume. A fold overshoots and is rejected.

Tests:
    1. test_volume_guard_accepts_valid_and_rejects_overlap — unit test of the
       ``_swap_conserves_volume`` discriminator on a known convex bipyramid.
    2. test_swap_pass_conserves_volume_and_no_folds — a real swap pass on a
       degraded cube keeps the domain volume at 1.0, produces zero folds, and
       still performs swaps (the guard does not over-reject legitimate ones).

Test mesh: cases/cross/input/mesh/cube1241.vol (+ cube.geo, cases/adjoint adj_metric_reorder.sol).
"""

from __future__ import annotations

import unittest
from collections import defaultdict
from types import SimpleNamespace

import numpy as np

from amac3d.mesh.grid import Grid
from amac3d.numerics.metric import signed_volume
from amac3d.operators.collapse import collapse_pass
from amac3d.operators.split import split_pass
from amac3d.operators.swap import _swap_conserves_volume, local_reconnection
from tests.fixtures import CUBE_PATH, GEO_PATH, METRIC_PATH

_LOCAL = ((1, 2, 3, 0), (0, 2, 3, 1), (0, 1, 3, 2), (0, 1, 2, 3))


def _cross(u, v):
    return (u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0])


def _dot(u, v):
    return u[0] * v[0] + u[1] * v[1] + u[2] * v[2]


def _sub(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _domain_volume_and_folds(grid):
    """(sum of signed tet volumes, fold count) over live tets.

    A fold is an interior face whose two incident tets place their apex vertices
    on the *same* side of the face — i.e. the tets overlap.
    """
    t = grid.tetrahedra
    c = grid.coordinates
    n = len(t) // 4

    def P(i):
        return c[i * 3 : i * 3 + 3]

    vol = 0.0
    face_tets = defaultdict(list)
    for ti in range(n):
        b = 4 * ti
        if t[b] == -1:
            continue
        vv = (t[b], t[b + 1], t[b + 2], t[b + 3])
        if any(c[v * 3] is None for v in vv):
            continue
        vol += signed_volume(P(vv[0]), P(vv[1]), P(vv[2]), P(vv[3]))
        for i0, i1, i2, ia in _LOCAL:
            face_tets[tuple(sorted((vv[i0], vv[i1], vv[i2])))].append((ti, vv[ia]))

    folds = 0
    for face, lst in face_tets.items():
        if len(lst) != 2:
            continue
        (_t1, a1), (_t2, a2) = lst
        i, j, k = face
        nrm = _cross(_sub(P(j), P(i)), _sub(P(k), P(i)))
        if _dot(_sub(P(a1), P(i)), nrm) * _dot(_sub(P(a2), P(i)), nrm) > 0:
            folds += 1
    return vol, folds


class TestSwapVolume(unittest.TestCase):
    # ── 1. the volume-conservation discriminator ────────────────────

    def test_volume_guard_accepts_valid_and_rejects_overlap(self):
        """_swap_conserves_volume: True for a fold-free 2→3, False otherwise.

        Convex bipyramid: triangle (0,1,2) in z=0 with apexes 3 above and 4
        below.  Old cavity = the two tets {3,0,1,2}, {4,0,1,2}.  The fold-free
        2→3 reconnection (edge 3–4 through the face) tiles the same bipyramid and
        conserves volume; a config that double-lists a tet overshoots the cavity
        volume and must be rejected; one that drops a tet undershoots.
        """
        coords = [
            0.0,
            0.0,
            0.0,  # 0
            1.0,
            0.0,
            0.0,  # 1
            0.0,
            1.0,
            0.0,  # 2
            0.3,
            0.3,
            1.0,  # 3  apex top
            0.3,
            0.3,
            -1.0,
        ]  # 4  apex bottom
        grid = SimpleNamespace(
            coordinates=coords,
            tetrahedra=[3, 0, 1, 2, 4, 0, 1, 2],
            dead_mask=np.zeros(5, dtype=np.bool_),
        )
        old_tets = [0, 1]

        good = [[3, 4, 0, 1], [3, 4, 1, 2], [3, 4, 2, 0]]
        self.assertTrue(
            _swap_conserves_volume(grid, old_tets, good),
            "fold-free 2→3 reconnection wrongly rejected",
        )

        overshoot = good + [[3, 4, 0, 1]]  # double-covers one sub-tet
        self.assertFalse(
            _swap_conserves_volume(grid, old_tets, overshoot),
            "overlapping (overshooting) config wrongly accepted",
        )

        undershoot = good[:2]  # leaves a gap
        self.assertFalse(
            _swap_conserves_volume(grid, old_tets, undershoot),
            "gapped (undershooting) config wrongly accepted",
        )

    # ── 2. a real swap pass conserves volume and folds nothing ──────

    def test_swap_pass_conserves_volume_and_no_folds(self):
        """A swap pass on a degraded cube keeps volume 1.0 with zero folds.

        Coarsen then refine to reach the poor-quality state the swap pass sees
        inside adapt(), then run local reconnection.  Assertions: the domain
        volume stays at the cube's exact 1.0, no folded (overlapping) tets are
        created, and swaps are still performed — confirming the volume guard
        rejects folds without over-rejecting legitimate reconnections.
        """
        grid = Grid.from_mesh(GEO_PATH, CUBE_PATH, METRIC_PATH)

        vol0, folds0 = _domain_volume_and_folds(grid)
        self.assertAlmostEqual(vol0, 1.0, delta=1e-6, msg="input cube volume is not 1.0")
        self.assertEqual(folds0, 0, "input cube already folded")

        collapse_pass(grid)
        grid.cleanDeadElements()
        split_pass(grid)
        grid.cleanDeadElements()

        n_swaps = local_reconnection(grid, criterion="min-dihedral", max_passes=1, verbose=False)
        grid.cleanDeadElements()

        vol1, folds1 = _domain_volume_and_folds(grid)
        self.assertGreater(n_swaps, 0, "swap pass performed no swaps — guard over-rejects")
        self.assertEqual(folds1, 0, f"swap pass created {folds1} folded (overlapping) tets")
        self.assertAlmostEqual(
            vol1, 1.0, delta=1e-6, msg=f"swap pass inflated the domain volume to {vol1:.6f}"
        )


if __name__ == "__main__":
    unittest.main()

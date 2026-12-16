"""
test_boundary_label_and_reprojection.py — guards for boundary-node labelling
and surviving-node reprojection.

  * A boundary face without its own ``faceSurfMap`` tag is labelled from the
    surfaces its vertices belong to (corner nodes carry several), and the
    surface nearest the query point wins.
  * ``_reproject_surviving_node`` leaves a node in place when the projection
    would invert or flatten a tet in its ball.
  * ``project_to_curve`` snaps to the requested ridge curve only: the
    midpoint of an edge between a node on the curve and a node on another
    ridge never lands on that other ridge.
"""

from __future__ import annotations

import unittest

import numpy as np

from amac3d.base.adjacency import pack_face
from amac3d.geometry.projection import (
    _boundary_face_list,
    classify_point_to_surface,
    project_to_curve,
)
from amac3d.numerics.metric import signed_volume
from amac3d.operators.collapse import _reproject_surviving_node
from tests.fixtures import load_test_mesh


def _xyz(grid, v):
    return list(grid.coordinates[3 * v : 3 * v + 3])


def _ball_volumes(grid, po):
    vols = []
    for t in grid.ball_of(po):
        n = list(grid.tetrahedra[4 * t : 4 * t + 4])
        if n[0] == -1:
            continue
        vols.append(signed_volume(*[_xyz(grid, v) for v in n]))
    return vols


def _plane_of(grid, f):
    """(axis, value) when the face lies in one cube face, else None."""
    for ax in range(3):
        vals = {grid.coordinates[3 * v + ax] for v in f}
        if len(vals) == 1 and next(iter(vals)) in (0.0, 1.0):
            return ax, next(iter(vals))
    return None


class TestUntaggedFaceLabel(unittest.TestCase):
    def test_untagged_face_uses_surface_of_the_point(self):
        grid = load_test_mesh()
        target = None
        for f in _boundary_face_list(grid):
            plane = _plane_of(grid, f)
            if plane is None or not any(grid.pointLevels[v] >= 2 for v in f):
                continue
            tag = grid.faceSurfMap.get(pack_face(*f), -1)
            first = next((grid.bdyFaceMap[v] for v in f if v in grid.bdyFaceMap), -1)
            if tag < 0 or first == tag:
                continue  # keep faces where a first-vertex label would be wrong
            target = (f, plane)
            break
        self.assertIsNotNone(target)
        f, plane = target
        expected = grid.faceSurfMap[pack_face(*f)]
        del grid.faceSurfMap[pack_face(*f)]
        cen = [sum(grid.coordinates[3 * v + i] for v in f) / 3.0 for i in range(3)]
        self.assertEqual(classify_point_to_surface(*cen, grid), expected)


class TestReprojectionGuard(unittest.TestCase):
    def _level1_node(self, grid):
        for po, s in grid.bdyFaceMap.items():
            if grid.pointLevels[po] == 1 and s >= 0:
                return po, s
        self.fail("no level-1 boundary node")

    def test_reprojection_rejects_a_move_that_inverts_tets(self):
        grid = load_test_mesh()
        po, s = self._level1_node(grid)
        before = _xyz(grid, po)

        _reproject_surviving_node(grid, po)
        after = _xyz(grid, po)
        for a, b in zip(before, after):
            self.assertAlmostEqual(a, b, delta=1e-12)

        # Label of a surface on the opposite side of the cube.
        plane = None
        for ax in range(3):
            if before[ax] in (0.0, 1.0):
                plane = (ax, before[ax])
        self.assertIsNotNone(plane)
        wrong = None
        for v, sv in grid.bdyFaceMap.items():
            if (
                grid.pointLevels[v] == 1
                and sv != s
                and grid.coordinates[3 * v + plane[0]] == 1.0 - plane[1]
            ):
                wrong = sv
                break
        self.assertIsNotNone(wrong)
        grid.bdyFaceMap[po] = wrong
        _reproject_surviving_node(grid, po)
        self.assertEqual(_xyz(grid, po), before)
        self.assertTrue(all(v > 0.0 for v in _ball_volumes(grid, po)))


class TestCurveProjection(unittest.TestCase):
    def test_projection_stays_on_requested_curve(self):
        grid = load_test_mesh()
        ridge = {p for p, _ in grid.bdyEdgePoints} | {p for p, _ in grid.cornerPoints}
        tets = [int(v) for v in grid.tetrahedra]
        n_checked = 0
        for ednr in set(grid.bdyEdgeMap.values()):
            if ednr is None or ednr == -1:
                continue
            on = {p for p, e in grid.bdyEdgeMap.items() if e == ednr} | {
                p for p, e in grid.cornerPoints if ednr in e
            }
            edges = set()
            for t in range(0, len(tets), 4):
                v4 = tets[t : t + 4]
                if v4[0] == -1:
                    continue
                for i in range(4):
                    for j in range(i + 1, 4):
                        a, b = v4[i], v4[j]
                        if (a in on) != (b in on) and a in ridge and b in ridge:
                            edges.add((min(a, b), max(a, b)))
            nodes = sorted(on)
            p0 = np.array(_xyz(grid, nodes[0]))
            p1 = next(
                np.array(_xyz(grid, n))
                for n in nodes[1:]
                if np.linalg.norm(np.array(_xyz(grid, n)) - p0) > 0.0
            )
            d = (p1 - p0) / np.linalg.norm(p1 - p0)
            for a, b in sorted(edges):
                mid = [(x + y) / 2.0 for x, y in zip(_xyz(grid, a), _xyz(grid, b))]
                q = np.array(project_to_curve(mid, grid, ednr)) - p0
                dist = np.linalg.norm(q - np.dot(q, d) * d)
                self.assertLess(dist, 1e-9)
                n_checked += 1
        self.assertGreater(n_checked, 0)


if __name__ == "__main__":
    unittest.main()

"""Dihedral-angle diagnostics against the numpy reference of the former mesh report."""

from __future__ import annotations

import unittest

import numpy as np

from amac3d.operators.swap import dihedral_angle
from amac3d.records.diagnostics import (
    metric_space_dihedral_angles,
    physical_space_dihedral_angles,
)
from tests.fixtures import load_test_mesh

# The reference functions below are the histogram inputs of the former mesh-report implementation.


def _spectral_sqrt(m6):
    M = np.array(
        [
            [m6[0], m6[1], m6[2]],
            [m6[1], m6[3], m6[4]],
            [m6[2], m6[4], m6[5]],
        ]
    )
    w, v = np.linalg.eigh(M)
    w = np.clip(w, 0.0, None)
    return v @ np.diag(np.sqrt(w)) @ v.T


def _face_normal_np(p0, p1, p2):
    n = np.cross(p1 - p0, p2 - p0)
    mag = np.linalg.norm(n)
    if mag < 1e-15:
        return np.zeros(3)
    return n / mag


def _angle_between_np(u, v):
    mu = np.linalg.norm(u)
    mv = np.linalg.norm(v)
    if mu < 1e-15 or mv < 1e-15:
        return 0.0
    cos_theta = np.clip(np.dot(u, v) / (mu * mv), -1.0, 1.0)
    return float(np.arccos(cos_theta))


_FACE_PAIRS = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
_FACE_LOCAL = [(1, 2, 3), (0, 2, 3), (0, 1, 3), (0, 1, 2)]


def _reference_metric(grid) -> list:
    coords = grid.coordinates
    tets = grid.tetrahedra
    metrics = grid.metricMesh
    angles = []
    for t in range(len(tets) // 4):
        verts = [tets[4 * t + k] for k in range(4)]
        if verts[0] == -1:
            continue
        m_avg = [0.0] * 6
        for v in verts:
            m6 = metrics[v * 6 : v * 6 + 6]
            for k in range(6):
                m_avg[k] += m6[k] / 4.0
        m_sqrt = _spectral_sqrt(m_avg)
        pts = np.array([coords[v * 3 : v * 3 + 3] for v in verts])
        pts_t = pts @ m_sqrt.T
        normals = [_face_normal_np(pts_t[a], pts_t[b], pts_t[c]) for a, b, c in _FACE_LOCAL]
        for i, j in _FACE_PAIRS:
            angles.append(np.degrees(_angle_between_np(normals[i], normals[j])))
    return angles


def _reference_physical(grid) -> list:
    tets = grid.tetrahedra
    angles = []
    for t in range(len(tets) // 4):
        if tets[4 * t] == -1:
            continue
        angles.extend(np.degrees(a) for a in dihedral_angle(grid, t))
    return angles


class TestDihedralAngles(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.grid = load_test_mesh()
        tets = cls.grid.tetrahedra.reshape(-1, 4)
        cls.n_active = int(np.sum(tets[:, 0] != -1))

    def test_physical_equals_swap_dihedral(self):
        new = physical_space_dihedral_angles(self.grid)
        old = np.array(_reference_physical(self.grid))
        self.assertEqual(len(new), 6 * self.n_active)
        np.testing.assert_array_equal(new, old)

    def test_metric_equals_numpy_reference(self):
        new = metric_space_dihedral_angles(self.grid)
        old = np.array(_reference_metric(self.grid))
        self.assertEqual(len(new), 6 * self.n_active)
        np.testing.assert_allclose(new, old, rtol=0, atol=1e-9)


if __name__ == "__main__":
    unittest.main()

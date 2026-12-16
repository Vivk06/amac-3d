"""
test_kernels_equivalence.py -- Verify JIT kernels match Python oracles.

Per kernel: >=10,000 random inputs. Booleans exactly equal, floats within 1e-12 relative.
Earlier implementations live here as reference oracles, not in amac3d/.
"""

import math
import unittest

import numpy as np

from tests.fixtures import (
    CROSS_HMAX0125_METRIC,
    CROSS_METRIC,
    CROSS_S02_METRIC,
    CUBE_PATH,
    GEO_PATH,
)

# ------------------------------------------------------------------ #
#  Reference oracles (pre-4b Python implementations)                  #
# ------------------------------------------------------------------ #


def _ref_signed_volume(a, b, c, d):
    Ki = (
        (a[0] - d[0]) * ((b[1] - d[1]) * (c[2] - d[2]) - (b[2] - d[2]) * (c[1] - d[1]))
        - (b[0] - d[0]) * ((a[1] - d[1]) * (c[2] - d[2]) - (a[2] - d[2]) * (c[1] - d[1]))
        + (c[0] - d[0]) * ((a[1] - d[1]) * (b[2] - d[2]) - (a[2] - d[2]) * (b[1] - d[1]))
    )
    return Ki / 6.0


def _ref_gamma_m_gamma(gamma, metric):
    NOISE_FLOOR = 1e-15
    val = (
        metric[0] * gamma[0] ** 2
        + 2.0 * metric[1] * gamma[0] * gamma[1]
        + 2.0 * metric[2] * gamma[0] * gamma[2]
        + metric[3] * gamma[1] ** 2
        + 2.0 * metric[4] * gamma[1] * gamma[2]
        + metric[5] * gamma[2] ** 2
    )
    if val < NOISE_FLOOR:
        val = 0.0
    return math.sqrt(val)


def _ref_det_metric(m):
    return (
        m[0] * m[3] * m[5]
        - m[0] * m[4] * m[4]
        - m[1] * m[1] * m[5]
        + 2.0 * m[1] * m[2] * m[4]
        - m[2] * m[2] * m[3]
    )


def _ref_segment_triangle_intersect(p0, p1, a, b, c, epsilon=1e-7):
    ex, ey, ez = p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]
    e1x, e1y, e1z = b[0] - a[0], b[1] - a[1], b[2] - a[2]
    e2x, e2y, e2z = c[0] - a[0], c[1] - a[1], c[2] - a[2]
    tx, ty, tz = p0[0] - a[0], p0[1] - a[1], p0[2] - a[2]
    px = ey * e2z - ez * e2y
    py = ez * e2x - ex * e2z
    pz = ex * e2y - ey * e2x
    D = e1x * px + e1y * py + e1z * pz
    if abs(D) < 1e-12:
        return False
    invD = 1.0 / D
    u = (tx * px + ty * py + tz * pz) * invD
    if u < epsilon or u > 1.0 - epsilon:
        return False
    qx = ty * e1z - tz * e1y
    qy = tz * e1x - tx * e1z
    qz = tx * e1y - ty * e1x
    v = (ex * qx + ey * qy + ez * qz) * invD
    if v < epsilon or u + v > 1.0 - epsilon:
        return False
    t = (e2x * qx + e2y * qy + e2z * qz) * invD
    if t < epsilon or t > 1.0 - epsilon:
        return False
    return True


def _ref_point_in_tet(p, a, b, c, d, epsilon=1e-7):
    v_total = _ref_signed_volume(a, b, c, d)
    if abs(v_total) < 1e-12:
        return False
    v0 = _ref_signed_volume(p, b, c, d)
    v1 = _ref_signed_volume(a, p, c, d)
    v2 = _ref_signed_volume(a, b, p, d)
    v3 = _ref_signed_volume(a, b, c, p)
    sign = 1.0 if v_total > 0 else -1.0
    for v in (v0, v1, v2, v3):
        if v * sign < epsilon:
            return False
    return True


def _ref_length_in_metric(m1, m2, p1, p2):
    NOISE_FLOOR = 1e-15
    TAYLOR_THRESHOLD = 1e-6
    EPSILON = 1e-12
    if p1[0] == p2[0] and p1[1] == p2[1] and p1[2] == p2[2]:
        return 0.0
    gamma = [p2[0] - p1[0], p2[1] - p1[1], p2[2] - p1[2]]
    l_a = _ref_gamma_m_gamma(gamma, m1)
    l_b = _ref_gamma_m_gamma(gamma, m2)
    l1 = max(l_a, l_b)
    l2 = min(l_a, l_b)
    if l2 < NOISE_FLOOR:
        if l1 < 1e-6:
            return 0.0
        return float(l1)
    a = l1 / l2
    if abs(a - 1.0) < TAYLOR_THRESHOLD:
        L = l1 * (2.0 / 3.0) * (a * a + a + 1.0) / (a * (a + 1.0))
        return L
    try:
        L = l1 * (a - 1.0) / (a * math.log(a))
    except ZeroDivisionError, ValueError:
        L = 0.5 * (l_a + l_b)
    return L if L > EPSILON else 0.0


def _ref_tet_quality(a, b, c, d, metrics, dets):
    NOISE_FLOOR = 1e-15
    QUALITY_CONSTANT = 36.0 / (3.0 ** (1.0 / 3.0))
    sv = _ref_signed_volume(a, b, c, d)
    V = abs(sv)
    if V <= 0.0:
        return 0.0
    min_det = min(dets)
    if min_det <= 0.0:
        return 0.0
    V0 = math.sqrt(min_det) * V
    pts = [a, b, c, d]
    edges = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
    sum_sq = 0.0
    for i, j in edges:
        L = _ref_length_in_metric(metrics[i], metrics[j], pts[i], pts[j])
        sum_sq += L * L
    if sum_sq < NOISE_FLOOR:
        return 0.0
    return QUALITY_CONSTANT * (V0 ** (2.0 / 3.0)) / sum_sq


# ------------------------------------------------------------------ #
#  Helpers                                                             #
# ------------------------------------------------------------------ #


def _random_spd():
    """Generate a random 6-component SPD metric tensor."""
    A = np.random.randn(3, 3)
    M = A @ A.T + 0.1 * np.eye(3)  # ensure positive definite
    return np.array([M[0, 0], M[0, 1], M[0, 2], M[1, 1], M[1, 2], M[2, 2]], dtype=np.float64)


def _rel_err(ref, jit):
    """Relative error with safe denominator."""
    return abs(ref - jit) / max(abs(ref), 1e-30)


# ------------------------------------------------------------------ #
#  Test classes                                                        #
# ------------------------------------------------------------------ #


class TestSignedVolume(unittest.TestCase):
    def test_random_10k(self):
        from amac3d.base.kernels import _signed_volume_jit

        np.random.seed(42)
        for _ in range(10_000):
            pts = np.random.rand(4, 3).astype(np.float64)
            ref = _ref_signed_volume(pts[0], pts[1], pts[2], pts[3])
            jit = _signed_volume_jit(pts[0], pts[1], pts[2], pts[3])
            self.assertLess(_rel_err(ref, jit), 1e-12, f"ref={ref}, jit={jit}")

    def test_degenerate(self):
        from amac3d.base.kernels import _signed_volume_jit

        # Coplanar points -- volume should be ~0
        a = np.array([0.0, 0.0, 0.0])
        b = np.array([1.0, 0.0, 0.0])
        c = np.array([0.0, 1.0, 0.0])
        d = np.array([0.5, 0.5, 0.0])
        ref = _ref_signed_volume(a, b, c, d)
        jit = _signed_volume_jit(a, b, c, d)
        self.assertAlmostEqual(ref, 0.0, places=14)
        self.assertAlmostEqual(jit, 0.0, places=14)


class TestGammaMGamma(unittest.TestCase):
    def test_random_10k(self):
        from amac3d.base.kernels import _gamma_m_gamma_jit

        np.random.seed(42)
        for _ in range(10_000):
            gamma = np.random.randn(3).astype(np.float64)
            m = _random_spd()
            ref = _ref_gamma_m_gamma(gamma, m)
            jit = _gamma_m_gamma_jit(gamma, m)
            self.assertLess(_rel_err(ref, jit), 1e-12, f"ref={ref}, jit={jit}")


class TestDetMetric(unittest.TestCase):
    def test_random_10k(self):
        from amac3d.base.kernels import _det_metric_jit

        np.random.seed(42)
        for _ in range(10_000):
            m = _random_spd()
            ref = _ref_det_metric(m)
            jit = _det_metric_jit(m)
            self.assertLess(_rel_err(ref, jit), 1e-12, f"ref={ref}, jit={jit}")


class TestSegmentTriangleIntersect(unittest.TestCase):
    def test_random_10k(self):
        from amac3d.base.kernels import _segment_triangle_intersect_jit

        np.random.seed(42)
        mismatches = 0
        for i in range(10_000):
            # Triangle vertices
            a = np.random.rand(3).astype(np.float64)
            b = np.random.rand(3).astype(np.float64)
            c = np.random.rand(3).astype(np.float64)
            if i % 2 == 0:
                # Construct a segment likely to hit: aim through triangle interior
                # Barycentric coords in interior
                u, v = np.random.rand(), np.random.rand()
                if u + v > 1.0:
                    u, v = 1.0 - u, 1.0 - v
                u = max(0.15, min(0.7, u))  # keep away from edges
                v = max(0.15, min(0.7 - u, v))
                hit_pt = a + u * (b - a) + v * (c - a)
                direction = np.random.randn(3)
                direction /= np.linalg.norm(direction) + 1e-30
                offset = 0.3 + np.random.rand() * 0.5
                p0 = (hit_pt - offset * direction).astype(np.float64)
                p1 = (hit_pt + offset * direction).astype(np.float64)
            else:
                # Random segment -- likely miss
                p0 = (np.random.rand(3) * 3.0 - 1.0).astype(np.float64)
                p1 = (np.random.rand(3) * 3.0 - 1.0).astype(np.float64)

            ref = _ref_segment_triangle_intersect(p0, p1, a, b, c)
            jit = _segment_triangle_intersect_jit(p0, p1, a, b, c, 1e-7)
            if ref != jit:
                mismatches += 1
        self.assertEqual(mismatches, 0, f"{mismatches} boolean mismatches in 10k trials")


class TestPointInTet(unittest.TestCase):
    def test_random_10k(self):
        from amac3d.base.kernels import _point_in_tet_jit

        np.random.seed(42)
        mismatches = 0
        for i in range(10_000):
            # Generate a tet with positive volume
            verts = np.random.rand(4, 3).astype(np.float64)
            a, b, c, d = verts[0], verts[1], verts[2], verts[3]
            if i % 2 == 0:
                # Point inside: convex combination with interior weights
                w = np.random.dirichlet([2, 2, 2, 2])
                p = (w[0] * a + w[1] * b + w[2] * c + w[3] * d).astype(np.float64)
            else:
                # Point outside: random, likely outside
                p = (np.random.rand(3) * 2.0 - 0.5).astype(np.float64)

            ref = _ref_point_in_tet(p, a, b, c, d)
            jit = _point_in_tet_jit(p, a, b, c, d, 1e-7)
            if ref != jit:
                mismatches += 1
        self.assertEqual(mismatches, 0, f"{mismatches} boolean mismatches in 10k trials")


class TestLengthInMetric(unittest.TestCase):
    def test_random_10k(self):
        from amac3d.base.kernels import _length_in_metric_jit

        np.random.seed(42)
        for _ in range(10_000):
            m1 = _random_spd()
            m2 = _random_spd()
            p1 = np.random.rand(3).astype(np.float64)
            p2 = np.random.rand(3).astype(np.float64)
            ref = _ref_length_in_metric(m1, m2, p1, p2)
            jit = _length_in_metric_jit(m1, m2, p1, p2)
            self.assertLess(_rel_err(ref, jit), 1e-12, f"ref={ref}, jit={jit}")

    def test_taylor_branch(self):
        """Identical metrics trigger the Taylor expansion branch."""
        from amac3d.base.kernels import _length_in_metric_jit

        np.random.seed(42)
        for _ in range(1000):
            m = _random_spd()
            p1 = np.random.rand(3).astype(np.float64)
            p2 = np.random.rand(3).astype(np.float64)
            ref = _ref_length_in_metric(m, m, p1, p2)
            jit = _length_in_metric_jit(m, m, p1, p2)
            self.assertLess(_rel_err(ref, jit), 1e-12, f"Taylor branch: ref={ref}, jit={jit}")

    def test_zero_length(self):
        """Same point for p1 and p2 should return 0."""
        from amac3d.base.kernels import _length_in_metric_jit

        m = _random_spd()
        p = np.array([0.5, 0.3, 0.7], dtype=np.float64)
        ref = _ref_length_in_metric(m, m, p, p)
        jit = _length_in_metric_jit(m, m, p, p)
        self.assertEqual(ref, 0.0)
        self.assertEqual(jit, 0.0)


class TestTetQuality(unittest.TestCase):
    def test_random_10k(self):
        from amac3d.base.kernels import _tet_quality_jit

        np.random.seed(42)
        for _ in range(10_000):
            pts = np.random.rand(4, 3).astype(np.float64)
            metrics = np.empty((4, 6), dtype=np.float64)
            dets = np.empty(4, dtype=np.float64)
            for j in range(4):
                metrics[j] = _random_spd()
                dets[j] = _ref_det_metric(metrics[j])
            ref = _ref_tet_quality(pts[0], pts[1], pts[2], pts[3], metrics, dets)
            jit = _tet_quality_jit(pts[0], pts[1], pts[2], pts[3], metrics, dets)
            self.assertLess(_rel_err(ref, jit), 1e-12, f"ref={ref}, jit={jit}")


class TestCheckLocalIntersection(unittest.TestCase):
    """Test check_local_intersection_jit with small hand-built scenarios.

    Key behaviour: the function gathers candidate tets from the balls of
    nodes in tets_to_check.  Pairs sharing >= 1 vertex are skipped
    (shared-vertex early-out).  Intersection is only tested between pairs
    sharing 0 vertices.  To get a shared=0 pair we need multiple tets in
    tets_to_check so that a candidate tet is reachable through node X
    (from one proposed tet) but shares no node with another proposed tet.
    """

    def _build_arrays(self, coords_list, tets_list):
        """Build flat arrays from lists of coordinate triples and tet quads."""
        n_nodes = len(coords_list)
        n_tets = len(tets_list)
        coords = np.array([c for pt in coords_list for c in pt], dtype=np.float64)
        tets = np.array([v for tet in tets_list for v in tet], dtype=np.int32)
        dead_mask = np.zeros(n_nodes, dtype=np.bool_)

        # Build CSR ball
        counts = [0] * n_nodes
        for ti, tet in enumerate(tets_list):
            for v in tet:
                if 0 <= v < n_nodes:
                    counts[v] += 1
        ball_ptr = np.zeros(n_nodes + 1, dtype=np.int32)
        for i in range(n_nodes):
            ball_ptr[i + 1] = ball_ptr[i] + counts[i]
        ball_idx = np.empty(ball_ptr[n_nodes], dtype=np.int32)
        offsets = ball_ptr[:-1].copy()
        for ti, tet in enumerate(tets_list):
            for v in tet:
                if 0 <= v < n_nodes:
                    ball_idx[offsets[v]] = ti
                    offsets[v] += 1

        ignored = np.zeros(n_tets, dtype=np.bool_)
        return coords, tets, ball_ptr, ball_idx, dead_mask, ignored, n_nodes, n_tets

    def test_no_intersection(self):
        """Two proposed tets, one candidate far away -- no intersection."""
        from amac3d.base.kernels import check_local_intersection_jit

        # 3 tets: tet0=(0,1,2,3), tet1=(0,1,2,4), tet2=(4,5,6,7)
        # tets_to_check = [tet0, tet1] (proposed)
        # ignore tet0, tet1 in grid; tet2 is candidate via node 4
        # tet2 shares node 4 with tet1 (skip), shares 0 with tet0
        # tet2 is far away from tet0 -> no intersection
        coords_list = [
            (0, 0, 0),
            (1, 0, 0),
            (0, 1, 0),
            (0, 0, 1),  # tet0
            (0.5, 0.5, 0),  # node 4 (shared by tet1)
            (10, 10, 10),
            (11, 10, 10),
            (10, 11, 10),  # tet2 far away
        ]
        tets_list = [(0, 1, 2, 3), (0, 1, 2, 4), (4, 5, 6, 7)]
        coords, tets, bp, bi, dm, ign, nn, nt = self._build_arrays(coords_list, tets_list)
        ign[0] = True
        ign[1] = True  # ignore proposed tets
        ttc = np.array([[0, 1, 2, 3], [0, 1, 2, 4]], dtype=np.int32)
        override = np.array([0.0, 0.0, 0.0], dtype=np.float64)
        result = check_local_intersection_jit(
            coords, tets, bp, bi, dm, ttc, np.int32(-1), override, ign
        )
        self.assertFalse(result)

    def test_intersection(self):
        """Candidate tet overlaps a proposed tet (0 shared verts) -- True."""
        from amac3d.base.kernels import check_local_intersection_jit

        # 3 tets: tet0=(0,1,2,3), tet1=(0,1,2,4), tet2=(4,5,6,7)
        # tets_to_check = [tet0, tet1]
        # tet2 candidate via node 4; shares 0 verts with tet0
        # tet2 positioned to overlap tet0
        coords_list = [
            (0, 0, 0),
            (1, 0, 0),
            (0, 1, 0),
            (0, 0, 1),  # tet0 nodes
            (0.5, 0.5, 0),  # node 4
            (0.1, 0.1, 0.1),
            (0.9, 0.1, 0.1),
            (0.1, 0.9, 0.1),  # tet2 overlaps tet0
        ]
        tets_list = [(0, 1, 2, 3), (0, 1, 2, 4), (4, 5, 6, 7)]
        coords, tets, bp, bi, dm, ign, nn, nt = self._build_arrays(coords_list, tets_list)
        ign[0] = True
        ign[1] = True
        ttc = np.array([[0, 1, 2, 3], [0, 1, 2, 4]], dtype=np.int32)
        override = np.array([0.0, 0.0, 0.0], dtype=np.float64)
        result = check_local_intersection_jit(
            coords, tets, bp, bi, dm, ttc, np.int32(-1), override, ign
        )
        self.assertTrue(result)

    def test_shared_verts_skip(self):
        """Candidate sharing a vertex with proposed tet -- skipped, False."""
        from amac3d.base.kernels import check_local_intersection_jit

        # tet0=(0,1,2,3), tet1=(0,4,5,6)
        # tets_to_check = [tet0], ignore tet0
        # tet1 shares node 0 -> shared=1 -> skip -> False
        coords_list = [
            (0, 0, 0),
            (1, 0, 0),
            (0, 1, 0),
            (0, 0, 1),
            (-1, 0, 0),
            (0, -1, 0),
            (0, 0, -1),
        ]
        tets_list = [(0, 1, 2, 3), (0, 4, 5, 6)]
        coords, tets, bp, bi, dm, ign, nn, nt = self._build_arrays(coords_list, tets_list)
        ign[0] = True
        ttc = np.array([[0, 1, 2, 3]], dtype=np.int32)
        override = np.array([0.0, 0.0, 0.0], dtype=np.float64)
        result = check_local_intersection_jit(
            coords, tets, bp, bi, dm, ttc, np.int32(-1), override, ign
        )
        self.assertFalse(result)

    def test_override_node(self):
        """Override moves a proposed tet into a candidate -- True."""
        from amac3d.base.kernels import check_local_intersection_jit

        # Same topology as test_no_intersection but override node 3
        # to land inside tet2 (which shares 0 verts with tet0).
        # tet0=(0,1,2,3), tet1=(0,1,2,4), tet2=(4,5,6,7)
        coords_list = [
            (0, 0, 0),
            (1, 0, 0),
            (0, 1, 0),
            (0, 0, 1),  # tet0
            (0.5, 0.5, 0),  # node 4
            (10, 10, 10),
            (11, 10, 10),
            (10, 11, 10),
            (10, 10, 11),  # tet2 far
        ]
        # node 8 = extra node for tet2's 4th vertex
        tets_list = [(0, 1, 2, 3), (0, 1, 2, 4), (4, 5, 6, 8)]
        coords, tets, bp, bi, dm, ign, nn, nt = self._build_arrays(coords_list, tets_list)
        ign[0] = True
        ign[1] = True
        ttc = np.array([[0, 1, 2, 3], [0, 1, 2, 4]], dtype=np.int32)
        # Override node 3 to be inside tet2 at (10.2, 10.2, 10.2)
        override = np.array([10.2, 10.2, 10.2], dtype=np.float64)
        result = check_local_intersection_jit(
            coords, tets, bp, bi, dm, ttc, np.int32(3), override, ign
        )
        self.assertTrue(result)


def _ref_compact_arrays(coords, metric, metric_log, tets, dead_mask):
    """Python reference (the node and tet remap of Grid.cleanDeadElements)."""
    n_points = dead_mask.shape[0]
    point_map = [-1] * n_points
    new_coords = []
    new_metric = []
    new_metric_log = []

    for i in range(n_points):
        if not dead_mask[i]:
            new_coords.extend(coords[i * 3 : i * 3 + 3])
            if len(metric) > 0:
                new_metric.extend(metric[i * 6 : i * 6 + 6])
            if len(metric_log) > 0:
                new_metric_log.extend(metric_log[i * 6 : i * 6 + 6])
            point_map[i] = len(new_coords) // 3 - 1

    new_tets = []
    for i in range(0, len(tets), 4):
        a, b, c, d = tets[i : i + 4]
        if a == -1 and b == -1 and c == -1 and d == -1:
            continue
        new_tets.extend([point_map[a], point_map[b], point_map[c], point_map[d]])

    return (
        np.array(point_map, dtype=np.int64),
        np.array(new_coords, dtype=np.float64),
        np.array(new_metric, dtype=np.float64),
        np.array(new_metric_log, dtype=np.float64),
        np.array(new_tets, dtype=np.int32),
    )


class TestCompactArrays(unittest.TestCase):
    def test_matches_python_reference(self):
        from amac3d.base.kernels import compact_arrays_jit

        # 6 nodes, nodes 1 and 4 dead. 3 tets, tet 1 dead (all -1).
        coords = np.array(
            [
                0.0,
                0.0,
                0.0,  # 0 live
                9.0,
                9.0,
                9.0,  # 1 dead
                1.0,
                0.0,
                0.0,  # 2 live
                0.0,
                1.0,
                0.0,  # 3 live
                9.0,
                9.0,
                9.0,  # 4 dead
                0.0,
                0.0,
                1.0,  # 5 live
            ],
            dtype=np.float64,
        )
        metric = np.array([1, 0, 0, 1, 0, 1] * 6, dtype=np.float64)
        metric_log = np.array([0, 0, 0, 0, 0, 0] * 6, dtype=np.float64)
        dead_mask = np.array([False, True, False, False, True, False], dtype=np.bool_)
        tets = np.array(
            [
                0,
                2,
                3,
                5,
                -1,
                -1,
                -1,
                -1,
                0,
                2,
                5,
                3,
            ],
            dtype=np.int32,
        )

        got = compact_arrays_jit(coords, metric, metric_log, tets, dead_mask)
        expected = _ref_compact_arrays(coords, metric, metric_log, tets, dead_mask)

        for g, e in zip(got, expected):
            self.assertTrue(np.array_equal(g, e))

    def test_empty_metric_arrays(self):
        from amac3d.base.kernels import compact_arrays_jit

        coords = np.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0], dtype=np.float64)
        metric = np.empty(0, dtype=np.float64)
        metric_log = np.empty(0, dtype=np.float64)
        dead_mask = np.array([False, False], dtype=np.bool_)
        tets = np.array([-1, -1, -1, -1], dtype=np.int32)

        got = compact_arrays_jit(coords, metric, metric_log, tets, dead_mask)
        expected = _ref_compact_arrays(coords, metric, metric_log, tets, dead_mask)

        for g, e in zip(got, expected):
            self.assertTrue(np.array_equal(g, e))


def _ref_build_ball_csr(tets, n_pts):
    n_tets = len(tets) // 4
    counts = np.zeros(n_pts, dtype=np.int32)
    for t in range(n_tets):
        if tets[4 * t] == -1:
            continue
        for k in range(4):
            counts[tets[4 * t + k]] += 1
    ptr = np.zeros(n_pts + 1, dtype=np.int32)
    np.cumsum(counts, out=ptr[1:])
    idx = np.empty(int(ptr[-1]), dtype=np.int32)
    pos = ptr[:-1].copy()
    for t in range(n_tets):
        if tets[4 * t] == -1:
            continue
        for k in range(4):
            v = tets[4 * t + k]
            idx[pos[v]] = t
            pos[v] += 1
    return ptr, idx


class TestBuildBallCsr(unittest.TestCase):
    def _check(self, tets, n_pts):
        from amac3d.base.kernels import build_ball_csr_jit

        ptr, idx = build_ball_csr_jit(tets, n_pts)
        rptr, ridx = _ref_build_ball_csr(tets, n_pts)
        self.assertEqual(ptr.dtype, np.int32)
        self.assertEqual(idx.dtype, np.int32)
        self.assertTrue(np.array_equal(ptr, rptr))
        self.assertTrue(np.array_equal(idx, ridx))

    def test_matches_reference_on_test_mesh(self):
        from tests.fixtures import load_test_mesh

        grid = load_test_mesh()
        tets = np.asarray(grid.tetrahedra, dtype=np.int32)
        self._check(tets, len(grid.coordinates) // 3)

    def test_matches_reference_with_dead_tets(self):
        from tests.fixtures import load_test_mesh

        grid = load_test_mesh()
        tets = np.asarray(grid.tetrahedra, dtype=np.int32).copy()
        for t in range(0, len(tets) // 4, 7):
            tets[4 * t : 4 * t + 4] = -1
        self._check(tets, len(grid.coordinates) // 3 + 3)


# ------------------------------------------------------------------ #
#  Point location: JIT port vs. the pure-Python ray-walk              #
# ------------------------------------------------------------------ #


def _ref_traverse(grid, start_tet, goal_point):
    from amac3d.numerics.metric import bary_coords_tet

    coords = grid.coordinates
    tets = grid.tetrahedra
    adj = grid.adjacents
    tol = 1e-10
    visited = set()
    current = start_tet
    prev = None
    max_steps = len(tets) // 4

    for _ in range(max_steps):
        base = current * 4
        v0, v1, v2, v3 = tets[base], tets[base + 1], tets[base + 2], tets[base + 3]
        p0 = coords[v0 * 3 : v0 * 3 + 3]
        p1 = coords[v1 * 3 : v1 * 3 + 3]
        p2 = coords[v2 * 3 : v2 * 3 + 3]
        p3 = coords[v3 * 3 : v3 * 3 + 3]
        bary = bary_coords_tet(p0, p1, p2, p3, goal_point)
        total = sum(bary)
        mn = min(bary)
        if abs(total - 1.0) < tol and mn >= -tol:
            return True, current
        j = bary.index(mn)
        neighbour = adj[current * 4 + j]
        if neighbour == -1:
            return False, current
        if neighbour == prev or current in visited:
            return False, current
        visited.add(current)
        prev = current
        current = neighbour

    return False, current


def _ref_locate(x, y, z, grid, start_tet=None):
    from amac3d.numerics.metric import bary_coords_tet

    tol = 1e-10
    goal = [x, y, z]
    if start_tet is None and grid.octree is not None:
        near = grid.octree.search_nearest(x, y, z)
        if near is not None and near >= 0:
            start_tet = grid.adjPointTets[near]
    if start_tet is None:
        start_tet = 0
    found, tet = _ref_traverse(grid, start_tet, goal)
    if found:
        return tet
    if grid.octree is not None:
        leaf = grid.octree._find_leaf_node(x, y, z)
        candidates = []
        if leaf and leaf.points:
            for pt in leaf.points:
                candidates.extend(grid.ball_of(pt))
        else:
            candidates = list(range(len(grid.tetrahedra) // 4))
        for t in candidates:
            found2, tet2 = _ref_traverse(grid, t, goal)
            if found2:
                return tet2
    n_tets = len(grid.tetrahedra) // 4
    coords = grid.coordinates
    for t in range(n_tets):
        base = t * 4
        vs = [grid.tetrahedra[base + k] for k in range(4)]
        pts = [coords[v * 3 : v * 3 + 3] for v in vs]
        bary = bary_coords_tet(pts[0], pts[1], pts[2], pts[3], goal)
        if min(bary) >= -tol and abs(sum(bary) - 1.0) < tol:
            return t
    return -1


class TestPointLocationEquivalence(unittest.TestCase):
    """search.locate / search.traverse / Grid.metric against the Python walk."""

    N_RANDOM = 1500

    @classmethod
    def setUpClass(cls):
        import os

        from amac3d.mesh.grid import Grid

        geo, vol = GEO_PATH, CUBE_PATH
        sol = CROSS_S02_METRIC
        for f in (geo, vol, sol):
            if not os.path.exists(f):
                raise unittest.SkipTest(f"missing {f}")
        cls.grid = Grid.from_mesh(geo, vol, metric_path=sol)
        g = cls.grid
        xyz = np.asarray(g.coordinates).reshape(-1, 3)
        tets = np.asarray(g.tetrahedra).reshape(-1, 4)
        rng = np.random.default_rng(20240607)
        lo, hi = xyz.min(axis=0), xyz.max(axis=0)
        pts = [rng.uniform(lo, hi) for _ in range(cls.N_RANDOM)]
        pts += [xyz[i] for i in rng.integers(0, len(xyz), 300)]
        for t in rng.integers(0, len(tets), 300):
            v = xyz[tets[t]]
            i, j = rng.choice(4, 2, replace=False)
            pts.append(0.5 * (v[i] + v[j]))
            a, b, c = rng.choice(4, 3, replace=False)
            pts.append((v[a] + v[b] + v[c]) / 3.0)
        cls.points = [tuple(float(c) for c in p) for p in pts]
        cls.outside = [tuple(float(c) for c in hi + 0.1 * (k + 1)) for k in range(5)]
        cls.n_tets = len(tets)

    def test_locate_identical(self):
        import amac3d.topology.search as search

        g = self.grid
        rng = np.random.default_rng(1)
        starts = [None, 0, self.n_tets - 1]
        for k, (x, y, z) in enumerate(self.points + self.outside):
            for st in (starts[k % 3], int(rng.integers(0, self.n_tets)), int(g._prev_tet_idx)):
                self.assertEqual(search.locate(x, y, z, g, st), _ref_locate(x, y, z, g, st))
            r = _ref_locate(x, y, z, g)
            self.assertEqual(search.locate(x, y, z, g), r)
            if r != -1:
                g._prev_tet_idx = r

    def test_traverse_identical(self):
        import amac3d.topology.search as search

        g = self.grid
        rng = np.random.default_rng(2)
        for x, y, z in self.points[:1500] + self.outside:
            for st in (0, int(rng.integers(0, self.n_tets)), int(rng.integers(0, self.n_tets))):
                self.assertEqual(search.traverse(g, st, [x, y, z]), _ref_traverse(g, st, [x, y, z]))

    def test_metric_bit_identical(self):
        import amac3d.topology.search as search

        g = self.grid
        pts = self.points
        g._prev_tet_idx = 0
        new = [tuple(g.metric(*p)) for p in pts]
        prev_new = g._prev_tet_idx
        orig = search.locate
        search.locate = _ref_locate
        try:
            g._prev_tet_idx = 0
            ref = [tuple(g.metric(*p)) for p in pts]
        finally:
            search.locate = orig
        self.assertEqual(prev_new, g._prev_tet_idx)
        for a, b in zip(new, ref):
            self.assertTrue(all(x == y for x, y in zip(a, b)))
        self.assertEqual(len(new), len(ref))


def _oracle_ball_min_quality(coords, tets, metrics, dead_mask, node, ball, override):
    """Python composition of the metric wrappers (pre-JIT-port body)."""
    from amac3d.numerics.metric import det_metric, signed_volume, tet_quality

    if not len(ball):
        return 1.0
    min_q = float("inf")
    for tet_idx in ball:
        base = tet_idx * 4
        tn = [int(tets[base + j]) for j in range(4)]
        if tn[0] == -1:
            continue
        pts, mets, dets = [], [], []
        for n in tn:
            if n == node and override is not None:
                pts.append(list(override))
            else:
                if dead_mask[n]:
                    return -1.0
                pts.append(list(coords[3 * n : 3 * n + 3]))
            m = list(metrics[6 * n : 6 * n + 6])
            if not m or m[0] == -1:
                return -1.0
            mets.append(m)
            dets.append(det_metric(m))
        if signed_volume(*pts) < 1e-12:
            return -1.0
        min_q = min(min_q, tet_quality(*pts, mets, dets))
    return min_q


class TestQualityEvaluationPorts(unittest.TestCase):
    """Bitwise equality of the quality-evaluation JIT ports with the wrappers."""

    @classmethod
    def setUpClass(cls):
        from amac3d.mesh.grid import Grid

        cls.g = Grid.from_mesh(
            GEO_PATH,
            CUBE_PATH,
            metric_path=CROSS_HMAX0125_METRIC,
        )
        cls.rng = np.random.default_rng(12345)

    def _live_tets(self):
        g = self.g
        t = g.tetrahedra
        return [i for i in range(len(t) // 4) if t[4 * i] != -1]

    def test_ball_min_quality(self):
        from amac3d.base.kernels import ball_min_quality_jit

        g = self.g
        coords, tets, mm = g.coordinates, g.tetrahedra, g.metricMesh
        dead = g.dead_mask
        n_nodes = len(coords) // 3
        rng = np.random.default_rng(1)
        count = 0
        for node in range(n_nodes):
            if dead[node]:
                continue
            ball = list(g.ball_of(node))
            if not ball:
                continue
            for k in range(3):
                if k == 0:
                    ovr = None
                else:
                    ovr = coords[3 * node : 3 * node + 3] + rng.normal(0, 0.08 * k, 3)
                ref = _oracle_ball_min_quality(coords, tets, mm, dead, node, ball, ovr)
                got = float(
                    ball_min_quality_jit(
                        coords,
                        tets,
                        mm,
                        dead,
                        node,
                        np.asarray(ball, dtype=np.int64),
                        ovr is not None,
                        np.zeros(3) if ovr is None else np.asarray(ovr, dtype=np.float64),
                    )
                )
                self.assertEqual(ref, got)
                count += 1
        self.assertGreaterEqual(count, 3000)
        self.assertEqual(
            1.0,
            float(
                ball_min_quality_jit(
                    coords, tets, mm, dead, 0, np.zeros(0, dtype=np.int64), False, np.zeros(3)
                )
            ),
        )

    def test_ball_dead_and_dead_metric(self):
        from amac3d.base.kernels import ball_min_quality_jit

        g = self.g
        coords, tets = g.coordinates, g.tetrahedra
        n_nodes = len(coords) // 3
        rng = np.random.default_rng(2)
        hits = 0
        for _ in range(600):
            node = int(rng.integers(n_nodes))
            ball = list(g.ball_of(node))
            if not ball:
                continue
            base = ball[0] * 4
            victim = int(tets[base + int(rng.integers(4))])
            dead = g.dead_mask.copy()
            mm = g.metricMesh.copy()
            if rng.random() < 0.5:
                dead[victim] = True
            else:
                mm[6 * victim] = -1
            ovr = coords[3 * node : 3 * node + 3] + 0.01 if rng.random() < 0.5 else None
            ref = _oracle_ball_min_quality(coords, tets, mm, dead, node, ball, ovr)
            got = float(
                ball_min_quality_jit(
                    coords,
                    tets,
                    mm,
                    dead,
                    node,
                    np.asarray(ball, dtype=np.int64),
                    ovr is not None,
                    np.zeros(3) if ovr is None else np.asarray(ovr, dtype=np.float64),
                )
            )
            self.assertEqual(ref, got)
            hits += ref == -1.0
        self.assertGreater(hits, 100)

    def test_tet_volume_quality(self):
        from amac3d.base.kernels import tet_volume_quality_jit
        from amac3d.numerics.metric import det_metric, signed_volume, tet_quality

        g = self.g
        coords, tets, mm = g.coordinates, g.tetrahedra, g.metricMesh
        rng = np.random.default_rng(3)
        z3, z6 = np.zeros(3), np.zeros(6)
        live = self._live_tets()
        self.assertGreaterEqual(len(live), 3000)
        for i in live:
            nn = [int(x) for x in tets[4 * i : 4 * i + 4]]
            pts = [coords[3 * n : 3 * n + 3] for n in nn]
            ms = [mm[6 * n : 6 * n + 6] for n in nn]
            ds = [det_metric(m) for m in ms]
            sv, q = tet_volume_quality_jit(coords, mm, *nn, -2, z3, z6, False)
            self.assertEqual(sv, signed_volume(*pts))
            self.assertEqual(q, tet_quality(*pts, ms, ds))
            # override of one vertex (point and metric), split-style
            pos = int(rng.integers(4))
            np_ = np.asarray(pts[pos]) + rng.normal(0, 0.05, 3)
            nm = np.asarray(ms[pos]) * (1.0 + rng.random())
            nn2 = list(nn)
            nn2[pos] = -1
            pts2 = list(pts)
            pts2[pos] = np_
            ms2 = list(ms)
            ms2[pos] = nm
            ds2 = [det_metric(m) for m in ms2]
            sv, q = tet_volume_quality_jit(coords, mm, *nn2, -1, np_, nm, True)
            self.assertEqual(sv, signed_volume(*pts2))
            self.assertEqual(q, tet_quality(*pts2, ms2, ds2))
            # point-only override
            sv, q = tet_volume_quality_jit(coords, mm, *nn, nn[pos], np_, z6, False)
            pts3 = list(pts)
            pts3[pos] = np_
            self.assertEqual(sv, signed_volume(*pts3))
            self.assertEqual(q, tet_quality(*pts3, ms, ds))

    def test_edge_length_nodes(self):
        from amac3d.base.kernels import edge_length_nodes_jit
        from amac3d.numerics.metric import length_in_metric

        g = self.g
        coords, tets, mm = g.coordinates, g.tetrahedra, g.metricMesh
        n = 0
        for i in self._live_tets():
            nn = [int(x) for x in tets[4 * i : 4 * i + 4]]
            for a, b in ((nn[0], nn[1]), (nn[2], nn[0]), (nn[1], nn[3])):
                ref = length_in_metric(
                    mm[6 * a : 6 * a + 6],
                    mm[6 * b : 6 * b + 6],
                    coords[3 * a : 3 * a + 3],
                    coords[3 * b : 3 * b + 3],
                )
                self.assertEqual(ref, edge_length_nodes_jit(coords, mm, a, b))
                n += 1
        self.assertGreaterEqual(n, 3000)


class TestPliantForceSum(unittest.TestCase):
    """pliant_force_sum_jit equals the Python accumulation bitwise."""

    @classmethod
    def setUpClass(cls):
        from amac3d.mesh.grid import Grid

        cls.g = Grid.from_mesh(
            GEO_PATH,
            CUBE_PATH,
            metric_path=CROSS_HMAX0125_METRIC,
        )

    @staticmethod
    def _reference(coords, mm, dead, node, nbrs):
        from amac3d.operators.smooth import _pliant_force_arrays

        tot = [0.0, 0.0, 0.0]
        for nb in nbrs:
            f = _pliant_force_arrays(coords, mm, dead, node, nb)
            for k in range(3):
                tot[k] += f[k]
        return tot

    def _check(self, coords, mm, dead, node, nbrs):
        from amac3d.base.kernels import pliant_force_sum_jit
        from amac3d.numerics.metric import NOISE_FLOOR

        got = pliant_force_sum_jit(
            coords, mm, dead, node, np.asarray(nbrs, dtype=np.int64), NOISE_FLOOR
        ).tolist()
        self.assertEqual(got, self._reference(coords, mm, dead, node, nbrs))

    def test_all_live_nodes(self):
        from amac3d.topology.cavity import nodes_around_node

        g = self.g
        n = 0
        for node in range(len(g.coordinates) // 3):
            if g.dead_mask[node]:
                continue
            nbrs = nodes_around_node(g, node)
            self._check(g.coordinates, g.metricMesh, g.dead_mask, node, nbrs)
            n += 1
        self.assertGreaterEqual(n, 200)

    def test_dead_neighbours_and_missing_metrics(self):
        from amac3d.topology.cavity import nodes_around_node

        g = self.g
        coords = g.coordinates
        mm = g.metricMesh.copy()
        dead = g.dead_mask.copy()
        nn = len(coords) // 3
        for i in range(0, nn, 7):
            dead[i] = True
        for i in range(3, nn, 11):
            mm[6 * i] = -1.0
        n = 0
        for node in range(nn):
            if g.dead_mask[node]:
                continue
            nbrs = nodes_around_node(g, node)
            self._check(coords, mm, dead, node, nbrs)
            n += 1
        self.assertGreaterEqual(n, 200)


class TestReportDiagnosticPorts(unittest.TestCase):
    """Bitwise equality of the diagnostics.py JIT diagnostics with the old Python bodies."""

    @staticmethod
    def _grid(modified):
        from amac3d.mesh.grid import Grid

        g = Grid.from_mesh(
            GEO_PATH,
            CUBE_PATH,
            metric_path=CROSS_HMAX0125_METRIC,
        )
        if modified:
            n_tets = len(g.tetrahedra) // 4
            for t in range(3, n_tets, 17):
                g.tetrahedra[4 * t : 4 * t + 4] = -1
            for v in range(5, len(g.coordinates) // 3, 23):
                g.dead_mask[v] = True
            # Flatten one live tet: place its last vertex in the plane of the others.
            for t in range(n_tets):
                vs = g.tetrahedra[4 * t : 4 * t + 4]
                if vs[0] != -1 and not any(g.dead_mask[v] for v in vs):
                    c = g.coordinates
                    c[vs[3] * 3 : vs[3] * 3 + 3] = (
                        c[vs[0] * 3 : vs[0] * 3 + 3]
                        + c[vs[1] * 3 : vs[1] * 3 + 3]
                        + c[vs[2] * 3 : vs[2] * 3 + 3]
                    ) / 3.0
                    break
        return g

    @staticmethod
    def _ref_qualities(grid):
        from amac3d.numerics.metric import (
            det_metric,
            exp_metric,
            marcum_alauzet_edge_weight,
            tet_quality,
        )
        from amac3d.records.diagnostics import _build_quality_result

        tets = grid.tetrahedra
        ml = grid.metricLog
        qualities, ma_weights = [], []
        for t in range(len(tets) // 4):
            base = 4 * t
            verts = [tets[base + k] for k in range(4)]
            if verts[0] == -1:
                continue
            pts = [grid.coordinates[v * 3 : v * 3 + 3] for v in verts]
            metrics = [grid.metricMesh[v * 6 : v * 6 + 6] for v in verts]
            dets = [det_metric(m) for m in metrics]
            qualities.append(tet_quality(pts[0], pts[1], pts[2], pts[3], metrics, dets))
            logs = [ml[v * 6 : v * 6 + 6] for v in verts]
            mk_log = [(logs[0][i] + logs[1][i] + logs[2][i] + logs[3][i]) / 4.0 for i in range(6)]
            mk = exp_metric(mk_log)
            det_mk = det_metric(mk)
            w = marcum_alauzet_edge_weight(pts[0], pts[1], pts[2], pts[3], metrics, det_mk, mk=mk)
            if w != float("inf") and w != float("-inf"):
                ma_weights.append(w)
        return _build_quality_result(qualities, ma_weights)

    @staticmethod
    def _ref_min_quality(grid):
        from amac3d.numerics.metric import det_metric, tet_quality

        tets = grid.tetrahedra
        worst = float("inf")
        for t in range(len(tets) // 4):
            base = 4 * t
            verts = [tets[base + k] for k in range(4)]
            if verts[0] == -1:
                continue
            pts = [grid.coordinates[v * 3 : v * 3 + 3] for v in verts]
            metrics = [grid.metricMesh[v * 6 : v * 6 + 6] for v in verts]
            dets = [det_metric(m) for m in metrics]
            q = tet_quality(pts[0], pts[1], pts[2], pts[3], metrics, dets)
            if 0.0 < q < worst:
                worst = q
        return worst if worst < float("inf") else 0.0

    @staticmethod
    def _ref_complexity(grid):
        from amac3d.numerics.metric import det_metric, volume_abs

        coords, tets, mm = grid.coordinates, grid.tetrahedra, grid.metricMesh
        complexity = 0.0
        for i in range(0, len(tets), 4):
            verts = tets[i : i + 4]
            if verts[0] == -1:
                continue
            if any(grid.dead_mask[v] for v in verts):
                continue
            pts = [coords[v * 3 : v * 3 + 3] for v in verts]
            vol = volume_abs(pts[0], pts[1], pts[2], pts[3])
            for v in verts:
                m = mm[v * 6 : v * 6 + 6]
                if len(m) == 0 or m[0] == -1:
                    continue
                det = det_metric(m)
                if det > 0.0:
                    complexity += math.sqrt(det) * vol / 4.0
        return complexity

    def _cases(self):
        for modified in (False, True):
            yield modified, self._grid(modified)

    def test_element_qualities(self):
        from amac3d.records.diagnostics import compute_element_qualities

        for modified, g in self._cases():
            g._diag_cache.clear()
            got = compute_element_qualities(g)
            self.assertEqual(got, self._ref_qualities(g), modified)

    def test_min_element_quality(self):
        from amac3d.records.diagnostics import min_element_quality

        for modified, g in self._cases():
            g._diag_cache.clear()
            self.assertEqual(min_element_quality(g), self._ref_min_quality(g), modified)

    def test_complexity(self):
        from amac3d.records.diagnostics import compute_complexity

        for modified, g in self._cases():
            g._diag_cache.clear()
            self.assertEqual(compute_complexity(g), self._ref_complexity(g), modified)

    def test_flat_tet_indices(self):
        from amac3d.records.diagnostics import flat_tet_indices, tet_is_flat

        for modified, g in self._cases():
            g._diag_cache.clear()
            ref = [t for t in range(len(g.tetrahedra) // 4) if tet_is_flat(g, t)]
            got = flat_tet_indices(g)
            self.assertEqual(got, ref, modified)
            if modified:
                self.assertGreaterEqual(len(ref), 1)

    def test_exp_metric_batch_bitwise(self):
        from amac3d.numerics.metric import exp_metric, exp_metric_batch

        for modified, g in self._cases():
            tets = g.tetrahedra
            live = np.flatnonzero(tets[0::4] != -1)
            verts = tets.reshape(-1, 4)[live]
            ml = g.metricLog.reshape(-1, 6)
            mk_log = (ml[verts[:, 0]] + ml[verts[:, 1]] + ml[verts[:, 2]] + ml[verts[:, 3]]) / 4.0
            batch = exp_metric_batch(mk_log)
            for i in range(len(live)):
                self.assertEqual(batch[i].tolist(), exp_metric(mk_log[i].tolist()))


# ------------------------------------------------------------------ #
#  Swap angle measures: pre-port Python logic of swap.py              #
# ------------------------------------------------------------------ #


def _ref_angle_between(u, v):
    from amac3d.numerics.metric import NOISE_FLOOR, dot_product, norm_of_vec

    d = dot_product(u, v)
    mu = norm_of_vec(u)
    mv = norm_of_vec(v)
    if mu < NOISE_FLOOR or mv < NOISE_FLOOR:
        return 0.0
    cos_theta = max(-1.0, min(1.0, d / (mu * mv)))
    return math.acos(cos_theta)


def _ref_dihedral_angle(coords, tet_nodes):
    from amac3d.numerics.metric import face_normal
    from amac3d.topology.cavity import collect_tet_faces

    faces = collect_tet_faces(list(tet_nodes), 0)
    normals = []
    for a, b, c in faces:
        pa = coords[a * 3 : a * 3 + 3]
        pb = coords[b * 3 : b * 3 + 3]
        pc = coords[c * 3 : c * 3 + 3]
        normals.append(face_normal(pa, pb, pc))
    pairs = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
    return [_ref_angle_between(normals[i], normals[j]) for i, j in pairs]


def _ref_solid_angle(coords, tet_nodes, vertex):
    from amac3d.numerics.metric import dot_product, unit_vec

    tet = list(tet_nodes)
    others = [v for v in tet if v != vertex]
    if len(others) != 3:
        return 0.0

    vp = coords[vertex * 3 : vertex * 3 + 3]
    pts = [coords[o * 3 : o * 3 + 3] for o in others]

    v1 = unit_vec([pts[0][k] - vp[k] for k in range(3)])
    v2 = unit_vec([pts[1][k] - vp[k] for k in range(3)])
    v3 = unit_vec([pts[2][k] - vp[k] for k in range(3)])

    cos_a = max(-1.0, min(1.0, dot_product(v2, v3)))
    cos_b = max(-1.0, min(1.0, dot_product(v1, v3)))
    cos_c = max(-1.0, min(1.0, dot_product(v1, v2)))

    A = math.acos(cos_a)
    B = math.acos(cos_b)
    C = math.acos(cos_c)
    s = (A + B + C) / 2.0

    if s <= max(A, B, C):
        return 0.0
    try:
        tan_e4 = math.sqrt(
            math.tan(s / 2) * math.tan((s - A) / 2) * math.tan((s - B) / 2) * math.tan((s - C) / 2)
        )
        return 4.0 * math.atan(tan_e4)
    except ValueError:
        return 0.0


def _same_float(x, y):
    """Bitwise-equal floats; two NaNs count as equal."""
    return (x == y) or (x != x and y != y)


class TestSwapAngleKernels(unittest.TestCase):
    """Bitwise equality of the angle-measure kernels with the Python logic."""

    @classmethod
    def setUpClass(cls):
        from amac3d.mesh.grid import Grid

        cls.g = Grid.from_mesh(
            GEO_PATH,
            CUBE_PATH,
            metric_path=CROSS_HMAX0125_METRIC,
        )

    def _check_tet(self, coords, nodes):
        """Compare all three measures on one node-index tet; return 1."""
        from amac3d.base.kernels import dihedral_angles_jit, solid_angle_jit, tet_angle_measures_jit

        coords_np = np.asarray(coords, dtype=np.float64)
        n0, n1, n2, n3 = (int(v) for v in nodes)
        ref_d = _ref_dihedral_angle(coords, (n0, n1, n2, n3))
        got_d = dihedral_angles_jit(coords_np, n0, n1, n2, n3).tolist()
        for a, b in zip(got_d, ref_d):
            self.assertTrue(_same_float(a, b), (nodes, got_d, ref_d))
        ref_s = []
        for v in (n0, n1, n2, n3):
            r = _ref_solid_angle(coords, (n0, n1, n2, n3), v)
            k = solid_angle_jit(coords_np, n0, n1, n2, n3, v)
            self.assertTrue(_same_float(k, r), (nodes, v, k, r))
            ref_s.append(r)
        mn, mx, ms = tet_angle_measures_jit(coords_np, n0, n1, n2, n3)
        self.assertTrue(_same_float(mn, min(ref_d)))
        self.assertTrue(_same_float(mx, max(ref_d)))
        self.assertTrue(_same_float(ms, max(ref_s)))
        return 1

    def test_live_tets_and_wrappers(self):
        import amac3d.operators.swap as swap

        g = self.g
        tets = g.tetrahedra
        coords = g.coordinates
        count = 0
        for t in range(len(tets) // 4):
            if tets[4 * t] == -1:
                continue
            nodes = [int(tets[4 * t + k]) for k in range(4)]
            count += self._check_tet(coords, nodes)
            ref_d = _ref_dihedral_angle(coords, nodes)
            wrapped = swap.dihedral_angle(g, t)
            self.assertIsInstance(wrapped, list)
            self.assertEqual(wrapped, ref_d)
            self.assertEqual(swap._min_dihedral(g, t), min(ref_d))
            self.assertEqual(swap._max_dihedral(g, t), max(ref_d))
            ref_s = [_ref_solid_angle(coords, nodes, v) for v in nodes]
            for v, r in zip(nodes, ref_s):
                self.assertEqual(swap.solid_angle(g, t, v), r)
            self.assertEqual(swap._max_solid(g, t), max(ref_s))
        self.assertGreater(count, 0)

    def test_harvested_swap_shells(self):
        import amac3d.operators.swap as swap

        g = self.g
        tets = g.tetrahedra
        coords = g.coordinates
        levels = g.pointLevels
        edges = set()
        live = [t for t in range(len(tets) // 4) if tets[4 * t] != -1][:300]
        for t in live:
            v = [int(tets[4 * t + k]) for k in range(4)]
            for i in range(4):
                for j in range(i + 1, 4):
                    a, b = min(v[i], v[j]), max(v[i], v[j])
                    if levels[a] >= 1 and levels[b] >= 1:
                        continue
                    edges.add((a, b))
        count = 0
        n_configs = 0
        for edge in sorted(edges):
            for config in swap.get_edge_swap_configs(g, edge):
                n_configs += 1
                for tet in config:
                    count += self._check_tet(coords, tet)
        self.assertGreater(n_configs, 0)
        self.assertGreater(count, 0)

    def test_degenerate_tets(self):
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
            0.0,
            0.0,
            1.0,  # 3
            1.0,
            1.0,
            0.0,  # 4  coplanar with 0, 1, 2
            2.0,
            0.0,
            0.0,  # 5  collinear with 0, 1
            1e-20,
            0.0,
            0.0,
        ]  # 6  within noise floor of 0
        cases = [
            (0, 1, 2, 4),  # flat tet
            (0, 1, 5, 3),  # zero-area face (collinear 0, 1, 5)
            (0, 1, 5, 4),  # zero-area face and coplanar
            (0, 0, 1, 2),  # repeated node
            (0, 1, 1, 1),  # repeated node, three copies
            (0, 6, 1, 2),  # zero-length edge below the noise floor
            (0, 1, 2, 3),  # regular tet
            (0, 2, 1, 3),  # inverted tet
        ]
        count = 0
        for nodes in cases:
            count += self._check_tet(coords, nodes)
        self.assertEqual(count, len(cases))


def _ref_adaptive_thresholds(grid):
    """Pre-port Python loop of swap.compute_adaptive_thresholds."""
    from amac3d.numerics.metric import volume_abs

    tets = grid.tetrahedra
    coords = grid.coordinates
    n_tets = len(tets) // 4
    if n_tets == 0:
        return None
    min_d, max_d, max_s = [], [], []
    for t in range(n_tets):
        tet = [tets[4 * t + k] for k in range(4)]
        if tet[0] == -1:
            continue
        if any(grid.dead_mask[v] for v in tet):
            continue
        pts = [coords[v * 3 : v * 3 + 3] for v in tet]
        vol = volume_abs(pts[0], pts[1], pts[2], pts[3])
        if vol > 1e-12:
            angles = _ref_dihedral_angle(coords, tet)
            min_d.append(min(angles))
            max_d.append(max(angles))
            max_s.append(max(_ref_solid_angle(coords, tet, v) for v in tet))
    if not min_d:
        return None
    mesh_min = min(min_d)
    mesh_max = max(max_d)
    mesh_max_solid = max(max_s)
    return {
        "smallDihedralThreshold": min(math.radians(30), mesh_min + math.radians(10)),
        "largeDihedralThreshold": max(math.radians(150), mesh_max - math.radians(20)),
        "largeSolidThreshold": max(math.radians(240), mesh_max_solid - math.radians(60)),
        "meshMinDihedral": mesh_min,
        "meshMaxDihedral": mesh_max,
        "meshMaxSolid": mesh_max_solid,
    }


def _ref_edge_swap_configs(grid, edge):
    """Pre-port Python loop of swap.get_edge_swap_configs."""
    from amac3d.numerics.metric import signed_volume
    from amac3d.operators.swap import _get_edge_swap_patterns
    from amac3d.topology.cavity import shell_of_edge

    coords = grid.coordinates
    tets = grid.tetrahedra

    try:
        neighbours = shell_of_edge(grid, edge[0], edge[1])
    except ValueError:
        return []

    n_shell = len(neighbours)
    if n_shell < 3 or n_shell > 6:
        return []

    edge_set = set(edge)
    # Extract equatorial edges for each tet in the shell
    eq_edges = []
    for t_idx in neighbours:
        verts = [tets[4 * t_idx + k] for k in range(4)]
        eq = [v for v in verts if v not in edge_set]
        if len(eq) == 2:
            eq_edges.append((eq[0], eq[1]))
        else:
            return []

    if len(eq_edges) != n_shell:
        return []

    # Sort the equatorial vertices into a consecutive loop
    surround = [eq_edges[0][0], eq_edges[0][1]]
    used_edges = {0}

    while len(surround) < n_shell:
        current = surround[-1]
        found = False
        for idx, (u, v) in enumerate(eq_edges):
            if idx in used_edges:
                continue
            if u == current:
                surround.append(v)
                used_edges.add(idx)
                found = True
                break
            elif v == current:
                surround.append(u)
                used_edges.add(idx)
                found = True
                break
        if not found:
            return []

    # Verify the loop closes
    last = surround[-1]
    first = surround[0]
    closed = False
    for idx, (u, v) in enumerate(eq_edges):
        if (u == last and v == first) or (v == last and u == first):
            closed = True
            break
    if not closed:
        return []

    patterns = _get_edge_swap_patterns()
    configs = []
    v_top, v_bot = edge

    for pattern in patterns.get(n_shell, []):
        for rotation in range(n_shell):
            new_tets = []
            valid = True

            for tri in pattern:
                eq_nodes = [(idx + rotation) % n_shell for idx in tri]
                actual = [surround[i] for i in eq_nodes]

                # Two tets per equatorial triangle
                for apex in (v_top, v_bot):
                    tet_verts = [apex] + actual
                    if any(grid.dead_mask[v] for v in tet_verts):
                        valid = False
                        break
                    pts = [coords[v * 3 : v * 3 + 3] for v in tet_verts]
                    sv = signed_volume(pts[0], pts[1], pts[2], pts[3])
                    if sv <= 0:
                        valid = False
                        break
                    new_tets.append(tet_verts)

                if not valid:
                    break

            if valid and new_tets:
                configs.append(new_tets)

    return configs


class TestAdaptiveThresholdsKernel(unittest.TestCase):
    """compute_adaptive_thresholds equals the Python loop bitwise."""

    @classmethod
    def setUpClass(cls):
        from amac3d.mesh.grid import Grid

        cls.g = Grid.from_mesh(
            GEO_PATH,
            CUBE_PATH,
            metric_path=CROSS_HMAX0125_METRIC,
        )

    def _copy(self):
        import copy

        h = copy.copy(self.g)
        h.coordinates = np.array(self.g.coordinates, dtype=np.float64)
        h.tetrahedra = np.array(self.g.tetrahedra)
        h.dead_mask = np.array(self.g.dead_mask)
        return h

    def test_numpy_tetrahedra(self):
        import amac3d.operators.swap as swap

        got = swap.compute_adaptive_thresholds(self.g)
        self.assertIsNotNone(got)
        self.assertEqual(got, _ref_adaptive_thresholds(self.g))

    def test_list_tetrahedra(self):
        import amac3d.operators.swap as swap

        h = self._copy()
        h.tetrahedra = [int(v) for v in h.tetrahedra]
        self.assertEqual(swap.compute_adaptive_thresholds(h), _ref_adaptive_thresholds(h))

    def test_perturbed(self):
        import amac3d.operators.swap as swap

        h = self._copy()
        tets = h.tetrahedra
        n = len(tets) // 4
        for t in (0, 5, n // 2):
            tets[4 * t : 4 * t + 4] = -1
        h.dead_mask[int(tets[4 * 7 + 1])] = True
        # flatten one tet: move node 3 onto the plane of nodes 0, 1, 2
        t = 11
        n0, n1, n2, n3 = (int(tets[4 * t + k]) for k in range(4))
        c = h.coordinates
        c[3 * n3 : 3 * n3 + 3] = (
            c[3 * n0 : 3 * n0 + 3] + c[3 * n1 : 3 * n1 + 3] + c[3 * n2 : 3 * n2 + 3]
        ) / 3.0
        self.assertEqual(swap.compute_adaptive_thresholds(h), _ref_adaptive_thresholds(h))

    def test_all_deleted(self):
        import amac3d.operators.swap as swap

        h = self._copy()
        h.tetrahedra[:] = -1
        self.assertIsNone(swap.compute_adaptive_thresholds(h))
        self.assertIsNone(_ref_adaptive_thresholds(h))


class TestEdgeSwapConfigsKernel(unittest.TestCase):
    """get_edge_swap_configs equals the Python loop bitwise."""

    @classmethod
    def setUpClass(cls):
        from amac3d.mesh.grid import Grid

        cls.g = Grid.from_mesh(
            GEO_PATH,
            CUBE_PATH,
            metric_path=CROSS_HMAX0125_METRIC,
        )

    def _copy(self):
        import copy

        h = copy.copy(self.g)
        h.coordinates = np.array(self.g.coordinates, dtype=np.float64)
        h.tetrahedra = np.array(self.g.tetrahedra)
        h.dead_mask = np.array(self.g.dead_mask)
        return h

    @staticmethod
    def _edges(grid, limit=None):
        tets = grid.tetrahedra
        edges = set()
        live = [t for t in range(len(tets) // 4) if tets[4 * t] != -1]
        for t in live[:limit]:
            v = [int(tets[4 * t + k]) for k in range(4)]
            for i in range(4):
                for j in range(i + 1, 4):
                    edges.add((min(v[i], v[j]), max(v[i], v[j])))
        return sorted(edges)

    def _compare(self, grid, edges):
        import amac3d.operators.swap as swap

        n_configs = 0
        sizes = set()
        for e in edges:
            got = swap.get_edge_swap_configs(grid, e)
            self.assertEqual(got, _ref_edge_swap_configs(grid, e))
            n_configs += len(got)
            if got:
                sizes.add(len(got[0]) // 2 + 2)
        return n_configs, sizes

    def test_all_edges(self):
        edges = self._edges(self.g)
        n_configs, sizes = self._compare(self.g, edges)
        self.assertGreater(n_configs, 0)
        self.assertGreater(len(sizes), 1)

    def test_list_tetrahedra(self):
        h = self._copy()
        h.tetrahedra = [int(v) for v in h.tetrahedra]
        n_configs, _ = self._compare(h, self._edges(h, 300))
        self.assertGreater(n_configs, 0)

    def test_perturbed(self):
        import amac3d.operators.swap as swap

        h = self._copy()
        edges = self._edges(h, 400)
        ring_nodes = []
        shell_edges = []
        for e in edges:
            configs = swap.get_edge_swap_configs(h, e)
            if configs:
                ring_nodes.append(configs[0][0][1])
                shell_edges.append(e)
            if len(ring_nodes) >= 3:
                break
        self.assertEqual(len(ring_nodes), 3)
        h.dead_mask[ring_nodes[0]] = True
        # flatten ring_nodes[1] onto the origin plane of ring_nodes[2]
        c = h.coordinates
        a, b = ring_nodes[1], ring_nodes[2]
        c[3 * a : 3 * a + 3] = c[3 * b : 3 * b + 3]
        c[3 * b + 2] = c[3 * a + 2] = -1.0
        touched = shell_edges
        base = sum(len(swap.get_edge_swap_configs(self.g, e)) for e in touched)
        n_configs, _ = self._compare(h, self._edges(h, 400))
        after = sum(len(swap.get_edge_swap_configs(h, e)) for e in touched)
        self.assertNotEqual(base, after)
        self.assertGreater(n_configs, 0)


def _ref_swap_conserves_volume(grid, old_tets, new_config, tol=1e-9):
    """Python reference for swap._swap_conserves_volume."""
    from amac3d.numerics.metric import signed_volume

    coords = grid.coordinates
    tets = grid.tetrahedra

    v_old = 0.0
    for t in old_tets:
        base = 4 * t
        if tets[base] == -1:
            return False
        if any(grid.dead_mask[tets[base + k]] for k in range(4)):
            return False
        pts = [coords[tets[base + k] * 3 : tets[base + k] * 3 + 3] for k in range(4)]
        v_old += abs(signed_volume(pts[0], pts[1], pts[2], pts[3]))

    v_new = 0.0
    for tet in new_config:
        if any(grid.dead_mask[v] for v in tet):
            return False
        pts = [coords[v * 3 : v * 3 + 3] for v in tet]
        v_new += abs(signed_volume(pts[0], pts[1], pts[2], pts[3]))

    return abs(v_new - v_old) <= tol * max(1.0, v_old)


def _ref_metric_quality_of_config(grid, tet_idx):
    """Python reference for swap._metric_quality_of_config."""
    from amac3d.numerics.metric import det_metric, tet_quality

    tets = grid.tetrahedra
    coords = grid.coordinates
    mm = grid.metricMesh
    base = tet_idx * 4
    verts = [tets[base + k] for k in range(4)]
    pts = [coords[v * 3 : v * 3 + 3] for v in verts]
    metrics = [mm[v * 6 : v * 6 + 6] for v in verts]
    dets = [det_metric(m) for m in metrics]
    return tet_quality(pts[0], pts[1], pts[2], pts[3], metrics, dets)


def _ref_metric_quality_of_new_config(grid, config):
    """Python reference for swap._metric_quality_of_new_config."""
    from amac3d.numerics.metric import det_metric, tet_quality

    coords = grid.coordinates
    mm = grid.metricMesh
    min_q = float("inf")
    for tet in config:
        pts = [coords[v * 3 : v * 3 + 3] for v in tet]
        metrics = [mm[v * 6 : v * 6 + 6] for v in tet]
        dets = [det_metric(m) for m in metrics]
        q = tet_quality(pts[0], pts[1], pts[2], pts[3], metrics, dets)
        min_q = min(min_q, q)
    return min_q


def _ref_score_configs(grid, edge_shell, configs):
    """Python reference for the local_reconnection configuration scoring loop."""
    import amac3d.operators.swap as swap
    from amac3d.numerics.metric import signed_volume

    best_config = None
    best_min_q = float("-inf")
    for config in configs:
        if edge_shell is not None and not swap._swap_conserves_volume(grid, edge_shell, config):
            continue
        config_qualities = []
        for tet in config:
            if any(grid.dead_mask[v] for v in tet):
                config_qualities.append(-1e6)
                continue
            pts = [grid.coordinates[v * 3 : v * 3 + 3] for v in tet]
            sv = signed_volume(pts[0], pts[1], pts[2], pts[3])
            if sv <= 1e-15:
                config_qualities.append(-1e6)
                continue
            grid.tetrahedra.extend(tet)
            temp_idx = len(grid.tetrahedra) // 4 - 1
            q = swap._evaluate_quality(grid, temp_idx, "min-dihedral")
            config_qualities.append(q)
            del grid.tetrahedra[temp_idx * 4 : temp_idx * 4 + 4]
        min_q = min(config_qualities) if config_qualities else -1e6
        if min_q > best_min_q:
            best_min_q = min_q
            best_config = config
    return best_config, best_min_q


class TestSwapScoreConfigsKernel(unittest.TestCase):
    """swap_score_configs_jit equals the Python scoring loop bitwise."""

    @classmethod
    def setUpClass(cls):
        from amac3d.mesh.grid import Grid

        cls.g = Grid.from_mesh(
            GEO_PATH,
            CUBE_PATH,
            metric_path=CROSS_HMAX0125_METRIC,
        )

    def _copy(self):
        import copy

        h = copy.copy(self.g)
        h.coordinates = np.array(self.g.coordinates, dtype=np.float64)
        h.tetrahedra = [int(v) for v in self.g.tetrahedra]
        h.dead_mask = np.array(self.g.dead_mask)
        return h

    def _check(self, h, shell, configs, expect_kept=None):
        from amac3d.base.kernels import swap_score_configs_jit

        old = np.array(
            [[int(h.tetrahedra[4 * t + k]) for k in range(4)] for t in (shell or [])],
            dtype=np.int64,
        ).reshape(-1, 4)
        arr = np.array(configs, dtype=np.int64).reshape(len(configs), len(configs[0]), 4)
        has_shell = shell is not None
        idx, q = swap_score_configs_jit(
            np.asarray(h.coordinates, dtype=np.float64),
            np.asarray(h.dead_mask, dtype=np.bool_),
            old if has_shell else np.zeros((0, 4), dtype=np.int64),
            has_shell,
            arr,
            1e-9,
        )
        ref_cfg, ref_q = _ref_score_configs(h, shell if has_shell else None, configs)
        if ref_cfg is None:
            self.assertEqual(idx, -1)
        else:
            self.assertIs(configs[idx], ref_cfg)
            self.assertTrue(q == ref_q)
        return idx

    def test_harvested_edges(self):
        import amac3d.operators.swap as swap
        from amac3d.topology.cavity import shell_of_edge

        h = self._copy()
        tets = h.tetrahedra
        edges = set()
        for t in range(len(tets) // 4):
            v = [tets[4 * t + k] for k in range(4)]
            for i in range(4):
                for j in range(i + 1, 4):
                    edges.add((min(v[i], v[j]), max(v[i], v[j])))
        n = 0
        kept = set()
        for e in sorted(edges):
            try:
                shell = shell_of_edge(h, e[0], e[1])
            except ValueError:
                continue
            configs = swap.get_edge_swap_configs(h, e, shell=shell)
            if not configs or any(len(c) != len(configs[0]) for c in configs):
                continue
            n += 1
            kept.add(self._check(h, shell, configs) >= 0)
            self._check(h, None, configs)
            # flattened tet in the first config, then a dead node in the last
            bad = [[list(t) for t in c] for c in configs]
            bad[0][0] = [bad[0][0][0], bad[0][0][1], bad[0][0][2], bad[0][0][2]]
            self._check(h, shell, bad)
            self._check(h, None, bad)
            v = configs[-1][0][0]
            h.dead_mask[v] = True
            self._check(h, shell, configs)
            self._check(h, None, configs)
            h.dead_mask[v] = False
        self.assertGreater(n, 0)
        self.assertIn(True, kept)


class TestSwapQualityKernels(unittest.TestCase):
    """Volume guard and metric-quality wrappers equal the Python logic bitwise."""

    @classmethod
    def setUpClass(cls):
        from amac3d.mesh.grid import Grid

        cls.g = Grid.from_mesh(
            GEO_PATH,
            CUBE_PATH,
            metric_path=CROSS_HMAX0125_METRIC,
        )

    def _copy(self):
        import copy

        h = copy.copy(self.g)
        h.coordinates = np.array(self.g.coordinates, dtype=np.float64)
        h.tetrahedra = [int(v) for v in self.g.tetrahedra]
        h.dead_mask = np.array(self.g.dead_mask)
        return h

    @staticmethod
    def _live(grid):
        tets = grid.tetrahedra
        return [t for t in range(len(tets) // 4) if tets[4 * t] != -1]

    def test_harvested_shells_and_configs(self):
        import amac3d.operators.swap as swap
        from amac3d.topology.cavity import shell_of_edge

        h = self._copy()
        tets = h.tetrahedra
        edges = set()
        for t in self._live(h):
            v = [tets[4 * t + k] for k in range(4)]
            for i in range(4):
                for j in range(i + 1, 4):
                    edges.add((min(v[i], v[j]), max(v[i], v[j])))
        n_cfg = 0
        seen = set()
        for e in sorted(edges):
            try:
                shell = shell_of_edge(h, e[0], e[1])
            except ValueError:
                continue
            for config in swap.get_edge_swap_configs(h, e):
                n_cfg += 1
                variants = [config, config[:-1], config + [config[0]]]
                for cfg in variants:
                    for tol in (1e-9, 1e-15, 0.0):
                        got = swap._swap_conserves_volume(h, shell, cfg, tol)
                        self.assertEqual(got, _ref_swap_conserves_volume(h, shell, cfg, tol))
                        seen.add(got)
                self.assertTrue(
                    _same_float(
                        swap._metric_quality_of_new_config(h, config),
                        _ref_metric_quality_of_new_config(h, config),
                    )
                )
        self.assertGreater(n_cfg, 0)
        self.assertEqual(seen, {True, False})

    def test_per_tet_quality(self):
        import amac3d.operators.swap as swap

        h = self._copy()
        live = self._live(h)
        self.assertGreater(len(live), 0)
        for t in live:
            self.assertTrue(
                _same_float(
                    swap._metric_quality_of_config(h, t), _ref_metric_quality_of_config(h, t)
                )
            )

    @staticmethod
    def _toy(as_list):
        from types import SimpleNamespace

        # nodes 0-3 base tet (+z apex 3), 4 below the base (bipyramid), 5 far,
        # 6 flat (coplanar with 0,1,2), 7 inverted-orientation helper
        pts = [
            0,
            0,
            0,
            1,
            0,
            0,
            0,
            1,
            0,
            0.3,
            0.3,
            1,
            0.3,
            0.3,
            -1,
            5,
            5,
            5,
            0.4,
            0.4,
            0,
            0.1,
            0.2,
            0.7,
        ]
        iso = [1, 0, 0, 1, 0, 1]
        aniso = [4, 0.5, 0, 1, 0.2, 0.3]
        bad = [1, 2, 0, 1, 0, 1]
        mm = np.array(iso * 3 + aniso + iso + aniso + bad + iso, dtype=np.float64)
        tets = [0, 1, 2, 3, 0, 2, 1, 4, 0, 1, 2, 6, 0, 0, 1, 2, 1, 0, 2, 3, 0, 1, 2, 5, 0, 1, 3, 7]
        dead = np.zeros(8, dtype=np.bool_)
        coords = list(pts) if as_list else np.array(pts, dtype=np.float64)
        return SimpleNamespace(
            coordinates=coords, tetrahedra=list(tets), dead_mask=dead, metricMesh=mm
        )

    def test_degenerate_and_folded(self):
        import amac3d.operators.swap as swap

        for as_list in (True, False):
            g = self._toy(as_list)
            n_tet = len(g.tetrahedra) // 4
            for t in range(n_tet):
                self.assertTrue(
                    _same_float(
                        swap._metric_quality_of_config(g, t), _ref_metric_quality_of_config(g, t)
                    )
                )
            configs = [
                [[g.tetrahedra[4 * t + k] for k in range(4)] for t in ts]
                for ts in ([0], [0, 1], [2], [3], [4], [0, 4, 5], [6, 1])
            ]
            for cfg in configs:
                self.assertTrue(
                    _same_float(
                        swap._metric_quality_of_new_config(g, cfg),
                        _ref_metric_quality_of_new_config(g, cfg),
                    )
                )
            self.assertEqual(swap._metric_quality_of_new_config(g, []), float("inf"))

            # bipyramid 0,1,2 with apexes 3 and 4: one 2-tet cavity vs 3-tet
            old = [0, 1]
            two = [[0, 1, 2, 3], [0, 2, 1, 4]]
            three = [[0, 1, 3, 4], [1, 2, 3, 4], [2, 0, 3, 4]]
            cases = [
                (old, two),
                (old, three),
                (old, two[:1]),
                (old, two + two[:1]),
                (old, []),
                ([0], two),
                ([0, 1, 2], two),
            ]
            outcomes = set()
            for ot, nc in cases:
                got = swap._swap_conserves_volume(g, ot, nc)
                outcomes.add(got)
                self.assertEqual(got, _ref_swap_conserves_volume(g, ot, nc))
            self.assertEqual(outcomes, {True, False})

            # old tet marked deleted
            g.tetrahedra[4:8] = [-1, -1, -1, -1]
            self.assertFalse(swap._swap_conserves_volume(g, [0, 1], two))
            self.assertEqual(
                swap._swap_conserves_volume(g, [0, 1], two),
                _ref_swap_conserves_volume(g, [0, 1], two),
            )
            g.tetrahedra[4:8] = [0, 2, 1, 4]
            # dead node in old tets, and in the new config
            g.dead_mask[3] = True
            self.assertFalse(swap._swap_conserves_volume(g, [0, 1], two))
            g.dead_mask[3] = False
            g.dead_mask[4] = True
            self.assertEqual(
                swap._swap_conserves_volume(g, [0], two), _ref_swap_conserves_volume(g, [0], two)
            )
            self.assertFalse(swap._swap_conserves_volume(g, [0], two))
            g.dead_mask[4] = False

    def test_kernels_direct(self):
        from amac3d.base.kernels import config_min_quality_jit, swap_conserves_volume_jit

        g = self._toy(False)
        coords = g.coordinates
        dead = g.dead_mask
        two = np.array([[0, 1, 2, 3], [0, 2, 1, 4]], dtype=np.int64)
        self.assertTrue(swap_conserves_volume_jit(coords, dead, two, two, 1e-9))
        self.assertFalse(swap_conserves_volume_jit(coords, dead, two, two[:1], 1e-9))
        q = config_min_quality_jit(coords, g.metricMesh, two)
        self.assertTrue(_same_float(q, _ref_metric_quality_of_new_config(g, two.tolist())))


# ------------------------------------------------------------------ #
#  Collapse gate kernels                                              #
# ------------------------------------------------------------------ #


def _ref_check_duplicate_cell(grid, pc, po, shell):
    tets = grid.tetrahedra
    ball = grid.ballOfNode
    shell_set = set(shell)
    existing = set()
    existing_faces = set()
    for t in ball.get(po, []):
        if tets[4 * t] == -1:
            continue
        existing.add(tuple(sorted(tets[4 * t : 4 * t + 4])))
        if t in shell_set:
            continue
        nodes_o = sorted(tets[4 * t : 4 * t + 4])
        for skip in range(4):
            existing_faces.add(tuple(n for k, n in enumerate(nodes_o) if k != skip))
    for t in ball.get(pc, []):
        if t in shell_set:
            continue
        if tets[4 * t] == -1:
            continue
        nodes = list(tets[4 * t : 4 * t + 4])
        merged = tuple(sorted(po if n == pc else n for n in nodes))
        if merged in existing:
            return False
        for skip in range(4):
            if nodes[skip] == pc:
                continue
            face = tuple(sorted(po if n == pc else n for k, n in enumerate(nodes) if k != skip))
            xy = set(face) - {po}
            if any(xy <= set(tets[4 * st : 4 * st + 4]) for st in shell):
                continue
            if face in existing_faces:
                return False
    return True


def _ref_collapse_len_quality(grid, edges, u_idx, pc, post_min_ratio, post_max_ratio):
    from amac3d.base.kernels import edge_length_nodes_jit
    from amac3d.topology.cavity import nodes_around_node

    coords = grid.coordinates
    mm = grid.metricMesh
    po = edges[u_idx][1] if edges[u_idx][0] == pc else edges[u_idx][0]
    neighbours = nodes_around_node(grid, pc)
    old_min = float("inf")
    old_max = 0.0
    for pn in neighbours:
        if grid.dead_mask[pn] or grid.dead_mask[pc]:
            continue
        L_old = edge_length_nodes_jit(coords, mm, pc, pn)
        old_min = min(old_min, L_old)
        old_max = max(old_max, L_old)
    new_min = float("inf")
    new_max = 0.0
    for pn in neighbours:
        if pn == po:
            continue
        if grid.dead_mask[pn] or grid.dead_mask[po]:
            return 0
        L = edge_length_nodes_jit(coords, mm, po, pn)
        new_min = min(new_min, L)
        new_max = max(new_max, L)
        if L < post_min_ratio or L > post_max_ratio:
            if new_min < old_min or new_max > old_max:
                return 0
    if new_min < post_min_ratio or new_max > post_max_ratio:
        if new_min < old_min or new_max > old_max:
            return 0
    return 1


def _ref_collapse_tet_quality_local(grid, pc, po, ball_pc, shell, q_r, q_a):
    from amac3d.base.adjacency import pack_face
    from amac3d.base.kernels import tet_volume_quality_jit
    from amac3d.numerics.metric import check_loseille_lohner_gate, face_quality

    no_xyz = np.zeros(6, dtype=np.float64)
    coords = grid.coordinates
    tets = grid.tetrahedra
    mm = grid.metricMesh
    tets_of_interest = [t for t in ball_pc if t not in shell]
    old_worst = float("inf")
    for tet_idx in tets_of_interest:
        tet_nodes = list(tets[tet_idx * 4 : tet_idx * 4 + 4])
        if tet_nodes[0] == -1:
            continue
        if any(grid.dead_mask[n] for n in tet_nodes):
            continue
        old_worst = min(
            old_worst,
            tet_volume_quality_jit(
                coords,
                mm,
                int(tet_nodes[0]),
                int(tet_nodes[1]),
                int(tet_nodes[2]),
                int(tet_nodes[3]),
                -2,
                no_xyz,
                no_xyz,
                False,
            )[1],
        )
    face_set = set()
    tet_qualities = []
    face_qualities = []
    for tet_idx in tets_of_interest:
        tet_nodes = list(tets[tet_idx * 4 : tet_idx * 4 + 4])
        new_nodes = [po if n == pc else n for n in tet_nodes]
        for n in new_nodes:
            if grid.dead_mask[n]:
                return 0
        sv, q = tet_volume_quality_jit(
            coords,
            mm,
            int(new_nodes[0]),
            int(new_nodes[1]),
            int(new_nodes[2]),
            int(new_nodes[3]),
            -2,
            no_xyz,
            no_xyz,
            False,
        )
        if sv < 1e-12:
            return 0
        tet_qualities.append(q)
        if q < old_worst / q_r or q < q_a:
            return 0
        faces = [
            tuple(sorted([new_nodes[0], new_nodes[1], new_nodes[2]])),
            tuple(sorted([new_nodes[0], new_nodes[1], new_nodes[3]])),
            tuple(sorted([new_nodes[0], new_nodes[2], new_nodes[3]])),
            tuple(sorted([new_nodes[1], new_nodes[2], new_nodes[3]])),
        ]
        for face in faces:
            if pack_face(face[0], face[1], face[2]) not in grid.faceSurfMap:
                continue
            if face in face_set:
                continue
            face_set.add(face)
            fn = list(face)
            fm = [mm[n * 6 : n * 6 + 6] for n in fn]
            if any(grid.dead_mask[n] for n in fn):
                return 0
            fp = [coords[n * 3 : n * 3 + 3] for n in fn]
            face_qualities.append(face_quality(fp[0], fp[1], fp[2], fm))
    if face_qualities and min(face_qualities) < 1e-8:
        return 0
    new_worst = min(tet_qualities) if tet_qualities else 0.0
    if not check_loseille_lohner_gate(old_worst, new_worst, q_r, q_a):
        return 0
    return 1


class TestCollapseGateKernels(unittest.TestCase):
    """Collapse gate kernels equal the pre-port Python gates on every
    candidate pair of the initial and post-collapse states of the default run of cases/cross."""

    @classmethod
    def setUpClass(cls):
        from amac3d.mesh.grid import Grid
        from amac3d.operators.collapse import collapse_pass

        bg = Grid.from_mesh(
            GEO_PATH,
            CUBE_PATH,
            metric_path=CROSS_METRIC,
        )
        cls.g = Grid.from_mesh(GEO_PATH, CUBE_PATH, metric_function=bg.metric)
        cls.snapshots = []
        for sweep in range(4):
            cls.snapshots.append(cls._snapshot(cls.g))
            if sweep < 3:
                collapse_pass(cls.g, q_r=2.0, q_a=1e-3)

    @staticmethod
    def _snapshot(g):
        import copy

        h = copy.copy(g)
        h.coordinates = g.coordinates.copy()
        h.tetrahedra = g.tetrahedra.copy()
        h.metricMesh = g.metricMesh.copy()
        h.dead_mask = g.dead_mask.copy()
        h.ballOfNode = {k: list(v) for k, v in g.ballOfNode.items()}
        return h

    def _pairs(self, h):
        from amac3d.topology.cavity import collect_edges, shell_of_edge

        n_points = len(h.coordinates) // 3
        edges = collect_edges(h)
        for u_idx, (p1, p2) in enumerate(edges):
            if p1 >= n_points or p2 >= n_points:
                continue
            if h.dead_mask[p1] or h.dead_mask[p2]:
                continue
            for pc, po in ((p1, p2), (p2, p1)):
                try:
                    shell = shell_of_edge(h, pc, po)
                except ValueError:
                    continue
                yield edges, u_idx, pc, po, shell

    def test_edge_length_matches_wrapper(self):
        from amac3d.base.kernels import edge_length_nodes_jit
        from amac3d.numerics.metric import length_in_metric

        h = self.snapshots[0]
        self.assertEqual(h.coordinates.dtype, np.float64)
        self.assertEqual(h.metricMesh.dtype, np.float64)
        n = 0
        for edges, u_idx, pc, po, shell in self._pairs(h):
            p1, p2 = edges[u_idx]
            a = edge_length_nodes_jit(h.coordinates, h.metricMesh, p1, p2)
            b = length_in_metric(
                h.metricMesh[6 * p1 : 6 * p1 + 6],
                h.metricMesh[6 * p2 : 6 * p2 + 6],
                h.coordinates[3 * p1 : 3 * p1 + 3],
                h.coordinates[3 * p2 : 3 * p2 + 3],
            )
            self.assertTrue(_same_float(a, b))
            n += 1
        self.assertGreater(n, 1000)

    def test_gates_match_python(self):
        from amac3d.operators.collapse import (
            _collapse_tet_quality_local,
            check_duplicate_cell,
            collapse_len_quality,
        )

        seen = {"dup": set(), "len": set(), "tet": set()}
        total = 0
        for si, h in enumerate(self.snapshots):
            stride = 1 if si == 0 else 3
            for k, (edges, u_idx, pc, po, shell) in enumerate(self._pairs(h)):
                if k % stride:
                    continue
                total += 1
                ref = _ref_check_duplicate_cell(h, pc, po, shell)
                self.assertIs(check_duplicate_cell(h, pc, po, shell), ref)
                seen["dup"].add(ref)
                for lo, hi in ((1e-3, 4.0), (0.5, 1.5)):
                    ref = _ref_collapse_len_quality(h, edges, u_idx, pc, lo, hi)
                    got = collapse_len_quality(h, edges, u_idx, pc, lo, hi)
                    self.assertEqual(got, ref)
                    seen["len"].add(ref)
                ball_pc = h.ball_of(pc)
                for q_r in (1.0, 2.0):
                    ref = _ref_collapse_tet_quality_local(h, pc, po, ball_pc, shell, q_r, 1e-3)
                    got = _collapse_tet_quality_local(h, pc, po, ball_pc, shell, q_r, 1e-3)
                    self.assertEqual(got, ref)
                    seen["tet"].add(ref)
        self.assertGreater(total, 5000)
        for key in seen:
            self.assertEqual(seen[key], {0, 1}, key)

    def test_dead_neighbours(self):
        from amac3d.operators.collapse import _collapse_tet_quality_local, collapse_len_quality

        h = self._snapshot(self.snapshots[0])
        n = 0
        for edges, u_idx, pc, po, shell in self._pairs(h):
            n += 1
            if n % 20:
                continue
            ball_pc = h.ball_of(pc)
            for victim in (po, int(h.tetrahedra[4 * ball_pc[0]])):
                h.dead_mask[victim] = True
                self.assertEqual(
                    collapse_len_quality(h, edges, u_idx, pc, 1e-3, 4.0),
                    _ref_collapse_len_quality(h, edges, u_idx, pc, 1e-3, 4.0),
                )
                self.assertEqual(
                    _collapse_tet_quality_local(h, pc, po, ball_pc, shell, 1.0, 1e-3),
                    _ref_collapse_tet_quality_local(h, pc, po, ball_pc, shell, 1.0, 1e-3),
                )
                h.dead_mask[victim] = False
        self.assertGreater(n, 1000)


if __name__ == "__main__":
    unittest.main()

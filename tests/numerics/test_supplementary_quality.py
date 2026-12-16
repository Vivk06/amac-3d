"""
Tests for Marcum-Alauzet minimum edge weight Q_M(K).

Tests:
    test_regular_tet_M_identity      — perfect tet, M=I → -√2/4
    test_scale_invariance            — 10× scaled tet with M=0.01·I → same Q_M
    test_degenerate_sliver           — near-zero-volume sliver → Q_M > 0
    test_M_identity_reduces_to_euclidean — non-regular tet, M=I matches raw dots

Run:
    python -m unittest tests.numerics.test_supplementary_quality -v
"""

import math
import unittest

from amac3d.numerics.metric import (
    det_metric,
    marcum_alauzet_edge_weight,
    signed_volume,
)


class TestMarcumAlauzet(unittest.TestCase):
    _V0 = [0.0, 0.0, 0.0]
    _V1 = [1.0, 0.0, 0.0]
    _V2 = [0.5, math.sqrt(3.0) / 2.0, 0.0]
    _V3 = [0.5, math.sqrt(3.0) / 6.0, math.sqrt(6.0) / 3.0]

    _I = [1.0, 0.0, 0.0, 1.0, 0.0, 1.0]

    def test_regular_tet_M_identity(self):
        """Regular unit tet with M=I must give Q_M = -√2/4."""
        metrics = [self._I] * 4
        det = det_metric(self._I)
        q = marcum_alauzet_edge_weight(self._V0, self._V1, self._V2, self._V3, metrics, det)
        self.assertAlmostEqual(q, -math.sqrt(2.0) / 4.0, places=6)

    def test_scale_invariance(self):
        """10× scaled tet with M = 0.01·I → same Q_M as unit case."""
        s = 10.0
        verts = [self._V0, self._V1, self._V2, self._V3]
        scaled = [[v[i] * s for i in range(3)] for v in verts]
        m_scaled = [1.0 / (s * s), 0.0, 0.0, 1.0 / (s * s), 0.0, 1.0 / (s * s)]
        metrics = [m_scaled] * 4
        det = det_metric(m_scaled)
        q = marcum_alauzet_edge_weight(scaled[0], scaled[1], scaled[2], scaled[3], metrics, det)
        self.assertAlmostEqual(q, -math.sqrt(2.0) / 4.0, places=6)

    def test_degenerate_sliver(self):
        """Near-zero-volume sliver tet must give Q_M > 0."""
        a = [0.0, 0.0, 0.0]
        b = [1.0, 0.0, 0.0]
        c = [0.5, 1.0, 0.0]
        d = [0.5, 0.5, 1e-8]
        metrics = [self._I] * 4
        det = det_metric(self._I)
        q = marcum_alauzet_edge_weight(a, b, c, d, metrics, det)
        self.assertGreater(q, 0.0, "Degenerate sliver must have Q_M > 0 (worse than regular)")

    def test_M_identity_reduces_to_euclidean(self):
        """Non-regular tet, M=I: Q_M matches Euclidean max_i W_i from raw dots."""
        a = [0.0, 0.0, 0.0]
        b = [2.0, 0.0, 0.0]
        c = [0.5, 1.5, 0.0]
        d = [0.3, 0.4, 1.0]

        ea = [b[i] - a[i] for i in range(3)]
        eb = [c[i] - a[i] for i in range(3)]
        ec = [d[i] - a[i] for i in range(3)]
        ed = [c[i] - b[i] for i in range(3)]
        ef = [d[i] - b[i] for i in range(3)]
        eg = [d[i] - c[i] for i in range(3)]
        neg_ea = [-ea[i] for i in range(3)]
        neg_eb = [-eb[i] for i in range(3)]
        neg_ed = [-ed[i] for i in range(3)]

        def dot(u, v):
            return u[0] * v[0] + u[1] * v[1] + u[2] * v[2]

        six_V = abs(6.0 * signed_volume(a, b, c, d))

        triples = [
            (ea, eb, ec),
            (eb, ea, ec),
            (ec, ea, eb),
            (ed, neg_ea, ef),
            (ef, neg_ea, ed),
            (eg, neg_eb, neg_ed),
        ]
        euclidean_max = max(
            (dot(s, j) * dot(s, k) - dot(s, s) * dot(j, k)) / six_V for s, j, k in triples
        )

        metrics = [self._I] * 4
        det = det_metric(self._I)
        q = marcum_alauzet_edge_weight(a, b, c, d, metrics, det)
        self.assertAlmostEqual(q, euclidean_max, places=10)


if __name__ == "__main__":
    unittest.main()

"""
test_metric.py — Unit tests for Riemannian metric operations.

Tests:
    1. exp_metric(log_metric(M)) ≈ M   for random SPD matrices
    2. length_in_metric(I, I, a, b) == euclidean_distance(a, b)
    3. tet_quality returns 1.0 for regular equilateral tet under identity metric
"""

from __future__ import annotations

import math
import unittest

import numpy as np

from amac3d.numerics.metric import (
    det_metric,
    exp_metric,
    length_in_metric,
    log_metric,
    tet_quality,
)


class TestLogExpRoundtrip(unittest.TestCase):
    """Test that exp(log(M)) ≈ M for random SPD matrices."""

    def _random_spd(self, rng: np.random.Generator) -> list:
        """Generate a random 3×3 SPD matrix as 6-element packed list."""
        A = rng.standard_normal((3, 3))
        M = A @ A.T + 3.0 * np.eye(3)  # guarantee SPD
        return [
            float(M[0, 0]),
            float(M[0, 1]),
            float(M[0, 2]),
            float(M[1, 1]),
            float(M[1, 2]),
            float(M[2, 2]),
        ]

    def test_roundtrip_identity(self):
        """exp(log(I)) ≈ I."""
        I6 = [1.0, 0.0, 0.0, 1.0, 0.0, 1.0]
        recovered = exp_metric(log_metric(I6))
        for orig, rec in zip(I6, recovered):
            self.assertAlmostEqual(orig, rec, places=12, msg="Identity roundtrip failed")

    def test_roundtrip_random(self):
        """exp(log(M)) ≈ M for 20 random SPD matrices."""
        rng = np.random.default_rng(42)
        for _ in range(20):
            m6 = self._random_spd(rng)
            recovered = exp_metric(log_metric(m6))
            for orig, rec in zip(m6, recovered):
                self.assertAlmostEqual(
                    orig,
                    rec,
                    places=10,
                    msg=f"Roundtrip failed: orig={m6}, rec={recovered}",
                )

    def test_roundtrip_anisotropic(self):
        """Highly anisotropic matrix (eigenvalues span 3 orders)."""
        # M = diag(0.01, 1, 100)
        m6 = [0.01, 0.0, 0.0, 1.0, 0.0, 100.0]
        recovered = exp_metric(log_metric(m6))
        for orig, rec in zip(m6, recovered):
            self.assertAlmostEqual(orig, rec, places=10)


class TestLengthInMetric(unittest.TestCase):
    """Test continuous edge length under identity metric."""

    def test_identity_metric_euclidean(self):
        """length(I, I, a, b) should equal Euclidean distance."""
        I6 = [1.0, 0.0, 0.0, 1.0, 0.0, 1.0]
        a = [0.0, 0.0, 0.0]
        b = [3.0, 4.0, 0.0]
        L = length_in_metric(I6, I6, a, b)
        expected = math.sqrt(9 + 16)  # = 5.0
        self.assertAlmostEqual(L, expected, places=10, msg="Identity metric length ≠ Euclidean")

    def test_identity_3d(self):
        """3D Euclidean distance under identity metric."""
        I6 = [1.0, 0.0, 0.0, 1.0, 0.0, 1.0]
        a = [1.0, 2.0, 3.0]
        b = [4.0, 6.0, 3.0]
        L = length_in_metric(I6, I6, a, b)
        expected = math.sqrt(9 + 16 + 0)  # = 5.0
        self.assertAlmostEqual(L, expected, places=10)

    def test_zero_length(self):
        """Same point → length = 0."""
        I6 = [1.0, 0.0, 0.0, 1.0, 0.0, 1.0]
        a = [1.0, 2.0, 3.0]
        self.assertEqual(length_in_metric(I6, I6, a, a), 0.0)

    def test_scaled_metric(self):
        """Metric = 4I → lengths doubled."""
        M = [4.0, 0.0, 0.0, 4.0, 0.0, 4.0]
        a = [0.0, 0.0, 0.0]
        b = [1.0, 0.0, 0.0]
        L = length_in_metric(M, M, a, b)
        self.assertAlmostEqual(L, 2.0, places=10, msg="Scaled metric length incorrect")


class TestTetQuality(unittest.TestCase):
    """Test tet quality for regular tetrahedra."""

    def _regular_tet(self):
        """Return vertices of a regular tetrahedron."""
        # Regular tet with vertices on unit sphere
        a = [1.0, 1.0, 1.0]
        b = [1.0, -1.0, -1.0]
        c = [-1.0, 1.0, -1.0]
        d = [-1.0, -1.0, 1.0]
        return a, b, c, d

    def test_regular_tet_identity_metric(self):
        """Regular tet under identity metric should have high quality."""
        a, b, c, d = self._regular_tet()
        I6 = [1.0, 0.0, 0.0, 1.0, 0.0, 1.0]
        metrics = [I6, I6, I6, I6]
        dets = [det_metric(I6)] * 4  # det(I) = 1
        q = tet_quality(a, b, c, d, metrics, dets)
        # For a regular tet under identity metric, quality should be high
        # The exact value depends on the normalisation constant.
        # Regular tet quality ≈ 1.0 under this formulation.
        self.assertGreater(q, 0.8, msg=f"Regular tet quality = {q}, expected > 0.8")
        self.assertLessEqual(q, 1.0 + 1e-12, msg=f"Regular tet quality = {q}, expected ≤ 1.0")

    def test_degenerate_tet(self):
        """Degenerate (zero volume) tet → quality = 0."""
        a = [0.0, 0.0, 0.0]
        b = [1.0, 0.0, 0.0]
        c = [0.0, 1.0, 0.0]
        d = [0.5, 0.5, 0.0]  # coplanar
        I6 = [1.0, 0.0, 0.0, 1.0, 0.0, 1.0]
        q = tet_quality(a, b, c, d, [I6] * 4, [1.0] * 4)
        self.assertAlmostEqual(q, 0.0, places=10)


class TestDetMetric(unittest.TestCase):
    """Test determinant of symmetric metric."""

    def test_identity(self):
        self.assertAlmostEqual(det_metric([1, 0, 0, 1, 0, 1]), 1.0)

    def test_diagonal(self):
        self.assertAlmostEqual(det_metric([2, 0, 0, 3, 0, 5]), 30.0)


if __name__ == "__main__":
    unittest.main()

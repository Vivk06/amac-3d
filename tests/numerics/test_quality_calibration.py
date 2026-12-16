"""
Pins the numeric scale facts cited by quality_bounds_research.md §4.
If these change, the research document's thresholds must be re-derived.

Tests:
    test_tet_quality_perfect_scale   — regular unit tet, M=I: 1.0
    test_face_quality_perfect_scale  — equilateral unit triangle, M=I: 1.0
    test_quality_scale_invariance    — scaled tet with M=h⁻²·I scores identically

Run:
    python -m unittest tests.numerics.test_quality_calibration -v
"""

import math
import unittest

from amac3d.numerics.metric import det_metric, face_quality, tet_quality


class TestQualityCalibration(unittest.TestCase):
    """Read-only scale-pinning tests for quality_bounds_research.md §4."""

    # ── Regular unit tetrahedron vertices ──────────────────────────
    # Standard regular tet with unit edge length, centred for clarity.
    # Vertices of a regular tetrahedron with edge length 1:
    #   v0 = (0, 0, 0)
    #   v1 = (1, 0, 0)
    #   v2 = (0.5, sqrt(3)/2, 0)
    #   v3 = (0.5, sqrt(3)/6, sqrt(6)/3)

    _V0 = [0.0, 0.0, 0.0]
    _V1 = [1.0, 0.0, 0.0]
    _V2 = [0.5, math.sqrt(3.0) / 2.0, 0.0]
    _V3 = [0.5, math.sqrt(3.0) / 6.0, math.sqrt(6.0) / 3.0]

    # Identity metric (6-component upper-triangular: M11,M12,M13,M22,M23,M33)
    _I = [1.0, 0.0, 0.0, 1.0, 0.0, 1.0]

    def test_tet_quality_perfect_scale(self):
        """Regular unit tet with M=I must score 1.0."""
        metrics = [self._I, self._I, self._I, self._I]
        dets = [det_metric(m) for m in metrics]
        q = tet_quality(self._V0, self._V1, self._V2, self._V3, metrics, dets)
        self.assertAlmostEqual(q, 1.0, places=10, msg="Perfect metric-unit tet must score 1.0")

    def test_face_quality_perfect_scale(self):
        """Equilateral unit triangle with M=I must score 1.0."""
        metrics = [self._I, self._I, self._I]
        q = face_quality(self._V0, self._V1, self._V2, metrics)
        self.assertAlmostEqual(
            q,
            1.0,
            places=9,
            msg="Perfect metric-unit triangle must score 1.0"
            " (face_quality normalisation matches Alauzet)",
        )

    def test_quality_scale_invariance(self):
        """
        Metric-invariance: scaling all coordinates by h with M = h⁻²·I
        must produce the same quality as the unit case.

        This is the property the α-bound in Def. 3.1.3 relies on — the
        quality function is evaluated in Riemannian metric space, so
        physical scale cancels out.
        """
        base_metrics = [self._I, self._I, self._I, self._I]
        base_dets = [det_metric(m) for m in base_metrics]
        q_base = tet_quality(self._V0, self._V1, self._V2, self._V3, base_metrics, base_dets)

        for h in [0.1, 10.0, 0.001, 100.0]:
            # Scale coordinates by h
            scaled = []
            for v in [self._V0, self._V1, self._V2, self._V3]:
                scaled.append([c * h for c in v])

            # Metric = h⁻²·I  (so that ℓ_M = h⁻¹ · ℓ_phys · h = ℓ_phys unchanged
            # in metric space — actually ℓ_M = sqrt(e^T · M · e) where e is scaled
            # by h and M by h⁻², giving ℓ_M = sqrt(h² · h⁻² · e₀^T · e₀) = ℓ₀_M)
            h_inv_sq = 1.0 / (h * h)
            M_scaled = [h_inv_sq, 0.0, 0.0, h_inv_sq, 0.0, h_inv_sq]
            metrics = [M_scaled, M_scaled, M_scaled, M_scaled]
            dets = [det_metric(m) for m in metrics]

            q_scaled = tet_quality(scaled[0], scaled[1], scaled[2], scaled[3], metrics, dets)
            self.assertAlmostEqual(
                q_scaled,
                q_base,
                places=9,
                msg=f"Quality must be scale-invariant (h={h}): got {q_scaled}, expected {q_base}",
            )


if __name__ == "__main__":
    unittest.main()

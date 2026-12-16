"""
test_quality.py — Unit tests for signed volume and quality checks.

Tests:
    1. signed_volume returns negative for inverted tet
    2. signed_volume returns positive for correctly oriented tet
    3. signed_volume is zero for degenerate (coplanar) tet
    4. volume_abs is always ≥ 0
    5. Barycentric coordinates sum to 1.0 for interior point
"""

from __future__ import annotations

import unittest

from amac3d.numerics.metric import (
    area_of_triangle,
    bary_coords_tet,
    signed_volume,
    volume_abs,
)


class TestSignedVolume(unittest.TestCase):
    """Test signed volume preserves orientation."""

    def _ccw_tet(self):
        """Return a correctly oriented (positive volume) tet."""
        a = [0.0, 0.0, 0.0]
        b = [0.0, 1.0, 0.0]
        c = [1.0, 0.0, 0.0]
        d = [0.0, 0.0, 1.0]
        return a, b, c, d

    def test_positive_volume(self):
        """Correctly oriented tet should have positive signed volume."""
        a, b, c, d = self._ccw_tet()
        sv = signed_volume(a, b, c, d)
        self.assertGreater(sv, 0.0, msg=f"Expected positive signed_volume, got {sv}")

    def test_negative_volume_inverted(self):
        """Swapping two vertices should invert the sign."""
        a, b, c, d = self._ccw_tet()
        # Swap b and c to invert orientation
        sv = signed_volume(a, c, b, d)
        self.assertLess(sv, 0.0, msg=f"Expected negative signed_volume for inverted tet, got {sv}")

    def test_zero_volume_degenerate(self):
        """Coplanar points should give zero volume."""
        a = [0.0, 0.0, 0.0]
        b = [1.0, 0.0, 0.0]
        c = [0.0, 1.0, 0.0]
        d = [0.5, 0.5, 0.0]  # in the same plane
        sv = signed_volume(a, b, c, d)
        self.assertAlmostEqual(sv, 0.0, places=14, msg="Coplanar tet should have zero volume")

    def test_known_volume(self):
        """Verify the exact volume of a unit corner tet."""
        a = [0.0, 0.0, 0.0]
        b = [0.0, 1.0, 0.0]
        c = [1.0, 0.0, 0.0]
        d = [0.0, 0.0, 1.0]
        sv = signed_volume(a, b, c, d)
        # Volume of this tet = 1/6 (positive with this vertex ordering)
        self.assertAlmostEqual(sv, 1.0 / 6.0, places=14)

    def test_volume_abs_always_positive(self):
        """volume_abs should always be ≥ 0."""
        a = [0.0, 0.0, 0.0]
        b = [0.0, 1.0, 0.0]
        c = [1.0, 0.0, 0.0]
        d = [0.0, 0.0, 1.0]
        # Both orientations
        self.assertGreaterEqual(volume_abs(a, b, c, d), 0.0)
        self.assertGreaterEqual(volume_abs(a, c, b, d), 0.0)

    def test_inverted_tet_would_pass_abs_but_not_signed(self):
        """An absolute volume is always positive; signed_volume keeps the sign, so it catches the inversion."""
        a = [0.0, 0.0, 0.0]
        b = [0.0, 1.0, 0.0]
        c = [1.0, 0.0, 0.0]
        d = [0.0, 0.0, 1.0]

        # Original orientation (positive)
        sv_orig = signed_volume(a, b, c, d)
        self.assertGreater(sv_orig, 0.0)

        # Inverted orientation (swap two vertices → negative)
        sv_inv = signed_volume(a, c, b, d)
        self.assertLess(sv_inv, 0.0)

        # But abs would hide the inversion
        self.assertAlmostEqual(abs(sv_orig), abs(sv_inv))


class TestBarycentricCoordinates(unittest.TestCase):
    """Test barycentric coordinate computation."""

    def test_vertex_coords(self):
        """Barycentric coords at a vertex should be (1,0,0,0)."""
        a = [0.0, 0.0, 0.0]
        b = [1.0, 0.0, 0.0]
        c = [0.0, 1.0, 0.0]
        d = [0.0, 0.0, 1.0]

        bary = bary_coords_tet(a, b, c, d, a)
        self.assertAlmostEqual(bary[0], 1.0, places=10)
        self.assertAlmostEqual(sum(bary), 1.0, places=10)

    def test_centroid(self):
        """Centroid should have equal barycentric coordinates."""
        a = [0.0, 0.0, 0.0]
        b = [1.0, 0.0, 0.0]
        c = [0.0, 1.0, 0.0]
        d = [0.0, 0.0, 1.0]
        centroid = [(a[k] + b[k] + c[k] + d[k]) / 4.0 for k in range(3)]

        bary = bary_coords_tet(a, b, c, d, centroid)
        for i in range(4):
            self.assertAlmostEqual(bary[i], 0.25, places=10)

    def test_sum_to_one(self):
        """Barycentric coords should sum to ≈ 1.0 for interior point."""
        a = [0.0, 0.0, 0.0]
        b = [2.0, 0.0, 0.0]
        c = [0.0, 2.0, 0.0]
        d = [0.0, 0.0, 2.0]
        point = [0.5, 0.5, 0.5]

        bary = bary_coords_tet(a, b, c, d, point)
        self.assertAlmostEqual(sum(bary), 1.0, places=10)
        for v in bary:
            self.assertGreaterEqual(v, -1e-10, msg="Negative bary coord for interior point")


class TestAreaOfTriangle(unittest.TestCase):
    """Test triangle area computation."""

    def test_unit_right_triangle(self):
        a = [0.0, 0.0, 0.0]
        b = [1.0, 0.0, 0.0]
        c = [0.0, 1.0, 0.0]
        self.assertAlmostEqual(area_of_triangle(a, b, c), 0.5, places=14)

    def test_degenerate(self):
        a = [0.0, 0.0, 0.0]
        b = [1.0, 0.0, 0.0]
        c = [2.0, 0.0, 0.0]  # collinear
        self.assertAlmostEqual(area_of_triangle(a, b, c), 0.0, places=14)


if __name__ == "__main__":
    unittest.main()

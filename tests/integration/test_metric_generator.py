"""
test_metric_generator.py — Unit tests for tools.analytic_metric.

Tests:
    1. The stored metrics are linear in the scale parameter
    2. The cylinder complexity at unit scale matches the reference quadrature
    3. The cylinder fine size h1 is radial on the quarter circle
"""

from __future__ import annotations

import math
import unittest

import numpy as np

from tests.fixtures import (
    CROSS_METRIC,
    CROSS_S02_METRIC,
    CYL_S0239_METRIC,
    CYL_S0478_METRIC,
)
from tools import analytic_metric as amg


class TestMetricGenerator(unittest.TestCase):
    def test_metric_linear_in_scale(self):
        pairs = [
            (CYL_S0478_METRIC, CYL_S0239_METRIC),
            (CROSS_S02_METRIC, CROSS_METRIC),
        ]
        for double, single in pairs:
            a = amg.read_sol(double)
            b = amg.read_sol(single)
            self.assertEqual(len(a), len(b))
            for ma, mb in zip(a, b):
                for va, vb in zip(ma, mb):
                    self.assertEqual(va, 2.0 * vb)

    def test_cylinder_complexity_unit_scale(self):
        c = amg.complexity_midpoint("cylinder", 100, {"scale": 1.0})
        self.assertAlmostEqual(c / 350541.2, 1.0, delta=1e-3)

    def test_cylinder_fine_size_is_radial(self):
        """The fine size h1 acts across the quarter circle (radial), as in
        Marcum & Alauzet 2020 Fig. 17."""
        params = {**amg.METRIC_REGISTRY["cylinder"]["params"], "scale": 1.0}
        for deg in (0, 30, 60, 89):
            phi = math.radians(deg)
            c, s = math.cos(phi), math.sin(phi)
            m = amg.cylinder_metric(0.75 * c, 0.75 * s, 0.5, **params)
            mat = np.array([[m[0], m[1]], [m[1], m[3]]])
            v = np.array([c, s])
            mv = mat @ v
            self.assertLess(abs(mv[0] * v[1] - mv[1] * v[0]), 1e-9 * np.linalg.norm(mv))
            self.assertAlmostEqual(
                float(v @ mv) / float(v @ v) / float(np.linalg.eigvalsh(mat).max()), 1.0, delta=1e-9
            )


if __name__ == "__main__":
    unittest.main()

"""
Tests for the Loseille-Löhner annealed quality gating.

Tests:
    test_gate_strict_improvement  — q_r=1.0: accepts improvement, rejects decay
    test_gate_allows_decay        — q_r>1.0: accepts bounded decay
    test_gate_blocks_below_floor  — q_new < q_a always rejected
    test_gate_equality_accepted   — q_new == q_old accepted at q_r=1.0
    test_gate_floor_equality      — q_new == q_a accepted (>= not >)

Run:
    python -m unittest tests.numerics.test_annealed_gating -v
"""

import unittest

from amac3d.numerics.metric import check_loseille_lohner_gate


class TestAnnealedGating(unittest.TestCase):
    """Loseille-Löhner gate unit tests."""

    def test_gate_strict_improvement(self):
        """At q_r=1.0, q_new must be >= q_old."""
        self.assertTrue(check_loseille_lohner_gate(0.5, 0.6, 1.0, 1e-3))
        self.assertFalse(check_loseille_lohner_gate(0.5, 0.4, 1.0, 1e-3))

    def test_gate_allows_decay(self):
        """At q_r=1.05, a 5% quality decay is accepted."""
        q_old = 0.5
        q_new = q_old / 1.05  # exactly at the boundary
        self.assertTrue(check_loseille_lohner_gate(q_old, q_new, 1.05, 1e-3))
        # Just below the boundary
        self.assertFalse(check_loseille_lohner_gate(q_old, q_new - 1e-12, 1.05, 1e-3))

    def test_gate_blocks_below_floor(self):
        """q_new < q_a is always rejected regardless of q_r."""
        q_a = 0.01
        # Even with generous q_r, below floor is rejected
        self.assertFalse(check_loseille_lohner_gate(0.005, 0.005, 2.0, q_a))
        # Improvement but still below floor
        self.assertFalse(check_loseille_lohner_gate(0.001, 0.005, 1.0, q_a))

    def test_gate_equality_accepted(self):
        """q_new == q_old is accepted at q_r=1.0 (>= not >)."""
        self.assertTrue(check_loseille_lohner_gate(0.5, 0.5, 1.0, 1e-3))

    def test_gate_floor_equality(self):
        """q_new == q_a is accepted (>= on the floor, not >)."""
        q_a = 0.01
        self.assertTrue(check_loseille_lohner_gate(0.01, 0.01, 1.0, q_a))


if __name__ == "__main__":
    unittest.main()

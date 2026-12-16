"""Tests for parallel diagnostics.

Verifies bit-for-bit equivalence between the _serial and parallel paths
of compute_edge_lengths, compute_element_qualities, and count_flat_tets.
"""

import unittest

import amac3d.base.parallel as parallel
from amac3d.records.diagnostics import (
    _compute_edge_lengths_serial,
    _compute_element_qualities_serial,
    _count_flat_tets_serial,
    compute_edge_lengths,
    compute_element_qualities,
    count_flat_tets,
)
from tests.fixtures import load_test_mesh


class TestParallelEdgeLengths(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.grid = load_test_mesh()

    def _force_parallel(self):
        self._orig_small = parallel.SMALL_MESH_NODES
        parallel.SMALL_MESH_NODES = 0

    def _restore(self):
        parallel.SMALL_MESH_NODES = self._orig_small

    def test_matches_serial(self):
        serial = _compute_edge_lengths_serial(self.grid)
        self._force_parallel()
        try:
            par = compute_edge_lengths(self.grid)
        finally:
            self._restore()

        self.assertEqual(serial["count"], par["count"])
        self.assertEqual(serial["min"], par["min"])
        self.assertEqual(serial["max"], par["max"])
        self.assertEqual(serial["mean"], par["mean"])
        self.assertEqual(serial["std"], par["std"])
        self.assertEqual(serial["histogram"], par["histogram"])
        self.assertEqual(serial["fraction_short"], par["fraction_short"])
        self.assertEqual(serial["fraction_conforming"], par["fraction_conforming"])
        self.assertEqual(serial["fraction_long"], par["fraction_long"])
        self.assertEqual(serial["values"], par["values"])


class TestParallelElementQualities(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.grid = load_test_mesh()

    def _force_parallel(self):
        self._orig_small = parallel.SMALL_MESH_NODES
        parallel.SMALL_MESH_NODES = 0

    def _restore(self):
        parallel.SMALL_MESH_NODES = self._orig_small

    def test_matches_serial(self):
        serial = _compute_element_qualities_serial(self.grid)
        self._force_parallel()
        try:
            par = compute_element_qualities(self.grid)
        finally:
            self._restore()

        self.assertEqual(serial["count"], par["count"])
        self.assertEqual(serial["min"], par["min"])
        self.assertEqual(serial["max"], par["max"])
        self.assertEqual(serial["mean"], par["mean"])
        self.assertEqual(serial["std"], par["std"])
        self.assertEqual(serial["histogram"], par["histogram"])
        self.assertEqual(serial["fraction_below_0001"], par["fraction_below_0001"])
        self.assertEqual(serial["fraction_above_05"], par["fraction_above_05"])
        self.assertEqual(serial["marcum_alauzet_max"], par["marcum_alauzet_max"])
        self.assertEqual(serial["marcum_alauzet_mean"], par["marcum_alauzet_mean"])
        self.assertEqual(serial["values"], par["values"])


class TestParallelFlatTets(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.grid = load_test_mesh()

    def _force_parallel(self):
        self._orig_small = parallel.SMALL_MESH_NODES
        parallel.SMALL_MESH_NODES = 0

    def _restore(self):
        parallel.SMALL_MESH_NODES = self._orig_small

    def test_matches_serial(self):
        serial = _count_flat_tets_serial(self.grid)
        self._force_parallel()
        try:
            par = count_flat_tets(self.grid)
        finally:
            self._restore()

        self.assertEqual(serial, par)


if __name__ == "__main__":
    unittest.main()

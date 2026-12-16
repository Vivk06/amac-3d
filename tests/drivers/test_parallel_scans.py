"""Tests for parallel candidate scans in split_pass and collapse_pass.

Verifies:
  1. Incidence-map equivalence vs edges_around_node.
  2. End-to-end split_pass / collapse_pass count equivalence.
  3. Split, collapse and smooth run with no worker pool.
"""

import copy
import unittest

import amac3d.base.parallel as parallel
from amac3d.operators.collapse import (
    _build_edges_by_node,
    _collapse_pass_serial,
    collapse_pass,
)
from amac3d.operators.split import _split_pass_serial, split_pass
from amac3d.topology.cavity import collect_edges, edges_around_node
from tests.fixtures import load_test_mesh


class TestIncidenceMap(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.grid = load_test_mesh()

    def test_incidence_map_matches_edges_around_node(self):
        """For every node, the incidence map matches edges_around_node."""
        edges = collect_edges(self.grid)
        edges_by_node = _build_edges_by_node(edges)
        n_points = len(self.grid.coordinates) // 3

        checked = 0
        for node in range(n_points):
            serial_result = edges_around_node(edges, node)
            map_result = edges_by_node.get(node, [])
            self.assertEqual(serial_result, map_result, f"mismatch for node {node}")
            if serial_result:
                checked += 1

        self.assertGreater(checked, 0, "no nodes had incident edges")


class TestEndToEndPassEquivalence(unittest.TestCase):
    def test_split_pass_count_matches(self):
        grid_serial = load_test_mesh()
        grid_parallel = copy.deepcopy(grid_serial)

        serial_count = _split_pass_serial(grid_serial)

        orig_small = parallel.SMALL_MESH_NODES
        parallel.SMALL_MESH_NODES = 0
        try:
            par_count = split_pass(grid_parallel)
        finally:
            parallel.SMALL_MESH_NODES = orig_small

        self.assertEqual(
            serial_count,
            par_count,
            f"split counts differ: serial={serial_count}, parallel={par_count}",
        )

    def test_collapse_pass_count_matches(self):
        grid_serial = load_test_mesh()
        grid_parallel = copy.deepcopy(grid_serial)

        serial_count = _collapse_pass_serial(grid_serial)

        orig_small = parallel.SMALL_MESH_NODES
        parallel.SMALL_MESH_NODES = 0
        try:
            par_count = collapse_pass(grid_parallel)
        finally:
            parallel.SMALL_MESH_NODES = orig_small

        self.assertEqual(
            serial_count,
            par_count,
            f"collapse counts differ: serial={serial_count}, parallel={par_count}",
        )

    def test_collapse_pass_threshold_0_6_count_matches(self):
        """Phase C1b hysteresis path: collapse_threshold=0.6."""
        grid_serial = load_test_mesh()
        grid_parallel = copy.deepcopy(grid_serial)

        serial_count = _collapse_pass_serial(grid_serial, collapse_threshold=0.6)

        orig_small = parallel.SMALL_MESH_NODES
        parallel.SMALL_MESH_NODES = 0
        try:
            par_count = collapse_pass(grid_parallel, collapse_threshold=0.6)
        finally:
            parallel.SMALL_MESH_NODES = orig_small

        self.assertEqual(
            serial_count,
            par_count,
            f"collapse counts (thr=0.6) differ: serial={serial_count}, parallel={par_count}",
        )


class TestNoWorkerPool(unittest.TestCase):
    def test_passes_run_without_worker_pool(self):
        """Split, collapse and smooth run with no worker pool."""
        self.assertFalse(hasattr(parallel, "_get_ctx"))
        from amac3d.operators.smooth import smooth_pass

        grid = load_test_mesh()
        split_pass(copy.deepcopy(grid))
        collapse_pass(copy.deepcopy(grid))
        smooth_pass(copy.deepcopy(grid))


if __name__ == "__main__":
    unittest.main()

"""Equivalence test: check_duplicate_cell vs check_link_condition.

Gate: both must agree on >= 5,000 real cavities
harvested from a collapse pass on the test mesh.
"""

import unittest

from amac3d.mesh.grid import Grid
from amac3d.numerics.metric import length_in_metric
from amac3d.operators.collapse import (
    COLLAPSE_THRESHOLD,
    _normalise_collapse_direction,
    check_duplicate_cell,
    check_link_condition,
)
from amac3d.topology.cavity import collect_edges, shell_of_edge
from tests.fixtures import CROSS_HMAX0125_METRIC, CUBE_PATH, GEO_PATH


class TestDuplicateCellCondition(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.grid = Grid.from_mesh(
            GEO_PATH,
            CUBE_PATH,
            metric_path=CROSS_HMAX0125_METRIC,
        )

    def test_equivalence_on_real_cavities(self):
        grid = self.grid
        coords = grid.coordinates
        mm = grid.metricMesh
        n_points = len(coords) // 3
        edges = collect_edges(grid)

        tested = 0
        disagree = 0

        for ei, (p1, p2) in enumerate(edges):
            if p1 >= n_points or p2 >= n_points:
                continue
            if grid.dead_mask[p1] or grid.dead_mask[p2]:
                continue
            m1 = mm[6 * p1 : 6 * p1 + 6]
            m2 = mm[6 * p2 : 6 * p2 + 6]
            if len(m1) == 0 or len(m2) == 0 or m1[0] == -1 or m2[0] == -1:
                continue

            s = coords[3 * p1 : 3 * p1 + 3]
            e = coords[3 * p2 : 3 * p2 + 3]
            L = length_in_metric(m1, m2, s, e)
            if L >= COLLAPSE_THRESHOLD * 3.0:
                continue

            direction = _normalise_collapse_direction(grid, p1, p2)
            if direction is None:
                continue
            pc, po = direction

            try:
                shell = shell_of_edge(grid, pc, po)
            except ValueError:
                continue

            link_ok = check_link_condition(grid, pc, po, shell)
            dup_ok = check_duplicate_cell(grid, pc, po, shell)
            tested += 1

            if link_ok != dup_ok:
                disagree += 1

        self.assertGreaterEqual(tested, 5000, f"Only tested {tested} cavities, need >= 5000")
        self.assertEqual(
            disagree,
            0,
            f"{disagree}/{tested} disagreements between "
            f"check_link_condition and check_duplicate_cell",
        )


if __name__ == "__main__":
    unittest.main()

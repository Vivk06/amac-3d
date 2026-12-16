"""
test_end_to_end.py — Short-edge acceptance runs from the clean input mesh.

Each test adapts the bundled cube input for four iterations in a temporary directory and
checks the final share of short edges (fraction_short): at most 0.20 for the adjoint metric
and at most 0.30 for the July 2026 cylinder metric. The runs take hours, so both tests are
skipped unconditionally.
"""

from __future__ import annotations

import json
import os
import tempfile
import unittest

from amac3d.mesh.grid import Grid
from tests.fixtures import CUBE_PATH, CYLINDER_METRIC, GEO_PATH, METRIC_PATH

INPUT_MESH = CUBE_PATH

# config -> metric file
CONFIGS = {
    "Default": (METRIC_PATH,),
    "Cylinder": (CYLINDER_METRIC,),
}


# ── Acceptance tests ────────────────────────────────────────────────
#
# Full 4-iteration adaptation runs from the clean input mesh (~2 h for the
# config case, ~7 h for the cylinder case, single-threaded).  Skipped by
# default; remove the @unittest.skip decorator to execute an acceptance run:
#
#     python -m unittest tests.integration.test_end_to_end


class TestAcceptance(unittest.TestCase):
    """Short-edge acceptance: final fraction_short targets."""

    @staticmethod
    def _final_fraction_short(metric_path, iterations=4):
        from amac3d.drivers.adapt import adapt

        bg = Grid.from_mesh(GEO_PATH, INPUT_MESH, metric_path=metric_path)
        grid = Grid.from_mesh(GEO_PATH, INPUT_MESH, metric_function=bg.metric)
        with tempfile.TemporaryDirectory() as tmp:
            adapt(grid, iterations, output_dir=tmp, enable_swap=True, bridge_format="msh")
            with open(os.path.join(tmp, "adaptation_history.json")) as f:
                history = json.load(f)
        return history[-1]["edge_length_stats"]["fraction_short"]

    @unittest.skip(
        "slow: full 4-iteration adaptation (~2 h) — remove decorator for acceptance runs"
    )
    def test_acceptance_config(self):
        frac = self._final_fraction_short(CONFIGS["Default"][0])
        self.assertLessEqual(frac, 0.20, f"config final fraction_short {frac:.4f} > 0.20")

    @unittest.skip(
        "slow: full 4-iteration adaptation (~7 h) — remove decorator for acceptance runs"
    )
    def test_acceptance_cylinder(self):
        frac = self._final_fraction_short(CONFIGS["Cylinder"][0])
        self.assertLessEqual(frac, 0.30, f"cylinder final fraction_short {frac:.4f} > 0.30")


if __name__ == "__main__":
    unittest.main()

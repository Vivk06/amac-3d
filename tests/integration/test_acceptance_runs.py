"""Opt-in acceptance runs of the public examples; each one starts adaptations.

Skipped unless AMAC_ACCEPTANCE=1. Outputs go to AMAC_ACCEPTANCE_DIR when it is set (it must
be empty or absent), else to a temporary directory that is removed afterwards:

    AMAC_ACCEPTANCE=1 AMAC_ACCEPTANCE_DIR=/tmp/amac-runs/acceptance \
        python -m unittest tests.integration.test_acceptance_runs -v

Checks: the coarse cross run (hmin0.0125, 12 iterations) meets its quality bands; the final
bridge of a 3-iteration cross run is identical at 1 and 4 threads; and the boundary nodes of a
3-iteration STEP-backed run lie on the CAD faces (needs pyEGADS).
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

from tests.fixtures import CUBE_STEP, ROOT

ENABLED = os.environ.get("AMAC_ACCEPTANCE") == "1"
CROSS = Path(ROOT) / "cases" / "cross" / "input" / "configs" / "cross.toml"

try:
    import pyEGADS  # noqa: F401

    HAS_EGADS = True
except ImportError:
    HAS_EGADS = False


def _bridges(out: Path) -> list:
    return sorted(out.glob("bridge_*.msh"), key=lambda p: int(p.stem.split("_")[-1]))


@unittest.skipUnless(ENABLED, "acceptance runs start adaptations; set AMAC_ACCEPTANCE=1")
class TestAcceptanceRuns(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        keep = os.environ.get("AMAC_ACCEPTANCE_DIR")
        if keep:
            cls._tmp = None
            cls.work = Path(keep).resolve()
            cls.work.mkdir(parents=True, exist_ok=True)
            if any(cls.work.iterdir()):
                raise RuntimeError(f"AMAC_ACCEPTANCE_DIR is not empty: {cls.work}")
        else:
            cls._tmp = tempfile.TemporaryDirectory(prefix="amac-acceptance-")
            cls.work = Path(cls._tmp.name)

    @classmethod
    def tearDownClass(cls):
        if cls._tmp is not None:
            cls._tmp.cleanup()

    def run_case(self, rid: str, iterations: int, threads: int, name: str) -> Path:
        out = self.work / name
        cmd = [sys.executable, "-m", "run", str(CROSS), rid, "--iterations", str(iterations)]
        cmd += ["--threads", str(threads), "--output", str(out)]
        with open(self.work / f"{name}.stdout.log", "w") as log:
            res = subprocess.run(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
        self.assertEqual(res.returncode, 0, f"{rid} failed; see {name}.stdout.log")
        return out

    def test_coarse_cross_quality_bands(self):
        out = self.run_case("hmin0.0125", 12, 4, "quality")
        final = json.loads((out / "adaptation_history.json").read_text())[-1]
        self.assertGreaterEqual(final["edge_length_stats"]["fraction_conforming"], 0.86)
        self.assertGreaterEqual(final["quality_stats"]["mean"], 0.52)
        self.assertEqual(final["n_flat_tets"], 0)
        self.assertEqual(final["quality_stats"]["fraction_below_0001"], 0)

    def test_thread_count_does_not_change_the_mesh(self):
        import numba

        from tools.mesh_hash import mesh_hash_msh

        if numba.config.NUMBA_NUM_THREADS < 4:
            self.skipTest("NUMBA_NUM_THREADS below 4")
        hashes = []
        for threads in (1, 4):
            out = self.run_case("default", 3, threads, f"threads{threads}")
            bridges = _bridges(out)
            self.assertTrue(bridges)
            hashes.append(mesh_hash_msh(str(bridges[-1])))
        self.assertEqual(hashes[0], hashes[1])

    @unittest.skipUnless(HAS_EGADS, "pyEGADS not importable")
    def test_step_run_boundary_on_cad(self):
        from amac3d.geometry.egads_adapter import EgadsModel, _project_point_to_face

        out = self.run_case("step", 3, 4, "step")
        bridges = _bridges(out)
        self.assertTrue(bridges)
        text = bridges[-1].read_text()
        nodes = re.search(r"\$Nodes\s+\d+\s+(.*?)\$EndNodes", text, re.S)
        elements = re.search(r"\$Elements\s+\d+\s+(.*?)\$EndElements", text, re.S)
        coords = {}
        for line in nodes[1].splitlines():
            fields = line.split()
            if len(fields) == 4:
                coords[int(fields[0])] = np.array([float(v) for v in fields[1:]])
        # Boundary nodes are the vertices of the surface triangles (element type 2).
        ids = set()
        for line in elements[1].splitlines():
            fields = line.split()
            if len(fields) > 3 and fields[1] == "2":
                ids.update(int(v) for v in fields[3 + int(fields[2]) :])
        boundary = [coords[i] for i in sorted(ids)]
        self.assertTrue(boundary)
        model = EgadsModel(CUBE_STEP)
        worst = max(min(_project_point_to_face(f, p)[1] for f in model.faces) for p in boundary)
        self.assertLessEqual(worst, 1e-6)


if __name__ == "__main__":
    unittest.main()

"""Checks of the public example workflows that start no adaptation.

They cover the inputs of the four 0.1.0 example cases (now runs of cases/cross and
cases/cylinder), the package import walk, the vol/msh/vtk round trip, the Log-Euclidean
midpoint, one pass of each operator followed by compaction, and the STEP model of the cross
case. The STEP checks skip when pyEGADS is not importable.
"""

from __future__ import annotations

import hashlib
import importlib
import pkgutil
import re
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from run import case
from tests.fixtures import CUBE_PATH, CUBE_STEP, GEO_PATH, ROOT

try:
    import pyEGADS  # noqa: F401

    HAS_EGADS = True
except ImportError:
    HAS_EGADS = False

CROSS = Path(ROOT) / "cases" / "cross" / "input" / "configs" / "cross.toml"
CYLINDER = Path(ROOT) / "cases" / "cylinder" / "input" / "configs" / "cylinder.toml"

# 0.1.0 example case -> (case file, run ID, sha256 of its 0.1.0 metric file, 0.1.0 STEP file).
LEGACY_CASES = {
    "cube_cross": (
        CROSS,
        "default",
        "71bff782e7a5b94fabc1561f4204472ff82d9f049a0e54243e9a949c42285365",
        False,
    ),
    "cube_cross_coarse": (
        CROSS,
        "hmin0.0125",
        "565fc47a635a51c694e8e8422d6baa59ba900949b67f88e3c7c7e1eb6fc36088",
        False,
    ),
    "cube_cylinder": (
        CYLINDER,
        "july2026",
        "9569670cc05b6a55e134793d3a9490b5d529cf707fcfb91cf4e432fd97a35dac",
        False,
    ),
    "cube_egads": (
        CROSS,
        "step",
        "71bff782e7a5b94fabc1561f4204472ff82d9f049a0e54243e9a949c42285365",
        True,
    ),
}
# sha256 of the 0.1.0 inputs that every example shared.
LEGACY_GEO_SHA = "41b016e70493ea07ac66884f1dbfd21c4d9e186870c130f0c3025aee4ae2e263"
LEGACY_MESH_SHA = "774c863cef26fc864d86530ef537949069396f691cca69b68c20b4079766b95b"
LEGACY_STEP_SHA = "a1da87c8fccab44e78f9f4cef3f0f644c5e35c5a8681127328560c000359012f"


def _tet_set(flat) -> list:
    return sorted(tuple(sorted(flat[i : i + 4])) for i in range(0, len(flat), 4))


def _sha256(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class TestLegacyCaseInputs(unittest.TestCase):
    def test_legacy_runs_resolve_to_their_inputs(self):
        for name, (case_file, rid, metric_sha, has_step) in LEGACY_CASES.items():
            with self.subTest(legacy=name):
                cfg, _ = case.resolve(case_file, rid)
                self.assertEqual(cfg["metric_sha256"], metric_sha)
                self.assertEqual(_sha256(cfg["metric"]), metric_sha)
                self.assertEqual(_sha256(cfg["background_mesh"]), LEGACY_MESH_SHA)
                self.assertEqual(cfg["background_mesh"], cfg["start_mesh"])
                self.assertEqual(cfg["iterations"], 20)
                self.assertTrue(cfg["engine"]["enable_swap"])
                self.assertEqual(cfg["engine"]["bridge_format"], "msh")
                self.assertEqual(cfg["engine"]["collapse_sweeps"], 30)
                if has_step:
                    self.assertEqual(_sha256(cfg["step"]), LEGACY_STEP_SHA)
                else:
                    self.assertIsNone(cfg["step"])

    def test_legacy_geometry_bytes(self):
        for name, (case_file, rid, _, _) in LEGACY_CASES.items():
            with self.subTest(legacy=name):
                cfg, _ = case.resolve(case_file, rid)
                self.assertEqual(_sha256(cfg["geometry"]), LEGACY_GEO_SHA)


class TestPackageImports(unittest.TestCase):
    def test_every_module_imports(self):
        import amac3d

        names = [m.name for m in pkgutil.walk_packages(amac3d.__path__, "amac3d.")]
        self.assertGreaterEqual(len(names), 19)
        for name in names:
            with self.subTest(module=name):
                importlib.import_module(name)


class TestFormatRoundTrip(unittest.TestCase):
    def test_vol_msh_vtk_keep_points_and_tets(self):
        from amac3d.mesh.grid import Grid
        from amac3d.mesh.mesh_io import (
            export_mesh,
            export_vol,
            import_mesh,
            validate_msh_file,
            validate_vol_file,
        )

        cfg, _ = case.resolve(CROSS, "default")
        raw = import_mesh(cfg["background_mesh"])
        n_points, n_tets = len(raw["points"]) // 3, len(raw["tetrahedra"]) // 4
        grid = Grid.from_mesh(cfg["geometry"], cfg["background_mesh"], metric_path=cfg["metric"])
        with tempfile.TemporaryDirectory() as tmp:
            vol = Path(tmp) / "roundtrip.vol"
            export_vol(grid, str(vol))
            export_mesh(grid, str(Path(tmp) / "roundtrip"), "both")
            self.assertTrue(validate_vol_file(str(vol))["valid"])
            self.assertTrue(validate_msh_file(str(Path(tmp) / "roundtrip.msh"))["valid"])
            reread = import_mesh(str(vol))
            self.assertEqual(len(reread["points"]) // 3, n_points)
            self.assertEqual(len(reread["tetrahedra"]) // 4, n_tets)
            np.testing.assert_allclose(reread["points"], raw["points"], atol=1e-10)
            self.assertEqual(_tet_set(reread["tetrahedra"]), _tet_set(raw["tetrahedra"]))

            msh = (Path(tmp) / "roundtrip.msh").read_text()
            nodes = re.search(r"\$Nodes\s+(\d+)\s+(.*?)\$EndNodes", msh, re.S)
            self.assertEqual(int(nodes[1]), n_points)
            coords = [float(v) for line in nodes[2].splitlines() for v in line.split()[1:4]]
            np.testing.assert_allclose(coords, raw["points"], atol=1e-10)

            vtk = (Path(tmp) / "roundtrip.vtk").read_text()
            pts = re.search(r"POINTS\s+(\d+)\s+\w+\s+(.*?)\s+CELLS\s", vtk, re.S)
            self.assertEqual(int(pts[1]), n_points)
            np.testing.assert_allclose(
                [float(v) for v in pts[2].split()], raw["points"], atol=1e-10
            )
            types = re.search(r"CELL_TYPES\s+\d+\s+(.*)", vtk, re.S)[1].split()
            self.assertEqual(types.count("10"), n_tets)


class TestLogEuclideanMidpoint(unittest.TestCase):
    def test_diagonal_midpoint_is_geometric_mean(self):
        from amac3d.numerics.metric import edge_metric_interpolate, length_in_metric, log_metric

        a = [1.0, 0.0, 0.0, 4.0, 0.0, 9.0]
        b = [9.0, 0.0, 0.0, 16.0, 0.0, 25.0]
        grid = SimpleNamespace(
            coordinates=[0.0, 0.0, 0.0, 1.0, 0.0, 0.0],
            metricMesh=a + b,
            metricLog=log_metric(a) + log_metric(b),
        )
        got = edge_metric_interpolate(grid, 0, 1, [0.5, 0.0, 0.0])
        np.testing.assert_allclose(got, [3.0, 0.0, 0.0, 8.0, 0.0, 15.0], atol=1e-12)
        unit = [1.0, 0.0, 0.0, 1.0, 0.0, 1.0]
        self.assertAlmostEqual(
            length_in_metric(unit, unit, [0.0, 0.0, 0.0], [1.0, 0.0, 0.0]), 1.0, places=12
        )


class TestOperatorPassesOnCrossInput(unittest.TestCase):
    def test_each_operator_keeps_the_mesh_valid(self):
        from amac3d.mesh.grid import Grid, validate_mesh
        from amac3d.numerics.metric import signed_volume
        from amac3d.operators.collapse import collapse_pass
        from amac3d.operators.smooth import smooth_pass
        from amac3d.operators.split import split_pass
        from amac3d.operators.swap import local_reconnection
        from amac3d.records.diagnostics import count_flat_tets

        cfg, _ = case.resolve(CROSS, "default")
        grid = Grid.from_mesh(cfg["geometry"], cfg["background_mesh"], metric_path=cfg["metric"])
        passes = (
            ("split", lambda: split_pass(grid)),
            ("collapse", lambda: collapse_pass(grid)),
            ("swap", lambda: local_reconnection(grid, max_passes=1, verbose=False)),
            ("smooth", lambda: smooth_pass(grid, iterations=1, verbose=False)),
        )
        for label, operation in passes:
            with self.subTest(operator=label):
                before = grid._mesh_version
                changed = operation()
                self.assertGreater(changed, 0)
                self.assertGreater(grid._mesh_version, before)
                coords = grid.coordinates
                for tet in np.asarray(grid.tetrahedra).reshape(-1, 4):
                    if tet[0] == -1:
                        continue
                    pts = [coords[3 * int(v) : 3 * int(v) + 3] for v in tet]
                    self.assertGreater(signed_volume(*pts), 1e-12)
                self.assertEqual(count_flat_tets(grid), 0)
        grid.cleanDeadElements()
        self.assertFalse(np.any(grid.dead_mask))
        self.assertEqual(len(grid.dead_mask) * 3, len(grid.coordinates))
        self.assertFalse(np.any(np.asarray(grid.tetrahedra).reshape(-1, 4)[:, 0] == -1))
        self.assertTrue(all(v == 0 for v in validate_mesh(grid).values()), validate_mesh(grid))


@unittest.skipUnless(HAS_EGADS, "pyEGADS not importable")
class TestCubeStepModel(unittest.TestCase):
    def test_six_faces_and_exact_face_projection(self):
        from amac3d.geometry.egads_adapter import EgadsModel, _project_point_to_face

        model = EgadsModel(CUBE_STEP)
        self.assertEqual(len(model.faces), 6)
        point = np.array([0.5, 0.5, 0.0])
        distances = [_project_point_to_face(face, point)[1] for face in model.faces]
        self.assertLessEqual(min(distances), 1e-8)

    def test_step_run_checks_with_egads(self):
        cfg, _ = case.resolve(CROSS, "step")
        ok, lines = case.check(cfg, force=True)
        self.assertTrue(ok, lines)
        self.assertFalse(any(line.startswith("SKIP") for line in lines), lines)

    def test_step_grid_loads_topology(self):
        from amac3d.mesh.grid import Grid

        grid = Grid.from_mesh(GEO_PATH, CUBE_PATH, egads_path=CUBE_STEP)
        self.assertIsNotNone(grid.egadsModel)
        self.assertIsNotNone(grid.topoMap)


if __name__ == "__main__":
    unittest.main()

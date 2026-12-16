"""
test_cases.py — Unit tests for the case files in cases/ and the loader in run/case.py.

Tests:
    1. Every shipped case resolves and passes check()
    2. Unknown keys and a wrong type raise CaseError, and independent errors in one file are
       all reported
    3. Precedence: command line over case over defaults over the engine default
    4. Resolution from another working directory leaves paths under the repository root
    5. Resolved values equal the case-folder paths and engine defaults
    6. Every recipe regenerates its metric file byte for byte
    7. dumps_toml and record round-trip through tomllib
"""

from __future__ import annotations

import inspect
import math
import os
import tempfile
import tomllib
import unittest
from pathlib import Path

from run import case
from run.case import ROOT, CaseError

_CASE_FILES = sorted(ROOT.glob("cases/*/input/configs/*.toml"))

_ENGINE = {
    "enable_swap": True,
    "bridge_format": "msh",
    "collapse_sweeps": 30,
    "show_collapse_rejections": False,
    "show_split_rejections": False,
}

_VALID = """\
[case]
name = "t"
log_prefix = "T"

[defaults]
geometry = "input/cube.geo"
background_mesh = "input/cube1241.vol"
start_mesh = "input/cube1241.vol"
iterations = 7
collapse_sweeps = 10
enable_swap = false

[runs.A]
description = "a"
metric = "input/m_a.sol"
collapse_sweeps = 20
recipe = { family = "cross" }

[runs.B]
description = "b"
metric = "input/m_a.sol"
recipe = { family = "cross" }
"""


class _TempFiles(unittest.TestCase):
    def setUp(self):
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        self.tmp = Path(td.name)

    def write(self, text, name="t.toml"):
        path = self.tmp / "t" / "input" / "configs" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        return path


class TestShippedCases(unittest.TestCase):
    def test_cases_resolve_and_check(self):
        self.assertTrue(_CASE_FILES)
        for path in _CASE_FILES:
            for cid in case.load(path)["runs"]:
                with self.subTest(file=path.name, case=cid):
                    cfg, _ = case.resolve(path, cid)
                    ok, lines = case.check(cfg)
                    self.assertTrue(ok, "\n".join(lines))


class TestValidation(_TempFiles):
    def assertRejects(self, text, *fragments):
        path = self.write(text)
        with self.assertRaises(CaseError) as ctx:
            case.load(path)
        joined = str(ctx.exception)
        for fragment in fragments:
            self.assertIn(fragment, joined)
        return ctx.exception

    def test_valid_file_loads(self):
        self.assertIn("A", case.load(self.write(_VALID))["runs"])

    def test_unknown_keys(self):
        self.assertRejects(_VALID.replace('log_prefix = "T"', 'log_prefix = "T"\nfoo = 1'), "foo")
        self.assertRejects(_VALID.replace("iterations = 7", "iterations = 7\nbar = 1"), "bar")
        self.assertRejects(_VALID.replace('description = "a"', 'description = "a"\nbaz = 1'), "baz")
        self.assertRejects(_VALID.replace('{ family = "cross" }', '{ family = "cross", x = 1 }', 1))

    def test_wrong_types(self):
        self.assertRejects(_VALID.replace("iterations = 7", "iterations = true"), "iterations")
        self.assertRejects(_VALID.replace("enable_swap = false", "enable_swap = 1"), "enable_swap")
        self.assertRejects(_VALID.replace("collapse_sweeps = 10", "collapse_sweeps = 1.5"))
        self.assertRejects(_VALID.replace('family = "cross" }', "family = 3 }", 1), "family")

    def test_all_errors_reported(self):
        text = _VALID.replace("iterations = 7", "iterations = 0").replace(
            'log_prefix = "T"', 'log_prefix = ""'
        )
        err = self.assertRejects(text, "iterations", "log_prefix")
        self.assertGreaterEqual(len(err.errors), 2)

    def test_missing_file_and_parse_error(self):
        with self.assertRaises(CaseError):
            case.load(self.tmp / "absent.toml")
        with self.assertRaises(CaseError):
            case.load(self.write("[case\n"))


class TestResolution(_TempFiles):
    def test_precedence(self):
        path = self.write(_VALID)
        cfg, src = case.resolve(path, "A")
        self.assertEqual(cfg["engine"]["collapse_sweeps"], 20)
        self.assertEqual(src["engine.collapse_sweeps"], "case")
        self.assertIs(cfg["engine"]["enable_swap"], False)
        self.assertEqual(src["engine.enable_swap"], "defaults")
        self.assertEqual(cfg["engine"]["bridge_format"], "msh")
        self.assertEqual(src["engine.bridge_format"], "engine")
        self.assertEqual((cfg["iterations"], src["iterations"]), (7, "defaults"))
        self.assertEqual(src["output_dir"], "runner")
        cfg, src = case.resolve(path, "A", iterations=3, output="out", threads=2)
        self.assertEqual((cfg["iterations"], src["iterations"]), (3, "cli"))
        self.assertEqual(src["output_dir"], "cli")
        self.assertEqual((cfg["threads"], src["threads"]), (2, "cli"))

    def test_unknown_case_lists_ids(self):
        with self.assertRaises(CaseError) as ctx:
            case.resolve(self.write(_VALID), "Z9")
        self.assertIn("A, B", str(ctx.exception))

    def test_other_working_directory(self):
        old = os.getcwd()
        self.addCleanup(os.chdir, old)
        os.chdir(self.tmp)
        cfg, _ = case.resolve(_CASE_FILES[0], next(iter(case.load(_CASE_FILES[0])["runs"])))
        for key in ("geometry", "background_mesh", "start_mesh", "metric", "output_dir"):
            self.assertTrue(Path(cfg[key]).is_relative_to(ROOT), key)
        cfg, _ = case.resolve(_CASE_FILES[0], cfg["case_id"], output="x")
        self.assertEqual(cfg["output_dir"], str(Path(os.getcwd()) / "x"))


class TestCaseFolders(unittest.TestCase):
    def check_case(self, name, prefix, runs):
        path = ROOT / "cases" / name / "input" / "configs" / f"{name}.toml"
        self.assertEqual(sorted(case.load(path)["runs"]), sorted(runs))
        for rid, rel in runs.items():
            with self.subTest(case=name, run=rid):
                cfg, _ = case.resolve(path, rid)
                folder = ROOT / "cases" / name
                want = {
                    "geometry": rel[0],
                    "background_mesh": rel[1],
                    "start_mesh": rel[1],
                    "metric": rel[2],
                }
                for key, value in want.items():
                    self.assertEqual(cfg[key], str(folder / value), f"{rid} {key}")
                self.assertEqual(cfg["output_dir"], str(folder / "output" / rid))
                self.assertEqual(cfg["case_name"], name)
                self.assertEqual(cfg["log_prefix"], prefix)
                self.assertEqual(cfg["export_name"], f"adapted_{rid}")
                self.assertEqual(cfg["export_format"], "vtk")
                self.assertEqual(cfg["iterations"], 20)
                step = rel[3] if len(rel) > 3 else None
                self.assertEqual(cfg["step"], None if step is None else str(folder / step))
                self.assertEqual(cfg["engine"], _ENGINE)

    def test_cross_case(self):
        geo, mesh = "input/geom/cube.geo", "input/mesh/cube1241.vol"
        self.check_case(
            "cross",
            "Cross",
            {
                "default": (geo, mesh, "input/metric/cross_1241_s0.1.sol"),
                "hmin0.0125": (geo, mesh, "input/metric/cross_1241_hmin0.0125.sol"),
                "step": (geo, mesh, "input/metric/cross_1241_s0.1.sol", "input/geom/cube.step"),
            },
        )

    def test_adjoint_case(self):
        geo, mesh = "input/geom/cube.geo", "input/mesh/netgen_prev.vol"
        self.check_case(
            "adjoint",
            "Adjoint",
            {"default": (geo, mesh, "input/metric/adj_metric_reorder.sol")},
        )

    def test_cylinder_case(self):
        geo, mesh = "input/geom/cube.geo", "input/mesh/cube1241.vol"
        self.check_case(
            "cylinder",
            "Cylinder",
            {
                "july2026": (geo, mesh, "input/metric/testMetricCylinder_1241_0.03.sol"),
                "C1": (geo, mesh, "input/metric/cyl_1241_s0.0239.sol"),
                "C2": (geo, mesh, "input/metric/cyl_1241_s0.0478.sol"),
                "C3": (geo, mesh, "input/metric/cyl_1241_s0.1195.sol"),
            },
        )

    def test_engine_keys_match_adapt(self):
        from amac3d.drivers.adapt import adapt

        params = inspect.signature(adapt).parameters
        expected = tuple(k for k in params if k not in ("grid", "iterations", "output_dir"))
        self.assertEqual(case.ENGINE_KEYS, expected)


class TestRecipes(unittest.TestCase):
    def test_recipes_reproduce_metric_files(self):
        from tools import analytic_metric as amg

        generated: dict = {}
        with tempfile.TemporaryDirectory() as tmp:
            for path in _CASE_FILES:
                for cid in case.load(path)["runs"]:
                    cfg, _ = case.resolve(path, cid)
                    recipe = cfg["recipe"]
                    if recipe is None:
                        continue
                    family = recipe["family"]
                    params = {
                        **amg.METRIC_REGISTRY[family]["params"],
                        **recipe.get("params", {}),
                    }
                    key = (cfg["background_mesh"], family, tuple(sorted(params.items())))
                    if key not in generated:
                        func = amg.METRIC_REGISTRY[family]["function"]
                        coords = amg.read_vol_coordinates(cfg["background_mesh"])
                        out = os.path.join(tmp, f"{len(generated)}.sol")
                        amg.write_sol(out, [func(x, y, z, **params) for x, y, z in coords])
                        with open(out, "rb") as f:
                            generated[key] = f.read()
                    with self.subTest(file=path.name, case=cid):
                        with open(cfg["metric"], "rb") as f:
                            self.assertEqual(generated[key], f.read())


class TestRecord(unittest.TestCase):
    def test_provenance_paths_exist(self):
        for p in (*case.PROVENANCE_PATHS, *case.HASHED_SOURCES):
            with self.subTest(path=p):
                self.assertTrue((ROOT / p).exists())
        self.assertIn("src/amac3d", case.HASHED_SOURCES)

    def test_dumps_toml_round_trip(self):
        doc = {
            "text": 'quote " backslash \\ café λ',
            "flag": True,
            "count": 3,
            "ratio": 1.5e-7,
            "names": ["a", "b c"],
            "tbl": {"x": 1, "sub": {"y": "z"}},
            "dotted.key": {"engine.enable_swap": False},
        }
        back = tomllib.loads(case.dumps_toml(doc))
        self.assertEqual(back, doc)

    def test_dumps_toml_inf_nan_and_none(self):
        back = tomllib.loads(
            case.dumps_toml({"a": math.inf, "b": -math.inf, "c": math.nan, "d": None})
        )
        self.assertEqual(back["a"], math.inf)
        self.assertEqual(back["b"], -math.inf)
        self.assertTrue(math.isnan(back["c"]))
        self.assertNotIn("d", back)

    def test_record_round_trip(self):
        cfg, sources = case.resolve(
            ROOT / "cases" / "cross" / "input" / "configs" / "cross.toml", "hmin0.0125", threads=2
        )
        rec = case.record(cfg, sources, ["x"])
        back = tomllib.loads(case.dumps_toml(rec))
        self.assertEqual(back, rec)
        self.assertEqual(back["case"]["case_id"], "hmin0.0125")
        self.assertNotIn("threads", back["case"])
        self.assertEqual(back["run"]["argv"], ["x"])
        self.assertEqual(back["inputs"]["metric"], cfg["metric_sha256"])
        self.assertEqual(back["sources"]["engine.enable_swap"], "engine")


if __name__ == "__main__":
    unittest.main()

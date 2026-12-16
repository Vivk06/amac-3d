#!/usr/bin/env python3
# tests/runner.py
"""Flag-driven test runner for AMAC.

Usage:
  python tests/runner.py --suite all
  python tests/runner.py --suite quality metric
  python tests/runner.py --mesh cases/mycase/input/mesh/mymesh.vol --geo cases/mycase/input/geom/mygeo.geo \\
                         --metric cases/mycase/input/metric/mymetric.sol --suite all

This is *additive*: `python -m unittest discover tests` still works unchanged.
The runner adds two things on top of plain discovery:
  1. `--suite`  — run a named subset (see SUITE_MAP in tests/fixtures.py) instead
     of the whole tree, so a targeted change can be gated in seconds.
  2. `--mesh/--geo/--metric/--vol` — point the *whole* selected suite at a
     different input mesh without editing any test file.

How a run is processed (mirrors what `discover` does, but suite-scoped):
  a. Parse flags.
  b. Push any path overrides into fixtures.ACTIVE_PATHS **before** loading tests,
     so load_test_mesh() (which reads ACTIVE_PATHS at call time) picks them up.
  c. Expand the requested suite names into a de-duplicated, order-preserving list
     of dotted unittest names.
  d. unittest.TestLoader.loadTestsFromName imports each module/class and collects
     its TestCase methods into a single TestSuite.
  e. TextTestRunner executes them and the process exit code reflects success.
"""

import argparse
import sys
import unittest

import tests.fixtures as _fixtures
from tests.fixtures import SUITE_MAP


def _parse_args():
    p = argparse.ArgumentParser(description="AMAC test runner")
    p.add_argument(
        "--suite",
        nargs="+",
        default=["all"],
        help="Suite names to run. One or more of: " + ", ".join(sorted(SUITE_MAP)),
    )
    p.add_argument("--mesh", default=None, help="Override mesh file path")
    p.add_argument("--geo", default=None, help="Override .geo file path")
    p.add_argument("--metric", default=None, help="Override .sol/.mtr metric file path")
    p.add_argument("--vol", default=None, help="Optional .vol file path for I/O tests")
    p.add_argument("-v", "--verbose", action="store_true")
    return p.parse_args()


def main():
    args = _parse_args()

    # Override fixture paths BEFORE any test module is loaded.
    # set_active_paths mutates fixtures.ACTIVE_PATHS, which load_test_mesh
    # resolves at call time — module-constant defaults would be frozen at
    # import and silently ignore these flags. We never reassign the module
    # constants for the same reason (a `from tests.fixtures import CUBE_PATH`
    # binding made at import cannot be retro-patched).
    _fixtures.set_active_paths(mesh=args.mesh, geo=args.geo, metric=args.metric, vol=args.vol)

    # Resolve suite names → unique module list (preserving order)
    modules_seen = set()
    modules = []
    for suite_name in args.suite:
        if suite_name not in SUITE_MAP:
            print(f"Unknown suite '{suite_name}'. Available: {', '.join(sorted(SUITE_MAP))}")
            sys.exit(1)
        for m in SUITE_MAP[suite_name]:
            if m not in modules_seen:
                modules_seen.add(m)
                modules.append(m)

    # loadTestsFromName imports each "tests.<name>" (module or module.Class) and
    # gathers its test methods; addTests merges them into one flat suite.
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()
    for mod_name in modules:
        full_name = f"tests.{mod_name}"
        suite.addTests(loader.loadTestsFromName(full_name))

    verbosity = 2 if args.verbose else 1
    runner = unittest.TextTestRunner(verbosity=verbosity)
    result = runner.run(suite)
    sys.exit(0 if result.wasSuccessful() else 1)


if __name__ == "__main__":
    main()

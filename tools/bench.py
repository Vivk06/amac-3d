"""Operator benchmark harness for the acceleration gate ladder.

Loads cube1241.vol + cross_1241_hmax0.125.sol, times each of the six operator items
serially (one process), and writes results to JSON.

Usage:
  .venv/bin/python -m tools.bench                         # run and print
  .venv/bin/python -m tools.bench --output operator_timings.json  # write JSON
  .venv/bin/python -m tools.bench --baseline baseline.json  # compare
"""

import argparse
import copy
import json
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
GEO_PATH = str(PROJECT_ROOT / "cases" / "cross" / "input" / "geom" / "cube.geo")
MESH_PATH = str(PROJECT_ROOT / "cases" / "cross" / "input" / "mesh" / "cube1241.vol")
METRIC_PATH = str(PROJECT_ROOT / "tests" / "data" / "cross_1241_hmax0.125.sol")


def _load_grid():
    from amac3d.mesh.grid import Grid

    return Grid.from_mesh(GEO_PATH, MESH_PATH, metric_path=METRIC_PATH)


def bench_collapse_pass(grid):
    from amac3d.operators.collapse import collapse_pass

    g = copy.deepcopy(grid)
    t0 = time.perf_counter()
    n = collapse_pass(g)
    t1 = time.perf_counter()
    return {"name": "collapse_pass", "time_s": t1 - t0, "collapses": n, "workers": 1}


def bench_split_pass(grid):
    from amac3d.operators.split import split_pass

    g = copy.deepcopy(grid)
    t0 = time.perf_counter()
    n = split_pass(g, q_r=float("inf"))
    t1 = time.perf_counter()
    return {"name": "split_pass", "time_s": t1 - t0, "splits": n, "workers": 1}


def bench_smooth_pass(grid):
    from amac3d.operators.smooth import smooth_pass

    g = copy.deepcopy(grid)
    t0 = time.perf_counter()
    n = smooth_pass(g, iterations=3, verbose=False)
    t1 = time.perf_counter()
    return {"name": "smooth_pass_3iter", "time_s": t1 - t0, "moves": n, "workers": 1}


def bench_compute_element_qualities(grid):
    from amac3d.records.diagnostics import compute_element_qualities

    t0 = time.perf_counter()
    result = compute_element_qualities(grid)
    t1 = time.perf_counter()
    return {
        "name": "compute_element_qualities",
        "time_s": t1 - t0,
        "n_elements": result["count"],
        "workers": 1,
    }


def bench_compute_edge_lengths(grid):
    from amac3d.records.diagnostics import compute_edge_lengths

    t0 = time.perf_counter()
    result = compute_edge_lengths(grid)
    t1 = time.perf_counter()
    return {
        "name": "compute_edge_lengths",
        "time_s": t1 - t0,
        "n_edges": result["count"],
        "workers": 1,
    }


def bench_check_local_intersection(grid):
    """Aggregate intersection timing via a collapse pass.

    check_local_intersection is called inside collapse_pass — its cost
    dominates the pass (82% per §4.3).  We report the total pass time
    as the intersection aggregate, since the individual calls cannot be
    isolated without instrumenting the source.
    """
    from amac3d.operators.collapse import collapse_pass

    g = copy.deepcopy(grid)
    t0 = time.perf_counter()
    collapse_pass(g)
    t1 = time.perf_counter()
    return {
        "name": "check_local_intersection_aggregate",
        "time_s": t1 - t0,
        "note": "timed via collapse_pass (intersection is 82% of cost)",
        "workers": 1,
    }


def run_all():
    print(f"Loading grid: {MESH_PATH}")
    print(f"  metric: {METRIC_PATH}")
    grid = _load_grid()
    n_pts = len(grid.coordinates) // 3
    n_tets = len(grid.tetrahedra) // 4
    print(f"  nodes={n_pts}, tets={n_tets}, workers=1\n")

    benchmarks = [
        ("1/6 collapse_pass", bench_collapse_pass),
        ("2/6 split_pass", bench_split_pass),
        ("3/6 smooth_pass(3)", bench_smooth_pass),
        ("4/6 compute_element_qualities", bench_compute_element_qualities),
        ("5/6 compute_edge_lengths", bench_compute_edge_lengths),
        ("6/6 intersection_aggregate", bench_check_local_intersection),
    ]

    results = []
    for label, fn in benchmarks:
        print(f"  {label} ...", end="", flush=True)
        r = fn(grid)
        print(f" {r['time_s']:.3f}s")
        results.append(r)

    return results


def print_comparison(results, baseline_path):
    with open(baseline_path) as f:
        baseline = json.load(f)

    baseline_by_name = {r["name"]: r for r in baseline["operator_timings"]}

    print(f"\n{'Benchmark':<40s} {'Baseline':>10s} {'Current':>10s} {'Ratio':>8s}")
    print("-" * 70)
    for r in results:
        name = r["name"]
        cur = r["time_s"]
        if name in baseline_by_name:
            base = baseline_by_name[name]["time_s"]
            ratio = base / cur if cur > 0 else float("inf")
            print(f"{name:<40s} {base:>9.3f}s {cur:>9.3f}s {ratio:>7.2f}x")
        else:
            print(f"{name:<40s} {'n/a':>10s} {cur:>9.3f}s {'n/a':>8s}")


def main():
    parser = argparse.ArgumentParser(description="Operator benchmark harness")
    parser.add_argument(
        "--output", "-o", type=str, default=None, help="Write results to this JSON file"
    )
    parser.add_argument(
        "--baseline", "-b", type=str, default=None, help="Compare against this baseline JSON file"
    )
    args = parser.parse_args()

    results = run_all()

    if args.baseline:
        print_comparison(results, args.baseline)

    if args.output:
        out = {"operator_timings": results}
        with open(args.output, "w") as f:
            json.dump(out, f, indent=2)
        print(f"\nResults written to {args.output}")

    return results


if __name__ == "__main__":
    main()

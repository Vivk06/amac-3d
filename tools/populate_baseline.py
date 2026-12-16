"""Populate accel_baseline.json after a serial hmin0.0125 baseline run.

Reads the adaptation_history.json and bridge_*.msh files from the hmin0.0125
run output directory, computes bridge hashes and full-run stats, and fills
in f and study_scale_ref.

Usage:
  .venv/bin/python -m tools.populate_baseline [--run-dir cases/cross/output/hmin0.0125]
"""

import argparse
import json
from pathlib import Path

from tools.mesh_hash import mesh_hash_msh

PROJECT_ROOT = Path(__file__).resolve().parent.parent
BASELINE_PATH = PROJECT_ROOT / "tools" / "baseline" / "accel_baseline.json"
DEFAULT_RUN_DIR = PROJECT_ROOT / "cases" / "cross" / "output" / "hmin0.0125"

ARCHIVED_HMIN_RUN_WALL_TIME_S = 4844.26
ARCHIVED_DEFAULT_RUN_WALL_TIME_H = 19.56


def main():
    parser = argparse.ArgumentParser(
        description="Populate accel_baseline.json from serial hmin0.0125 run"
    )
    parser.add_argument(
        "--run-dir",
        type=str,
        default=str(DEFAULT_RUN_DIR),
        help="Path to serial hmin0.0125 run output directory",
    )
    args = parser.parse_args()
    run_dir = Path(args.run_dir)

    with open(BASELINE_PATH) as f:
        baseline = json.load(f)

    # --- Bridge hashes: hash bridge_1 and bridge_2 ---
    b1 = run_dir / "bridge_1.msh"
    b2 = run_dir / "bridge_2.msh"
    if not b1.exists() or not b2.exists():
        print(f"ERROR: bridge_1.msh or bridge_2.msh not found in {run_dir}")
        return 1

    h1 = mesh_hash_msh(b1)
    h2 = mesh_hash_msh(b2)
    baseline["bridge_hashes"] = {
        "status": "captured",
        "case": "cross/hmin0.0125",
        "workers": 1,
        "bridge_1_hash": h1,
        "bridge_2_hash": h2,
    }
    print(f"bridge_1 hash: {h1}")
    print(f"bridge_2 hash: {h2}")

    # --- Hash all bridge files ---
    bridge_hashes = {}
    for i in range(12):
        bp = run_dir / f"bridge_{i}.msh"
        if bp.exists():
            bridge_hashes[f"bridge_{i}"] = mesh_hash_msh(bp)
    baseline["bridge_hashes"]["all_bridge_hashes"] = bridge_hashes

    # --- Full run: adaptation history ---
    hist_path = run_dir / "adaptation_history.json"
    if not hist_path.exists():
        print(f"ERROR: adaptation_history.json not found in {run_dir}")
        return 1

    with open(hist_path) as f:
        history = json.load(f)

    # Get wall time from the log
    log_path = run_dir / "hmin0.0125.log"
    wall_time_s = None
    if log_path.exists():
        for line in log_path.read_text().splitlines():
            if "Total adaptation loop wall time:" in line:
                wall_time_s = float(line.split(":")[-1].strip().rstrip(" s"))
                break

    if wall_time_s is None:
        print("WARNING: could not parse wall time from log — enter manually")
        wall_time_s = float(input("Enter hmin0.0125 serial wall time in seconds: "))

    per_iteration = []
    for entry in history:
        per_iteration.append(
            {
                "iteration": entry["iteration"],
                "n_nodes": entry["n_nodes"],
                "n_tets": entry["n_tets"],
                "edge_length_stats": entry.get("edge_length_stats", {}),
                "quality_stats": entry.get("quality_stats", {}),
                "n_flat_tets": entry.get("n_flat_tets", 0),
            }
        )

    final = history[-1] if history else {}
    baseline["full_run"] = {
        "status": "captured",
        "case": "cross/hmin0.0125",
        "workers": 1,
        "iterations": len(history),
        "wall_time_s": wall_time_s,
        "wall_time_h": round(wall_time_s / 3600, 4),
        "final_n_nodes": final.get("n_nodes"),
        "final_n_tets": final.get("n_tets"),
        "final_conforming_pct": (
            final.get("edge_length_stats", {}).get("fraction_conforming", 0) * 100
        ),
        "final_mean_Q": final.get("quality_stats", {}).get("mean"),
        "final_min_Q": final.get("quality_stats", {}).get("min"),
        "final_flat_tets": final.get("n_flat_tets", 0),
        "per_iteration": per_iteration,
    }

    # --- Compute f and study_scale_ref ---
    f = wall_time_s / ARCHIVED_HMIN_RUN_WALL_TIME_S
    study_scale_ref_h = ARCHIVED_DEFAULT_RUN_WALL_TIME_H * f

    baseline["f"] = round(f, 4)
    baseline["f_note"] = (
        f"serial/5-worker ratio = {wall_time_s:.2f}s / {ARCHIVED_HMIN_RUN_WALL_TIME_S}s"
    )
    baseline["study_scale_ref_h"] = round(study_scale_ref_h, 2)
    baseline["study_scale_ref_note"] = (
        f"{ARCHIVED_DEFAULT_RUN_WALL_TIME_H}h x {f:.4f} = {study_scale_ref_h:.2f}h "
        f"— constructed serial default-run reference for study-scale gates"
    )

    print(f"\nFull run: {len(history)} iterations, {wall_time_s:.2f}s ({wall_time_s / 3600:.3f}h)")
    print(f"f = {f:.4f} (serial/5-worker ratio)")
    print(f"study_scale_ref = {study_scale_ref_h:.2f}h (constructed serial default-run reference)")

    with open(BASELINE_PATH, "w") as f_out:
        json.dump(baseline, f_out, indent=2)
    print(f"\nBaseline written to {BASELINE_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

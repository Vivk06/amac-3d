"""Read-only bridge-hash check: compare bridge meshes against stored hashes.

Hashes each ``bridge_<i>.msh`` of a 12-iteration serial run of cases/cross run hmin0.0125 with
``mesh_hash_msh`` and compares it with ``bridge_hashes.all_bridge_hashes`` in the
baseline JSON. Nothing is written.

Usage:
  python -m tools.bridge_hash_check [--run-dir DIR] [--baseline PATH]

Exit codes: 0 every stored bridge matches and there are no extras;
1 a bridge differs, is missing, or an extra bridge exists; 2 the run
directory or baseline file is missing.
"""

import argparse
import json
import re
import sys
from pathlib import Path

from tools.mesh_hash import mesh_hash_msh

DEFAULT_RUN_DIR = "cases/cross/output/hmin0.0125"
DEFAULT_BASELINE = "tools/baseline/accel_baseline.json"


def _index(name):
    return int(name.rsplit("_", 1)[1])


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--run-dir", default=DEFAULT_RUN_DIR)
    parser.add_argument("--baseline", default=DEFAULT_BASELINE)
    args = parser.parse_args()

    run_dir = Path(args.run_dir)
    baseline = Path(args.baseline)
    if not run_dir.is_dir():
        print(f"run directory not found: {run_dir}")
        return 2
    if not baseline.is_file():
        print(f"baseline not found: {baseline}")
        return 2

    stored = json.loads(baseline.read_text())["bridge_hashes"]["all_bridge_hashes"]
    names = sorted(stored, key=_index)

    status = {}
    for name in names:
        path = run_dir / f"{name}.msh"
        if not path.exists():
            status[name] = "missing"
            print(f"{name:<10} missing  stored {stored[name][:12]}  current -")
            continue
        current = mesh_hash_msh(path)
        status[name] = "match" if current == stored[name] else "DIFFER"
        print(f"{name:<10} {status[name]:<8} stored {stored[name][:12]}  current {current[:12]}")

    top = _index(names[-1])
    extras = sorted(
        (
            p.stem
            for p in run_dir.glob("bridge_*.msh")
            if re.fullmatch(r"bridge_\d+", p.stem) and _index(p.stem) > top
        ),
        key=_index,
    )
    for name in extras:
        print(f"{name:<10} extra")

    n_match = sum(s == "match" for s in status.values())
    n_differ = sum(s == "DIFFER" for s in status.values())
    n_missing = sum(s == "missing" for s in status.values())
    pair = all(status.get(k) == "match" for k in ("bridge_1", "bridge_2"))
    print(
        f"{n_match} match, {n_differ} differ, {n_missing} missing, "
        f"{len(extras)} extra; gate pair (bridge_1, bridge_2) "
        f"{'matches' if pair else 'does not match'}"
    )

    ok = n_match == len(names) and not extras
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

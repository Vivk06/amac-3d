#!/usr/bin/env python3
"""
EGADS Smoke Test — gate for EGADS integration.

Validates that:
1. pyEGADS imports and a context can be created
2. A unit-cube STEP file loads via EG_loadModel
3. The model topology has exactly 1 body, 6 faces, 12 edges, 8 nodes
4. EG_invEvaluate + EG_evaluate projects 10 known test points onto each face
   and matches the analytical plane projection to within 1e-10
5. Surface normals from EG_evaluate derivatives match the .geo face normals

Usage:
    .venv/bin/python tools/egads_smoke.py
    .venv/bin/python tools/egads_smoke.py --dry-run   # check STEP exists only

Exit code 0 = all checks pass (gate satisfied).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CUBE_STEP = PROJECT_ROOT / "cases" / "cross" / "input" / "geom" / "cube.step"

TOLERANCE = 1e-10
NORMAL_TOLERANCE = 1e-6


def _project_to_plane_analytical(point, plane_origin, plane_normal):
    """Analytical projection of a point onto a plane."""
    p = np.asarray(point, dtype=np.float64)
    o = np.asarray(plane_origin, dtype=np.float64)
    n = np.asarray(plane_normal, dtype=np.float64)
    n = n / np.linalg.norm(n)
    return p - np.dot(p - o, n) * n


# The 6 cube faces: (origin, outward normal)
CUBE_FACES = {
    "-Z": (np.array([0.0, 0.0, 0.0]), np.array([0.0, 0.0, -1.0])),
    "+Z": (np.array([0.0, 0.0, 1.0]), np.array([0.0, 0.0, 1.0])),
    "-Y": (np.array([0.0, 0.0, 0.0]), np.array([0.0, -1.0, 0.0])),
    "+X": (np.array([1.0, 0.0, 0.0]), np.array([1.0, 0.0, 0.0])),
    "+Y": (np.array([0.0, 1.0, 0.0]), np.array([0.0, 1.0, 0.0])),
    "-X": (np.array([0.0, 0.0, 0.0]), np.array([-1.0, 0.0, 0.0])),
}


def _generate_test_points(face_origin, face_normal, n_points=10, rng=None):
    """Generate test points near (within 0.1 of) a cube face, inside [0,1]^3."""
    if rng is None:
        rng = np.random.default_rng(42)
    normal = face_normal / np.linalg.norm(face_normal)
    points = []
    for _ in range(n_points * 10):
        if len(points) >= n_points:
            break
        pt = rng.uniform(0.05, 0.95, size=3)
        proj = _project_to_plane_analytical(pt, face_origin, normal)
        offset = rng.uniform(0.001, 0.1) * normal
        candidate = proj + offset
        if np.all(candidate >= -0.01) and np.all(candidate <= 1.01):
            points.append(candidate)
    if len(points) < n_points:
        for _ in range(n_points - len(points)):
            on_face = face_origin.copy()
            for i in range(3):
                if abs(normal[i]) < 0.5:
                    on_face[i] = rng.uniform(0.1, 0.9)
            points.append(on_face + 0.05 * normal)
    return points[:n_points]


def dry_run():
    """Validate prerequisites without importing pyEGADS."""
    print("=== EGADS Smoke Test (dry run) ===\n")

    if not CUBE_STEP.exists():
        print(f"FAIL: STEP file not found at {CUBE_STEP}")
        return 1

    size_kb = CUBE_STEP.stat().st_size / 1024
    print(f"PASS: STEP file exists ({size_kb:.1f} KB)")

    with open(CUBE_STEP) as f:
        header = f.readline().strip()
    if header != "ISO-10303-21;":
        print(f"FAIL: STEP file does not start with ISO-10303-21; (got: {header!r})")
        return 1
    print("PASS: STEP file header is valid ISO-10303-21")

    print(f"\nTest plan ({len(CUBE_FACES)} faces, 10 points each):")
    for name, (origin, normal) in CUBE_FACES.items():
        print(f"  Face {name}: origin={origin}, normal={normal}")

    print("\nDry run complete. Install pyEGADS and re-run without --dry-run.")
    return 0


def run_smoke_test():
    """Full smoke test against a live pyEGADS installation."""
    print("=== EGADS Smoke Test ===\n")
    failures = 0

    # ── Check 1: import ──
    print("[1/5] Importing pyEGADS...")
    try:
        from pyEGADS import egads
    except ImportError:
        print("FAIL: pyEGADS not found.\n\nRun `bash setup.sh --egads`, then `source activate.sh`.")
        return 1
    print("PASS: pyEGADS imported successfully")

    # ── Check 2: load model ──
    print(f"\n[2/5] Loading {CUBE_STEP.name}...")
    if not CUBE_STEP.exists():
        print(f"FAIL: STEP file not found at {CUBE_STEP}")
        return 1

    ctx = egads.Context()
    model = ctx.loadModel(str(CUBE_STEP))
    print("PASS: Model loaded")

    # ── Check 3: topology counts ──
    print("\n[3/5] Checking topology...")
    bodies = model.getTopology()[4]
    n_bodies = len(bodies)
    if n_bodies != 1:
        print(f"FAIL: Expected 1 body, got {n_bodies}")
        failures += 1
    else:
        print("PASS: 1 body")

    body = bodies[0]
    faces = body.getBodyTopos(egads.FACE)
    edges = body.getBodyTopos(egads.EDGE)
    nodes = body.getBodyTopos(egads.NODE)

    for label, entities, expected in [
        ("faces", faces, 6),
        ("edges", edges, 12),
        ("nodes", nodes, 8),
    ]:
        n = len(entities)
        status = "PASS" if n == expected else "FAIL"
        if n != expected:
            failures += 1
        print(f"{status}: {n} {label} (expected {expected})")

    # ── Check 4: projection accuracy ──
    print("\n[4/5] Projection accuracy (10 points per face)...")
    rng = np.random.default_rng(42)

    projection_failures = 0
    for face in faces:
        oclass, mtype, geom, limits, children, senses = face.getTopology()
        geo_class, geo_mtype, rvec, _, _ = geom.getGeometry()

        face_origin = np.array(rvec[0:3])
        xdir = np.array(rvec[3:6])
        ydir = np.array(rvec[6:9])
        face_normal = np.cross(xdir, ydir)
        face_normal = face_normal / np.linalg.norm(face_normal)

        test_points = _generate_test_points(face_origin, face_normal, 10, rng)

        for pt in test_points:
            uv, egads_proj = face.invEvaluate(pt.tolist())
            egads_xyz = np.array(egads_proj)

            analytical_xyz = _project_to_plane_analytical(pt, face_origin, face_normal)

            error = np.linalg.norm(egads_xyz - analytical_xyz)
            if error > TOLERANCE:
                print(
                    f"  FAIL: point {pt} -> EGADS {egads_xyz} vs "
                    f"analytical {analytical_xyz}, error={error:.2e}"
                )
                projection_failures += 1

    if projection_failures == 0:
        print(f"PASS: All {len(faces) * 10} projections match analytical (tol={TOLERANCE:.0e})")
    else:
        print(f"FAIL: {projection_failures} projection(s) exceeded tolerance")
        failures += projection_failures

    # ── Check 5: surface normals ──
    print("\n[5/5] Surface normal verification...")
    normal_failures = 0

    for face in faces:
        oclass, mtype, geom, limits, children, senses = face.getTopology()
        geo_class, geo_mtype, rvec, _, _ = geom.getGeometry()

        xdir = np.array(rvec[3:6])
        ydir = np.array(rvec[6:9])
        expected_normal = np.cross(xdir, ydir)
        expected_normal = expected_normal / np.linalg.norm(expected_normal)

        u_mid = 0.5 * (limits[0] + limits[1])
        v_mid = 0.5 * (limits[2] + limits[3])
        result = face.evaluate([u_mid, v_mid])

        du = np.array(result[1][0])
        dv = np.array(result[1][1])
        computed_normal = np.cross(du, dv)
        norm = np.linalg.norm(computed_normal)
        if norm < 1e-15:
            print(f"  FAIL: degenerate normal at ({u_mid}, {v_mid})")
            normal_failures += 1
            continue
        computed_normal /= norm

        if mtype < 0:
            computed_normal = -computed_normal

        dot = np.dot(computed_normal, expected_normal)
        angle_error = abs(1.0 - abs(dot))
        if angle_error > NORMAL_TOLERANCE:
            print(
                f"  FAIL: normal mismatch: computed={computed_normal}, "
                f"expected={expected_normal}, |1-|dot||={angle_error:.2e}"
            )
            normal_failures += 1

    if normal_failures == 0:
        print(f"PASS: All {len(faces)} face normals match (tol={NORMAL_TOLERANCE:.0e})")
    else:
        print(f"FAIL: {normal_failures} normal(s) mismatched")
        failures += normal_failures

    # ── Summary ──
    print("\n" + "=" * 40)
    if failures == 0:
        print("EGADS SMOKE GATE: PASS")
        print(
            "EGADS projection matches analytical plane projection within "
            f"{TOLERANCE:.0e} on all 6 faces."
        )
    else:
        print(f"EGADS SMOKE GATE: FAIL ({failures} failure(s))")
    return 0 if failures == 0 else 1


def main():
    parser = argparse.ArgumentParser(description="EGADS smoke test")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Check STEP file exists and print test plan without importing pyEGADS",
    )
    args = parser.parse_args()

    if args.dry_run:
        sys.exit(dry_run())
    else:
        sys.exit(run_smoke_test())


if __name__ == "__main__":
    main()

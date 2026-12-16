"""
audit_surface_tags.py — Surface-tag correctness auditor for Netgen .vol meshes.

Verification infrastructure for the surface-ID work. Given a
Netgen ``.vol`` and the analytical ``.geo`` geometry, it reports whether each
boundary triangle's *selectable surface group* (its face-descriptor index)
agrees with the plane/sphere the triangle physically sits on. This is the
machine-checkable definition of "surface tags are correct" that the surface-tag
tests gate on.

Design note (self-calibrating). A face is classified to an analytical
surface only when **all three** of its vertices lie on that surface AND (for a
plane) the face normal is parallel to the surface normal — this rejects the
degenerate "vertices happen to touch the plane edge-on" false positives that a
centroid-only test produces near feature lines. The mapping from a
face-descriptor index to its intended geometric surface is derived **from the
mesh itself** as the majority geometric surface among the faces that share the
descriptor. This avoids depending on any particular producer's ``surfnr``
convention (Netgen-generated inputs and engine-generated outputs disagree on
whether ``surfnr == surf_id - 1``), and it directly measures the corner-bleed
symptom: a face physically on surface A that has been filed under the descriptor
that predominantly covers surface B.

No ``unittest`` classes live here — this is an importable helper plus a small
``__main__`` CLI so it can be run manually on any ``.vol``:

    python -m tools.audit_surface_tags <mesh.vol> <geometry.geo>

Reused by ``tests/test_surface_tags.py``.
"""

from __future__ import annotations

import math
import re
import sys
from collections import Counter, defaultdict
from typing import Dict, List, Optional, Tuple

# ──────────────── Geometry parsing (mirrors amac3d.mesh.mesh_io.import_geo) ─


def load_geo_surfaces(geo_path: str) -> List[Dict]:
    """Parse plane/sphere surfaces from a Netgen ``.geo`` file.

    Returns a list of dicts ``{'surf_id', 'type', ...}`` in file order, with
    ``surf_id`` starting at 1 (the same numbering ``amac3d/io.import_geo`` assigns).
    """
    surfaces: List[Dict] = []
    surf_id = 1
    plane_re = r"plane\s*\(([^;]+);([^)]+)\)"
    sphere_re = r"sphere\s*\(([^;]+);([^)]+)\)"
    with open(geo_path, "r") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            for m in re.findall(plane_re, line):
                origin = [float(x) for x in m[0].split(",")]
                normal = [float(x) for x in m[1].split(",")]
                surfaces.append(
                    {"surf_id": surf_id, "type": "plane", "origin": origin, "normal": normal}
                )
                surf_id += 1
            for m in re.findall(sphere_re, line):
                center = [float(x) for x in m[0].split(",")]
                radius = float(m[1])
                surfaces.append(
                    {"surf_id": surf_id, "type": "sphere", "center": center, "radius": radius}
                )
                surf_id += 1
    return surfaces


# ──────────────── .vol parsing ────────────────────────────────────────


def parse_vol(
    path: str,
) -> Tuple[
    List[Tuple[float, float, float]],
    List[Tuple[int, int, int, int, int]],
    List[Tuple[int, int, int, int, int]],
]:
    """Parse the sections the audit needs from a Netgen ``.vol`` file.

    Returns ``(points, surf_elems, face_descriptors)`` where
        points           : [(x, y, z), ...]
        surf_elems        : [(fd_idx, bcnr, a, b, c), ...]  vertex ids 0-based
        face_descriptors  : [(surfnr, domin, domout, tlosurf, bcprop), ...] ints
    """
    with open(path, "r") as f:
        lines = [ln.strip().split() for ln in f]
    points: List[Tuple[float, float, float]] = []
    surf_elems: List[Tuple[int, int, int, int, int]] = []
    face_descriptors: List[Tuple[int, int, int, int, int]] = []

    i = 0
    while i < len(lines):
        row = lines[i]
        if not row:
            i += 1
            continue
        key = row[0]
        if key == "points":
            n = int(lines[i + 1][0])
            for j in range(i + 2, i + 2 + n):
                points.append((float(lines[j][0]), float(lines[j][1]), float(lines[j][2])))
            i += 2 + n
        elif key == "surfaceelements":
            n = int(lines[i + 1][0])
            for j in range(i + 2, i + 2 + n):
                r = lines[j]
                surf_elems.append(
                    (int(r[0]), int(r[1]), int(r[5]) - 1, int(r[6]) - 1, int(r[7]) - 1)
                )
            i += 2 + n
        elif key == "facedescriptors":
            n = int(lines[i + 1][0])
            for j in range(i + 2, i + 2 + n):
                # surfnr may be written as a float ("0" or "-1"); coerce via float.
                vals = [int(float(x)) for x in lines[j][:5]]
                while len(vals) < 5:
                    vals.append(0)
                face_descriptors.append(tuple(vals))  # type: ignore[arg-type]
            i += 2 + n
        else:
            i += 1

    return points, surf_elems, face_descriptors


# ──────────────── Geometric face classifier ──────────────────────


def _unit(v: List[float]) -> List[float]:
    mag = math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])
    return [c / mag for c in v] if mag > 1e-15 else [0.0, 0.0, 0.0]


def geo_face_surface(
    pa, pb, pc, surfaces: List[Dict], tol: float = 1e-6, normal_tol: float = 0.99
) -> Optional[int]:
    """Return the unique analytical surface ID a triangle sits on, or None.

    Plane: all three vertices within *tol* of the plane AND |n̂_face · n̂_plane|
    > *normal_tol*. Sphere: all three vertices within *tol* of the radius.
    On a degenerate multi-match (a ridge shared by two surfaces), the smallest
    surface ID is returned deterministically.
    """
    ab = [pb[k] - pa[k] for k in range(3)]
    ac = [pc[k] - pa[k] for k in range(3)]
    fn = _unit(
        [
            ab[1] * ac[2] - ab[2] * ac[1],
            ab[2] * ac[0] - ab[0] * ac[2],
            ab[0] * ac[1] - ab[1] * ac[0],
        ]
    )
    hits: List[int] = []
    for s in surfaces:
        if s["type"] == "plane":
            o, n = s["origin"], s["normal"]
            if all(
                abs(n[0] * (p[0] - o[0]) + n[1] * (p[1] - o[1]) + n[2] * (p[2] - o[2])) < tol
                for p in (pa, pb, pc)
            ):
                nh = _unit(n)
                if abs(fn[0] * nh[0] + fn[1] * nh[1] + fn[2] * nh[2]) > normal_tol:
                    hits.append(s["surf_id"])
        else:  # sphere
            c, R = s["center"], s["radius"]
            if all(
                abs(math.sqrt(sum((p[k] - c[k]) ** 2 for k in range(3))) - R) < tol
                for p in (pa, pb, pc)
            ):
                hits.append(s["surf_id"])
    return min(hits) if hits else None


# ──────────────── Top-level audit ─────────────────────────────────────


def audit_vol(vol_path: str, geo_path: str, tol: float = 1e-6, normal_tol: float = 0.99) -> Dict:
    """Audit a ``.vol`` against ``.geo``. Returns a dict with keys:

    n_descriptors     : number of face descriptors
    negative_surfnr   : list of any surfnr < 0 (should be empty)
    mismatched_faces  : count of faces whose unique geometric surface
                        differs from their descriptor's majority surface
    mismatch_detail   : Counter.most_common of (intended, actual) surf_id pairs
    off_geometry_faces: faces matching no analytical surface (curved/degenerate)
    """
    points, surf_elems, face_descriptors = parse_vol(vol_path)
    surfaces = load_geo_surfaces(geo_path)

    negative_surfnr = [fd[0] for fd in face_descriptors if fd[0] < 0]

    face_geo = [
        geo_face_surface(points[a], points[b], points[c], surfaces, tol, normal_tol)
        for (_fd, _bc, a, b, c) in surf_elems
    ]

    # Self-calibrate: majority geometric surface per descriptor index.
    per_fd: Dict[int, Counter] = defaultdict(Counter)
    for (fd, _bc, _a, _b, _c), g in zip(surf_elems, face_geo):
        if g is not None:
            per_fd[fd][g] += 1
    fd_major = {fd: cnt.most_common(1)[0][0] for fd, cnt in per_fd.items()}

    mismatched = 0
    off_geometry = 0
    detail: Counter = Counter()
    for (fd, _bc, _a, _b, _c), g in zip(surf_elems, face_geo):
        if g is None:
            off_geometry += 1
            continue
        intended = fd_major.get(fd)
        if intended is not None and g != intended:
            mismatched += 1
            detail[(intended, g)] += 1

    return {
        "n_descriptors": len(face_descriptors),
        "negative_surfnr": negative_surfnr,
        "mismatched_faces": mismatched,
        "mismatch_detail": detail.most_common(8),
        "off_geometry_faces": off_geometry,
    }


# ──────────────── CLI ─────────────────────────────────────────────────

if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("usage: python -m tools.audit_surface_tags <mesh.vol> <geometry.geo>")
        raise SystemExit(2)
    for vol in sys.argv[1:-1]:
        report = audit_vol(vol, sys.argv[-1])
        print(f"\n=== {vol} ===")
        for k, v in report.items():
            print(f"  {k}: {v}")

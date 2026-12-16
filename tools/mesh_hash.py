"""Deterministic mesh hashing for baseline comparison.

Produces a SHA-256 digest over the canonical representation of a mesh:
sorted tets (each tet's vertices sorted) + coordinates rounded to 12
significant digits. Dead elements are excluded. The hash is independent
of tet/node ordering and dead-element layout.

Two entry points:
  mesh_hash(grid)      — hash a live Grid object
  mesh_hash_msh(path)  — hash a .msh file on disk (no Grid.from_mesh needed)
"""

import hashlib
import re
from pathlib import Path


def _round_sig(x, sig=12):
    """Round a float to `sig` significant digits."""
    if x == 0.0:
        return 0.0
    from math import floor, log10

    magnitude = floor(log10(abs(x)))
    return round(x, sig - 1 - magnitude)


def mesh_hash(grid):
    """Hash a live Grid object. Returns a hex SHA-256 string.

    Ignores dead nodes (``grid.dead_mask``) and dead tets
    (tetrahedra = [-1,-1,-1,-1]).  Tet vertex indices are sorted within
    each tet, then the tet list is sorted lexicographically, so the hash
    is independent of tet ordering.

    Coordinates are rounded to 12 significant digits before hashing to
    absorb platform-level floating-point formatting differences.
    """
    h = hashlib.sha256()

    n_pts = len(grid.coordinates) // 3
    live_tets = []
    n_tets = len(grid.tetrahedra) // 4
    for t in range(n_tets):
        base = t * 4
        v0 = grid.tetrahedra[base]
        if v0 == -1:
            continue
        tet = tuple(sorted(grid.tetrahedra[base + j] for j in range(4)))
        live_tets.append(tet)
    live_tets.sort()

    h.update(b"tets\n")
    for tet in live_tets:
        h.update(f"{tet[0]} {tet[1]} {tet[2]} {tet[3]}\n".encode())

    h.update(b"coords\n")
    coords = []
    for i in range(n_pts):
        base = i * 3
        if grid.dead_mask[i]:
            continue
        x = grid.coordinates[base]
        y = grid.coordinates[base + 1]
        z = grid.coordinates[base + 2]
        coords.append((i, _round_sig(x), _round_sig(y), _round_sig(z)))
    coords.sort(key=lambda c: c[0])
    for i, x, y, z in coords:
        h.update(f"{i} {x:.15e} {y:.15e} {z:.15e}\n".encode())

    return h.hexdigest()


def mesh_hash_msh(path):
    """Hash a Gmsh 2.2 ASCII .msh file on disk. Returns a hex SHA-256 string.

    Parses the $Nodes and $Elements sections directly — no Grid object
    needed.  Only tet elements (type 4) are included.  Node indices in the
    .msh are 1-based; they are kept as-is (the sort makes the hash
    index-convention independent within a file).
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"mesh file not found: {path}")

    h = hashlib.sha256()
    text = path.read_text()

    nodes_match = re.search(r"\$Nodes\n(\d+)\n(.*?)\$EndNodes", text, re.DOTALL)
    if not nodes_match:
        raise ValueError(f"no $Nodes section in {path}")
    node_lines = nodes_match.group(2).strip().split("\n")

    coords_by_id = {}
    for line in node_lines:
        parts = line.split()
        nid = int(parts[0])
        x, y, z = float(parts[1]), float(parts[2]), float(parts[3])
        coords_by_id[nid] = (_round_sig(x), _round_sig(y), _round_sig(z))

    elems_match = re.search(r"\$Elements\n(\d+)\n(.*?)\$EndElements", text, re.DOTALL)
    if not elems_match:
        raise ValueError(f"no $Elements section in {path}")
    elem_lines = elems_match.group(2).strip().split("\n")

    live_tets = []
    for line in elem_lines:
        parts = line.split()
        elem_type = int(parts[1])
        if elem_type != 4:
            continue
        num_tags = int(parts[2])
        node_start = 3 + num_tags
        nodes = tuple(sorted(int(parts[node_start + j]) for j in range(4)))
        live_tets.append(nodes)
    live_tets.sort()

    h.update(b"tets\n")
    for tet in live_tets:
        h.update(f"{tet[0]} {tet[1]} {tet[2]} {tet[3]}\n".encode())

    h.update(b"coords\n")
    for nid in sorted(coords_by_id):
        x, y, z = coords_by_id[nid]
        h.update(f"{nid} {x:.15e} {y:.15e} {z:.15e}\n".encode())

    return h.hexdigest()


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage: python -m tools.mesh_hash <file.msh>")
        sys.exit(1)
    digest = mesh_hash_msh(sys.argv[1])
    print(digest)

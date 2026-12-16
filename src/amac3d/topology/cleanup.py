"""
cleanup.py — Multi-pass hygiene for imported / mutated meshes.

Role in the engine
-------------------
Imported meshes (Gmsh, Netgen) and intermediate results can carry invalid
elements that the topological operators assume away: repeated-vertex tets,
exact duplicates, non-manifold overlaps, and disconnected floating cavities.
``clean_mesh`` sweeps these out so the rest of the engine can trust that a live
tet is a genuine, non-degenerate, manifold element. Run it once on any imported
mesh before adaptation.

Method — four passes over ``grid.tetrahedra``
---------------------------------------------
    1. Degenerate  — a tet with < 4 distinct vertex indices is marked dead.
    2. Duplicate   — a second tet with the same sorted vertex set is marked dead
                     (first occurrence kept; O(1) set membership).
    3. Overlap     — a face shared by > 2 live tets is non-manifold; keep the two
                     largest by |signed_volume| and kill the rest.
    4. Floating cavities — iteratively: build the boundary-face set (faces in
                     exactly one tet), group boundary faces into connected
                     components by shared edges, and delete every component but
                     the largest (the true outer surface). Removing a shell can
                     expose a new inner shell, so this repeats (capped at 50
                     passes) until only one boundary component remains.

Dead tets are marked with the ``[-1,-1,-1,-1]`` sentinel; if anything was
removed, ``grid.cleanDeadElements()`` is called once at the end to compact the
arrays and rebuild the boundary maps. ``signed_volume`` comes
from ``metric``.

Function:
    clean_mesh(grid) -> int   — total elements removed (side effect: compaction)
"""

from __future__ import annotations

import logging

logger = logging.getLogger(__name__)


def clean_mesh(grid) -> int:
    """
    Scan the grid for duplicate and degenerate tetrahedra, mark them as dead,
    and trigger grid compaction/re-indexing.

    Parameters
    ----------
    grid : Grid
        The Grid object to be cleaned.

    Returns
    -------
    int
        Total number of invalid/duplicate elements removed.
    """
    tets = grid.tetrahedra
    n_tets = len(tets) // 4

    seen = set()
    removed_duplicates = 0
    removed_degenerate = 0

    for t in range(n_tets):
        base = 4 * t
        if tets[base] == -1:
            continue

        nodes = tets[base : base + 4]

        # 1. Check for degenerate elements (internal duplicate vertex indices)
        if len(set(nodes)) < 4:
            tets[base : base + 4] = [-1, -1, -1, -1]
            removed_degenerate += 1
            continue

        # 2. Check for duplicate elements (same set of 4 vertices)
        key = tuple(sorted(nodes))
        if key in seen:
            tets[base : base + 4] = [-1, -1, -1, -1]
            removed_duplicates += 1
        else:
            seen.add(key)

    total_removed = removed_duplicates + removed_degenerate

    # 3. Check for overlapping elements (faces shared by > 2 live tets)
    from collections import defaultdict

    from amac3d.numerics.metric import signed_volume

    face_to_tets = defaultdict(list)
    for t in range(len(tets) // 4):
        base = 4 * t
        if tets[base] == -1:
            continue
        tet = tets[base : base + 4]
        for face in [
            tuple(sorted([tet[1], tet[2], tet[3]])),
            tuple(sorted([tet[0], tet[2], tet[3]])),
            tuple(sorted([tet[0], tet[1], tet[3]])),
            tuple(sorted([tet[0], tet[1], tet[2]])),
        ]:
            face_to_tets[face].append(t)

    removed_overlap = 0
    coords = grid.coordinates
    for face, tet_indices in face_to_tets.items():
        if len(tet_indices) <= 2:
            continue
        # Sort by abs volume descending, keep best 2
        vols = []
        for ti in tet_indices:
            base = 4 * ti
            if tets[base] == -1:
                continue
            pts = [coords[tets[base + k] * 3 : tets[base + k] * 3 + 3] for k in range(4)]
            sv = abs(signed_volume(pts[0], pts[1], pts[2], pts[3]))
            vols.append((sv, ti))
        vols.sort(reverse=True)
        for _, ti in vols[2:]:
            if tets[4 * ti] != -1:
                tets[4 * ti : 4 * ti + 4] = [-1, -1, -1, -1]
                removed_overlap += 1

    total_removed += removed_overlap

    # 4. Remove floating internal cavities (iterative)
    # Removing cavity tets can expose new boundary faces → repeat
    removed_cavities = 0
    for _cav_pass in range(50):  # safety cap
        cavity_face_to_tets = defaultdict(list)
        for t in range(len(tets) // 4):
            base = 4 * t
            if tets[base] == -1:
                continue
            tet = tets[base : base + 4]
            for face in [
                tuple(sorted([tet[1], tet[2], tet[3]])),
                tuple(sorted([tet[0], tet[2], tet[3]])),
                tuple(sorted([tet[0], tet[1], tet[3]])),
                tuple(sorted([tet[0], tet[1], tet[2]])),
            ]:
                cavity_face_to_tets[face].append(t)

        bdy_faces = [f for f, ts in cavity_face_to_tets.items() if len(ts) == 1]
        if not bdy_faces:
            break

        # Build adjacency via shared edges
        edge_to_face_idx = defaultdict(list)
        for fi, face in enumerate(bdy_faces):
            for e in [
                (min(face[0], face[1]), max(face[0], face[1])),
                (min(face[0], face[2]), max(face[0], face[2])),
                (min(face[1], face[2]), max(face[1], face[2])),
            ]:
                edge_to_face_idx[e].append(fi)

        face_adj = defaultdict(set)
        for e, fl in edge_to_face_idx.items():
            for i in range(len(fl)):
                for j in range(i + 1, len(fl)):
                    face_adj[fl[i]].add(fl[j])
                    face_adj[fl[j]].add(fl[i])

        # Find connected components
        visited = set()
        components = []
        for start in range(len(bdy_faces)):
            if start in visited:
                continue
            stack = [start]
            comp = []
            while stack:
                curr = stack.pop()
                if curr in visited:
                    continue
                visited.add(curr)
                comp.append(curr)
                for neighbour in face_adj.get(curr, []):
                    if neighbour not in visited:
                        stack.append(neighbour)
            components.append(comp)

        if len(components) <= 1:
            break  # Only main surface remains

        components.sort(key=len, reverse=True)
        pass_removed = 0
        for comp in components[1:]:
            comp_tets = set()
            for fi in comp:
                face = bdy_faces[fi]
                fkey = tuple(sorted(face))
                comp_tets.update(cavity_face_to_tets[fkey])
            for ti in comp_tets:
                if tets[4 * ti] != -1:
                    tets[4 * ti : 4 * ti + 4] = [-1, -1, -1, -1]
                    pass_removed += 1
        if pass_removed == 0:
            break
        removed_cavities += pass_removed

    total_removed += removed_cavities

    if total_removed > 0:
        parts = []
        if removed_duplicates:
            parts.append(f"{removed_duplicates} duplicate")
        if removed_degenerate:
            parts.append(f"{removed_degenerate} degenerate")
        if removed_overlap:
            parts.append(f"{removed_overlap} overlapping")
        if removed_cavities:
            parts.append(f"{removed_cavities} cavity")
        print(f"  [Cleaner] Removed {', '.join(parts)} tetrahedra.")
        grid.cleanDeadElements()

    return total_removed

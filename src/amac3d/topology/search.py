"""
search.py — Point location via barycentric ray-walk traversal.

Role in the engine
-------------------
Answers "which tet contains this point?" — the query needed whenever a coordinate
must be tied back to the mesh (e.g. sampling a background metric field at an
arbitrary location, or seeding a projection). It is a read-only geometric query;
it never mutates the mesh.

Method
------
``traverse`` is a barycentric ray-walk (Marcum 1995): from a start tet it computes
the query point's barycentric coordinates, and if the point is outside, steps
through the face opposite the *most negative* coordinate — the direction that
points at the goal. It repeats until the point is enclosed (all λ ≥ −tol,
Σλ ≈ 1) or a mesh boundary / cycle is hit. Barycentric coordinates come from
``kernels._bary_coords_tet_jit`` (volume ratios; the walk runs in ``kernels.traverse_jit``).

``locate`` wraps ``traverse`` in a three-tier strategy that trades speed for
robustness:
    1. Octree-seeded walk from the tet incident to the nearest node
       (``grid.octree`` + ``grid.adjPointTets``) — the fast path, O(log N) seed.
    2. Walk from every tet in the octree leaf's node balls — recovers from a
       walk that stalled in a non-convex region.
    3. Brute-force scan of all tets — guaranteed fallback, O(N_t).
Returns the containing tet index, or -1 if the point is outside the domain.

Face adjacency (``grid.adjacents``, built by ``adjacency.build_adjacency``) drives the
face crossings, so a walk step is O(1).

Functions:
    traverse(grid, start_tet, goal_point)  -> (found: bool, tet_idx: int)
    locate(x, y, z, grid, start_tet=None)  -> int   (-1 if not found)
"""

from __future__ import annotations

from typing import TYPE_CHECKING, List, Optional, Tuple

import numpy as np

from amac3d.base.kernels import brute_force_locate_jit, traverse_jit
from amac3d.numerics.metric import NOISE_FLOOR

if TYPE_CHECKING:
    from amac3d.mesh.grid import Grid


def _arrays(grid: "Grid"):
    """(coords float64, tets int32, adj int32) for the JIT kernels.

    coords and tets are asarray views (no copy when the dtype matches). The
    converted adjacency is cached on the grid, keyed on ``_mesh_version``, the
    identity of ``grid.adjacents`` and its length."""
    adj_src = grid.adjacents
    key = (getattr(grid, "_mesh_version", None), id(adj_src), len(adj_src))
    cache = getattr(grid, "_search_adj_cache", None)
    if cache is None or cache[0] != key:
        cache = (key, np.asarray(adj_src, dtype=np.int32))
        grid._search_adj_cache = cache
    return (
        np.asarray(grid.coordinates, dtype=np.float64),
        np.asarray(grid.tetrahedra, dtype=np.int32),
        cache[1],
    )


def traverse(grid: "Grid", start_tet: int, goal_point: List[float]) -> Tuple[bool, int]:
    """
    Barycentric ray-walk: starting from *start_tet*, cross faces
    toward *goal_point* using the most-negative barycentric coordinate
    to pick the exit face.

    Parameters
    ----------
    grid : Grid
    start_tet : int
        Index of the tetrahedron to start from.
    goal_point : list[float]
        Target coordinates [x, y, z].

    Returns
    -------
    (found, tet_idx)
        *found* is True if *goal_point* lies inside *tet_idx*.
        If False, *tet_idx* is the last visited tet.
    """
    coords, tets, adj = _arrays(grid)
    goal = np.asarray(goal_point, dtype=np.float64)
    found, tet = traverse_jit(coords, tets, adj, int(start_tet), goal, NOISE_FLOOR)
    return bool(found), int(tet)


def locate(x: float, y: float, z: float, grid: "Grid", start_tet: Optional[int] = None) -> int:
    """
    Find the tetrahedron containing (x, y, z).

    Strategy (in order):
        1. Octree-seeded ray-walk from nearest-node tet.
        2. Walk from each tet in the octree leaf.
        3. Brute-force scan of all tets.

    Parameters
    ----------
    x, y, z : float
        Query point coordinates.
    grid : Grid
    start_tet : int, optional
        Seed tet index for the first ray-walk attempt.

    Returns
    -------
    int
        Tet index containing the point, or -1 if not found.
    """
    goal = np.array([x, y, z], dtype=np.float64)
    coords, tets, adj = _arrays(grid)

    # ── 1. Octree-seeded start ────────────────────────────────────
    if start_tet is None and grid.octree is not None:
        near = grid.octree.search_nearest(x, y, z)
        if near is not None and near >= 0:
            start_tet = grid.adjPointTets[near]

    if start_tet is None:
        start_tet = 0

    found, tet = traverse_jit(coords, tets, adj, int(start_tet), goal, NOISE_FLOOR)
    if found:
        return int(tet)

    # ── 2. Try all tets around points in leaf node ────────────────
    if grid.octree is not None:
        leaf = grid.octree._find_leaf_node(x, y, z)
        candidates: List[int] = []
        if leaf and leaf.points:
            for pt in leaf.points:
                candidates.extend(grid.ball_of(pt))
        else:
            candidates = list(range(len(grid.tetrahedra) // 4))

        for t in candidates:
            found2, tet2 = traverse_jit(coords, tets, adj, int(t), goal, NOISE_FLOOR)
            if found2:
                return int(tet2)

    # ── 3. Brute-force fallback ───────────────────────────────────
    return int(brute_force_locate_jit(coords, tets, goal, NOISE_FLOOR))

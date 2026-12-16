"""
octree.py — Spatial index (3D point octree) over node coordinates.

Role in the engine
-------------------
Turns "which node is nearest to this point?" from an O(N_p) scan into an
O(log N_p) descent. Two clients depend on it: ``search.locate`` seeds its
barycentric ray-walk from the tet incident to the nearest node, and ``geom``'s
boundary projection uses nearest-node queries to find the surface/curve a point
belongs to. Built once from ``grid.coordinates`` (``build_point_octree``) and
stored as ``grid.octree``; it indexes point *indices*, sharing the grid's flat
coordinate array rather than copying it.

Method
------
A recursive 8-child (octant) tree. Each leaf holds up to ``capacity`` point
indices; when a leaf overflows it subdivides into eight children spanning the
octants of its bounding box. ``MAX_DEPTH`` caps recursion so a cluster of
coincident/near-coincident points cannot recurse forever. Nearest-neighbour
search descends to the query point's leaf, then widens to sibling octants as
needed to beat the current best distance.

``search_nearest`` returns an ``int`` (−1 when empty), so callers need no None-guard.

Classes:
    PointOctree — recursive octant tree; ``search_nearest(x,y,z) -> int``.
Functions:
    build_point_octree(grid) -> PointOctree
"""

from __future__ import annotations

from typing import TYPE_CHECKING, List, Optional, Tuple

if TYPE_CHECKING:
    from amac3d.mesh.grid import Grid

from amac3d.numerics.metric import unit_vec


class PointOctree:
    """
    3D point octree for efficient nearest-neighbour and ray queries.

    Each leaf holds up to *capacity* point indices.  When full the
    node subdivides into eight octant children.

    Attributes
    ----------
    bounds : tuple
        (min_x, min_y, min_z, max_x, max_y, max_z).
    capacity : int
        Max points per leaf (default 8).
    global_coordinates : list[float]
        Flat coordinate array [x0,y0,z0, ...] — shared, not copied.
    points : list[int]
        Point indices in this leaf.
    divided : bool
        True if this node has children.
    father : PointOctree | None
        Parent node.
    """

    __slots__ = (
        "bounds",
        "capacity",
        "depth",
        "global_coordinates",
        "points",
        "divided",
        "top_north_east",
        "top_north_west",
        "top_south_east",
        "top_south_west",
        "bottom_north_east",
        "bottom_north_west",
        "bottom_south_east",
        "bottom_south_west",
        "father",
    )

    MAX_DEPTH = 40  # safety cap against coincident-point recursion

    def __init__(
        self,
        bounds: Tuple[float, float, float, float, float, float],
        global_coordinates: List[float],
        capacity: int = 8,
        depth: int = 0,
    ) -> None:
        self.bounds = bounds
        self.capacity = capacity
        self.depth = depth
        self.global_coordinates = global_coordinates
        self.points: List[int] = []
        self.divided = False
        self.top_north_east: Optional[PointOctree] = None
        self.top_north_west: Optional[PointOctree] = None
        self.top_south_east: Optional[PointOctree] = None
        self.top_south_west: Optional[PointOctree] = None
        self.bottom_north_east: Optional[PointOctree] = None
        self.bottom_north_west: Optional[PointOctree] = None
        self.bottom_south_east: Optional[PointOctree] = None
        self.bottom_south_west: Optional[PointOctree] = None
        self.father: Optional[PointOctree] = None

    # ──────────────────── Containment ──────────────────────────────

    def _contains(self, x: float, y: float, z: float) -> bool:
        min_x, min_y, min_z, max_x, max_y, max_z = self.bounds
        return min_x <= x <= max_x and min_y <= y <= max_y and min_z <= z <= max_z

    # ──────────────────── Insertion ────────────────────────────────

    def insert(self, point: int) -> bool:
        """Insert point index; subdivide if leaf overflows capacity."""
        x = self.global_coordinates[point * 3]
        y = self.global_coordinates[point * 3 + 1]
        z = self.global_coordinates[point * 3 + 2]

        if not self._contains(x, y, z):
            return False

        if len(self.points) < self.capacity and not self.divided:
            self.points.append(point)
            return True

        # Safety cap: if we've subdivided too deep (coincident points),
        # just store the point here to avoid infinite recursion.
        if self.depth >= self.MAX_DEPTH:
            self.points.append(point)
            return True

        if not self.divided:
            self._subdivide()

        for child in self._children():
            if child.insert(point):
                return True

        # Fallback: point sits exactly on an octant boundary after
        # subdivision.  Store it in this node rather than dropping it.
        self.points.append(point)
        return True

    # ──────────────────── Subdivision ──────────────────────────────

    def _subdivide(self) -> None:
        min_x, min_y, min_z, max_x, max_y, max_z = self.bounds
        mid_x = 0.5 * (min_x + max_x)
        mid_y = 0.5 * (min_y + max_y)
        mid_z = 0.5 * (min_z + max_z)

        octants = [
            (min_x, min_y, min_z, mid_x, mid_y, mid_z),  # bottom_south_west
            (mid_x, min_y, min_z, max_x, mid_y, mid_z),  # bottom_south_east
            (min_x, mid_y, min_z, mid_x, max_y, mid_z),  # bottom_north_west
            (mid_x, mid_y, min_z, max_x, max_y, mid_z),  # bottom_north_east
            (min_x, min_y, mid_z, mid_x, mid_y, max_z),  # top_south_west
            (mid_x, min_y, mid_z, max_x, mid_y, max_z),  # top_south_east
            (min_x, mid_y, mid_z, mid_x, max_y, max_z),  # top_north_west
            (mid_x, mid_y, mid_z, max_x, max_y, max_z),  # top_north_east
        ]

        d1 = self.depth + 1
        self.bottom_south_west = PointOctree(octants[0], self.global_coordinates, self.capacity, d1)
        self.bottom_south_east = PointOctree(octants[1], self.global_coordinates, self.capacity, d1)
        self.bottom_north_west = PointOctree(octants[2], self.global_coordinates, self.capacity, d1)
        self.bottom_north_east = PointOctree(octants[3], self.global_coordinates, self.capacity, d1)
        self.top_south_west = PointOctree(octants[4], self.global_coordinates, self.capacity, d1)
        self.top_south_east = PointOctree(octants[5], self.global_coordinates, self.capacity, d1)
        self.top_north_west = PointOctree(octants[6], self.global_coordinates, self.capacity, d1)
        self.top_north_east = PointOctree(octants[7], self.global_coordinates, self.capacity, d1)

        for child in self._children():
            child.father = self

        self.divided = True

        for p in self.points:
            for child in self._children():
                if child.insert(p):
                    break
        self.points = []

    # ──────────────────── Children accessor ────────────────────────

    def _children(self) -> List["PointOctree"]:
        return [
            self.bottom_south_west,
            self.bottom_south_east,
            self.bottom_north_west,
            self.bottom_north_east,
            self.top_south_west,
            self.top_south_east,
            self.top_north_west,
            self.top_north_east,
        ]

    # ──────────────────── Leaf finder ──────────────────────────────

    def _find_leaf_node(self, x: float, y: float, z: float) -> Optional["PointOctree"]:
        """Recursively find the leaf node containing (x,y,z)."""
        if not self.divided:
            return self
        for child in self._children():
            if child._contains(x, y, z):
                result = child._find_leaf_node(x, y, z)
                if result:
                    return result
        return None

    # ──────────────────── Nearest neighbour ────────────────────────

    def _dist_to_bounds(self, x: float, y: float, z: float) -> float:
        """Squared distance from point to AABB."""
        min_x, min_y, min_z, max_x, max_y, max_z = self.bounds
        dx = max(min_x - x, 0.0, x - max_x)
        dy = max(min_y - y, 0.0, y - max_y)
        dz = max(min_z - z, 0.0, z - max_z)
        return dx * dx + dy * dy + dz * dz

    def _nearest_point(
        self, x: float, y: float, z: float, node: "PointOctree", min_dist: float, nearest: int
    ) -> Tuple[float, int]:
        if not node:
            return min_dist, nearest

        if node._dist_to_bounds(x, y, z) > min_dist:
            return min_dist, nearest

        for p in node.points:
            px = node.global_coordinates[p * 3]
            py = node.global_coordinates[p * 3 + 1]
            pz = node.global_coordinates[p * 3 + 2]
            d = (x - px) ** 2 + (y - py) ** 2 + (z - pz) ** 2
            if d < min_dist:
                min_dist = d
                nearest = p

        if node.divided:
            children = [(child, child._dist_to_bounds(x, y, z)) for child in node._children()]
            children.sort(key=lambda c: c[1])
            for child, _ in children:
                min_dist, nearest = self._nearest_point(x, y, z, child, min_dist, nearest)

        return min_dist, nearest

    def search_nearest(self, x: float, y: float, z: float) -> int:
        """
        Find the nearest point index to (x, y, z).

        FIX: Always returns ``int`` (never None).  Returns -1 if tree
        is empty.
        """
        min_dist = float("inf")
        nearest = -1
        min_dist, nearest = self._nearest_point(x, y, z, self, min_dist, nearest)
        return nearest

    # ────────────────── Ray query ──────────────────────────────────

    def closest_node_in_ray(
        self,
        point: List[float],
        direction: List[float],
        max_length: float = float("inf"),
    ) -> Optional["PointOctree"]:
        """
        Find the closest leaf node intersected by a ray.

        Parameters
        ----------
        point : [x, y, z]
        direction : [dx, dy, dz]  (will be normalised)
        max_length : float
        """
        d = unit_vec(direction)

        def _ray_box(pt, dr, bounds, ml):
            min_x, min_y, min_z, max_x, max_y, max_z = bounds

            def safe_div(num, den):
                if abs(den) < 1e-10:
                    return float("inf") if num > 0 else float("-inf")
                return num / den

            t1x = safe_div(min_x - pt[0], dr[0])
            t2x = safe_div(max_x - pt[0], dr[0])
            t1y = safe_div(min_y - pt[1], dr[1])
            t2y = safe_div(max_y - pt[1], dr[1])
            t1z = safe_div(min_z - pt[2], dr[2])
            t2z = safe_div(max_z - pt[2], dr[2])

            if t1x > t2x:
                t1x, t2x = t2x, t1x
            if t1y > t2y:
                t1y, t2y = t2y, t1y
            if t1z > t2z:
                t1z, t2z = t2z, t1z

            t_near = max(t1x, t1y, t1z)
            t_far = min(t2x, t2y, t2z)

            if t_near > t_far or t_far < 0 or t_near > ml:
                return False, float("inf")
            return True, max(0.0, t_near)

        def _find(node, best_dist, best_node):
            hit, dist = _ray_box(point, d, node.bounds, max_length)
            if not hit or dist > best_dist:
                return best_dist, best_node
            if not node.divided:
                if dist < best_dist and node.points:
                    return dist, node
                return best_dist, best_node
            children = []
            for child in node._children():
                if child:
                    h, cd = _ray_box(point, d, child.bounds, max_length)
                    if h and cd < best_dist:
                        children.append((child, cd))
            children.sort(key=lambda c: c[1])
            for child, _ in children:
                best_dist, best_node = _find(child, best_dist, best_node)
            return best_dist, best_node

        _, result = _find(self, float("inf"), None)
        return result

    # ──────────────── Children point collector ─────────────────────

    def children_points(self, out: List[int]) -> None:
        """Recursively collect all point indices from leaves."""
        if self.divided:
            for child in self._children():
                child.children_points(out)
        else:
            out.extend(self.points)


# ──────────────── Factory function ─────────────────────────────────


def build_point_octree(grid: "Grid") -> PointOctree:
    """
    Build a PointOctree from *grid* using its bounding box + padding.
    """
    pad = 0.01
    bounds = (
        grid.xMin - pad,
        grid.yMin - pad,
        grid.zMin - pad,
        grid.xMax + pad,
        grid.yMax + pad,
        grid.zMax + pad,
    )
    ot = PointOctree(bounds, grid.coordinates, capacity=8)
    n_pts = len(grid.coordinates) // 3
    for i in range(n_pts):
        ot.insert(i)
    return ot

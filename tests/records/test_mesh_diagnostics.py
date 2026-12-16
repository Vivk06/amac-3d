#!/usr/bin/env python3
"""
test_mesh_diagnostics.py — Unified unit tests for mesh diagnostics, orientation, cleaning, and intersection pairs.
"""

from __future__ import annotations

import ast
import contextlib
import io
import os
import sys
import tempfile
import time
import unittest

import numpy as np

from amac3d.mesh.grid import Grid
from amac3d.mesh.mesh_io import export_mesh
from amac3d.operators.collapse import collapse_pass

# ──────────────────────────────────────────────────────────────────────
# 1. Clean MSH File Utility
# ──────────────────────────────────────────────────────────────────────


def clean_msh_file(input_path: str, output_path: str) -> bool:
    print(f"Reading {input_path}...")
    if not os.path.exists(input_path):
        print(f"Error: {input_path} does not exist.")
        return False

    with open(input_path, "r") as f:
        lines = f.readlines()

    output_lines = []
    i = 0
    in_elements = False
    elements_header_idx = -1
    elements_data = []

    while i < len(lines):
        line = lines[i].strip()
        if line == "$Elements":
            in_elements = True
            output_lines.append(lines[i])
            elements_header_idx = len(output_lines)
            output_lines.append("")  # Placeholder for element count
            i += 2  # Skip "$Elements" and the element count line
            continue
        elif line == "$EndElements":
            in_elements = False
            seen_elements = set()
            cleaned_elements = []
            removed_duplicates = 0
            removed_degenerate = 0

            for elem in elements_data:
                parts = elem.split()
                if len(parts) < 3:
                    cleaned_elements.append(elem)
                    continue

                int(parts[0])  # validate the element id field
                elem_type = int(parts[1])
                num_tags = int(parts[2])

                nodes = list(map(int, parts[3 + num_tags :]))

                if len(set(nodes)) < len(nodes):
                    removed_degenerate += 1
                    continue

                key = (elem_type, tuple(sorted(nodes)))
                if key in seen_elements:
                    removed_duplicates += 1
                    continue

                seen_elements.add(key)
                cleaned_elements.append(elem)

            print(f"  Processed {len(elements_data)} elements.")
            print(
                f"  Removed {removed_duplicates} duplicate and {removed_degenerate} degenerate elements."
            )
            print(f"  Remaining: {len(cleaned_elements)} elements.")

            renumbered_lines = []
            for new_id, elem in enumerate(cleaned_elements, 1):
                parts = elem.split()
                parts[0] = str(new_id)
                renumbered_lines.append(" ".join(parts) + "\n")

            output_lines[elements_header_idx] = f"{len(cleaned_elements)}\n"
            output_lines.extend(renumbered_lines)
            output_lines.append("$EndElements\n")

            elements_data = []
            i += 1
            continue

        if in_elements:
            if line:
                elements_data.append(line)
        else:
            output_lines.append(lines[i])
        i += 1

    with open(output_path, "w") as f:
        f.writelines(output_lines)

    print(f"Cleaned mesh written to: {output_path}\n")
    return True


# ──────────────────────────────────────────────────────────────────────
# 2. Reorient MSH File Utility
# ──────────────────────────────────────────────────────────────────────


def reorient_msh(input_path: str, output_path: str) -> bool:
    print(f"Loading and re-orienting: {input_path}")
    if not os.path.exists(input_path):
        print(f"Error: {input_path} does not exist.")
        return False

    with open(input_path, "r") as f:
        lines = f.readlines()

    nodes = {}
    tetrahedra = []

    i = 0
    while i < len(lines):
        line = lines[i].strip()
        if line == "$Nodes":
            n_nodes = int(lines[i + 1].strip())
            i += 2
            for _ in range(n_nodes):
                parts = lines[i].strip().split()
                node_id = int(parts[0])
                coords = list(map(float, parts[1:4]))
                nodes[node_id] = coords
                i += 1
            continue
        elif line == "$Elements":
            n_elems = int(lines[i + 1].strip())
            i += 2
            for _ in range(n_elems):
                parts = lines[i].strip().split()
                etype = int(parts[1])
                num_tags = int(parts[2])
                node_list = list(map(int, parts[3 + num_tags :]))
                if etype == 4:  # Tetrahedron
                    tetrahedra.append(node_list)
                i += 1
            continue
        i += 1

    referenced_node_ids = set()
    for tet in tetrahedra:
        referenced_node_ids.update(tet)

    sorted_node_ids = sorted([nid for nid in nodes.keys() if nid in referenced_node_ids])
    node_id_map = {old_id: new_id for new_id, old_id in enumerate(sorted_node_ids)}

    flat_points = []
    for node_id in sorted_node_ids:
        flat_points.extend(nodes[node_id])

    flat_tets = []
    for tet in tetrahedra:
        flat_tets.extend([node_id_map[v] for v in tet])

    mesh_obj = {"points": flat_points, "tetrahedra": flat_tets, "edgeSegments": []}

    grid = Grid(mesh_obj)
    export_mesh(grid, output_path.replace(".msh", ""), "msh")
    print(f"Successfully reoriented and saved to: {output_path}")
    return True


# ──────────────────────────────────────────────────────────────────────
# 3. Intersect Utilities & Diagnosis
# ──────────────────────────────────────────────────────────────────────


def signed_volume(a, b, c, d):
    bx, by, bz = b[0] - a[0], b[1] - a[1], b[2] - a[2]
    cx, cy, cz = c[0] - a[0], c[1] - a[1], c[2] - a[2]
    dx, dy, dz = d[0] - a[0], d[1] - a[1], d[2] - a[2]

    cross_x = cy * dz - cz * dy
    cross_y = cz * dx - cx * dz
    cross_z = cx * dy - cy * dx

    return (bx * cross_x + by * cross_y + bz * cross_z) / 6.0


def segment_triangle_intersect(p0, p1, a, b, c, epsilon=1e-7):
    ex, ey, ez = p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]
    e1x, e1y, e1z = b[0] - a[0], b[1] - a[1], b[2] - a[2]
    e2x, e2y, e2z = c[0] - a[0], c[1] - a[1], c[2] - a[2]
    tx, ty, tz = p0[0] - a[0], p0[1] - a[1], p0[2] - a[2]

    px = ey * e2z - ez * e2y
    py = ez * e2x - ex * e2z
    pz = ex * e2y - ey * e2x

    D = e1x * px + e1y * py + e1z * pz

    if abs(D) < 1e-12:
        return False

    invD = 1.0 / D
    u = (tx * px + ty * py + tz * pz) * invD
    if u < epsilon or u > 1.0 - epsilon:
        return False

    qx = ty * e1z - tz * e1y
    qy = tz * e1x - tx * e1z
    qz = tx * e1y - ty * e1x

    v = (ex * qx + ey * qy + ez * qz) * invD
    if v < epsilon or u + v > 1.0 - epsilon:
        return False

    t = (e2x * qx + e2y * qy + e2z * qz) * invD
    if t < epsilon or t > 1.0 - epsilon:
        return False

    return True


def segment_triangle_intersect_debug(p0, p1, a, b, c, epsilon=1e-7):
    E = p1 - p0
    E1 = b - a
    E2 = c - a
    T_vec = p0 - a
    P_vec = np.cross(E, E2)
    D = np.dot(E1, P_vec)

    if abs(D) < 1e-12:
        return False, "Parallel"

    invD = 1.0 / D
    u = np.dot(T_vec, P_vec) * invD
    if u < epsilon or u > 1.0 - epsilon:
        return False, f"u={u:.4e} out of bounds"

    Q_vec = np.cross(T_vec, E1)
    v = np.dot(E, Q_vec) * invD
    if v < epsilon or u + v > 1.0 - epsilon:
        return False, f"v={v:.4e} or u+v={u + v:.4e} out of bounds"

    t = np.dot(E2, Q_vec) * invD
    if t < epsilon or t > 1.0 - epsilon:
        return False, f"t={t:.4e} out of bounds"

    return True, f"Intersect at t={t:.4f}, u={u:.4f}, v={v:.4f}"


def point_in_tet(p, a, b, c, d, epsilon=1e-7):
    v_total = signed_volume(a, b, c, d)
    if abs(v_total) < 1e-12:
        return False

    v0 = signed_volume(p, b, c, d)
    v1 = signed_volume(a, p, c, d)
    v2 = signed_volume(a, b, p, d)
    v3 = signed_volume(a, b, c, p)

    sign = 1.0 if v_total > 0 else -1.0
    for v in (v0, v1, v2, v3):
        if v * sign < epsilon:
            return False
    return True


def parse_msh(path):
    nodes = {}
    tetrahedra = []

    with open(path, "r") as f:
        lines = f.readlines()

    i = 0
    while i < len(lines):
        line = lines[i].strip()
        if line == "$Nodes":
            n_nodes = int(lines[i + 1].strip())
            i += 2
            for _ in range(n_nodes):
                parts = lines[i].strip().split()
                node_id = int(parts[0])
                coords = [float(parts[1]), float(parts[2]), float(parts[3])]
                nodes[node_id] = coords
                i += 1
            continue
        elif line == "$Elements":
            n_elems = int(lines[i + 1].strip())
            i += 2
            for _ in range(n_elems):
                parts = lines[i].strip().split()
                etype = int(parts[1])
                num_tags = int(parts[2])
                node_list = list(map(int, parts[3 + num_tags :]))
                if etype == 4:  # Tetrahedron
                    tetrahedra.append(node_list)
                i += 1
            continue
        i += 1
    return nodes, tetrahedra


def parse_vol(path):
    nodes = {}
    tetrahedra = []

    with open(path, "r") as f:
        raw_lines = [line.strip().split() for line in f]

    i = 0
    while i < len(raw_lines):
        line = raw_lines[i]
        if not line:
            i += 1
            continue
        if line[0] == "points":
            n = int(raw_lines[i + 1][0])
            for j in range(i + 2, i + 2 + n):
                x, y, z = float(raw_lines[j][0]), float(raw_lines[j][1]), float(raw_lines[j][2])
                nodes[j - i - 1] = [x, y, z]
            i += 2 + n
        elif line[0] == "volumeelements":
            n = int(raw_lines[i + 1][0])
            for j in range(i + 2, i + 2 + n):
                if int(raw_lines[j][1]) == 4:
                    a = int(raw_lines[j][2])
                    b = int(raw_lines[j][3])
                    c = int(raw_lines[j][4])
                    d = int(raw_lines[j][5])
                    tetrahedra.append([a, b, c, d])
            i += 2 + n
        else:
            i += 1
    return nodes, tetrahedra


def diagnose_mesh(path, limit=100):
    t_start = time.perf_counter()
    if path.endswith(".msh"):
        nodes, tets = parse_msh(path)
    elif path.endswith(".vol"):
        nodes, tets = parse_vol(path)
    else:
        print(f"Error: Unknown file format for {path}")
        return -1

    n_tets = len(tets)
    print(f"Loaded {len(nodes)} nodes and {n_tets} tetrahedra.")
    if n_tets == 0:
        print("No tetrahedra found.")
        return 0

    aabbs = []
    box_sizes = []
    for idx, tet in enumerate(tets):
        pts = [nodes[v] for v in tet]
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        zs = [p[2] for p in pts]
        min_c = (min(xs), min(ys), min(zs))
        max_c = (max(xs), max(ys), max(zs))
        aabbs.append((min_c, max_c))
        box_sizes.append(max_c[0] - min_c[0])
        box_sizes.append(max_c[1] - min_c[1])
        box_sizes.append(max_c[2] - min_c[2])

    cell_size = np.mean(box_sizes) * 1.0

    grid = {}
    for idx, (min_coords, max_coords) in enumerate(aabbs):
        min_cell_x = int(min_coords[0] // cell_size)
        max_cell_x = int(max_coords[0] // cell_size)
        min_cell_y = int(min_coords[1] // cell_size)
        max_cell_y = int(max_coords[1] // cell_size)
        min_cell_z = int(min_coords[2] // cell_size)
        max_cell_z = int(max_coords[2] // cell_size)

        for ix in range(min_cell_x, max_cell_x + 1):
            for iy in range(min_cell_y, max_cell_y + 1):
                for iz in range(min_cell_z, max_cell_z + 1):
                    key = (ix, iy, iz)
                    if key not in grid:
                        grid[key] = []
                    grid[key].append(idx)

    intersections = []
    checked = 0
    t_check_start = time.perf_counter()

    cell_idx = 0
    limit_reached = False

    for key, cell_tets in grid.items():
        if limit_reached:
            break

        cell_idx += 1
        if len(cell_tets) < 2:
            continue

        sorted_tets = sorted(cell_tets, key=lambda t: aabbs[t][0][0])

        kx, ky, kz = key
        for i in range(len(sorted_tets)):
            if len(intersections) >= limit:
                limit_reached = True
                break

            t1 = sorted_tets[i]
            (min1_x, min1_y, min1_z), (max1_x, max1_y, max1_z) = aabbs[t1]

            for j in range(i + 1, len(sorted_tets)):
                t2 = sorted_tets[j]
                (min2_x, min2_y, min2_z), (max2_x, max2_y, max2_z) = aabbs[t2]

                if min2_x > max1_x:
                    break

                if min1_y > max2_y or min2_y > max1_y or min1_z > max2_z or min2_z > max1_z:
                    continue

                ix_min = int(max(min1_x, min2_x) // cell_size)
                iy_min = int(max(min1_y, min2_y) // cell_size)
                iz_min = int(max(min1_z, min2_z) // cell_size)

                if kx != ix_min or ky != iy_min or kz != iz_min:
                    continue

                checked += 1
                tet1 = tets[t1]
                tet2 = tets[t2]

                shared_verts = set(tet1).intersection(tet2)
                if len(shared_verts) == 4:
                    intersections.append((t1, t2, "Duplicate elements"))
                    continue

                pts1 = [nodes[v] for v in tet1]
                pts2 = [nodes[v] for v in tet2]

                edges1 = [
                    (pts1[0], pts1[1]),
                    (pts1[0], pts1[2]),
                    (pts1[0], pts1[3]),
                    (pts1[1], pts1[2]),
                    (pts1[1], pts1[3]),
                    (pts1[2], pts1[3]),
                ]
                faces2 = [
                    (pts2[1], pts2[2], pts2[3]),
                    (pts2[0], pts2[2], pts2[3]),
                    (pts2[0], pts2[1], pts2[3]),
                    (pts2[0], pts2[1], pts2[2]),
                ]

                intersect = False
                for p0, p1 in edges1:
                    for fa, fb, fc in faces2:
                        if segment_triangle_intersect(p0, p1, fa, fb, fc):
                            intersections.append((t1, t2, "Edge-Face intersection"))
                            intersect = True
                            break
                    if intersect:
                        break

                if intersect:
                    continue

                edges2 = [
                    (pts2[0], pts2[1]),
                    (pts2[0], pts2[2]),
                    (pts2[0], pts2[3]),
                    (pts2[1], pts2[2]),
                    (pts2[1], pts2[3]),
                    (pts2[2], pts2[3]),
                ]
                faces1 = [
                    (pts1[1], pts1[2], pts1[3]),
                    (pts1[0], pts1[2], pts1[3]),
                    (pts1[0], pts1[1], pts1[3]),
                    (pts1[0], pts1[1], pts1[2]),
                ]

                for p0, p1 in edges2:
                    for fa, fb, fc in faces1:
                        if segment_triangle_intersect(p0, p1, fa, fb, fc):
                            intersections.append((t1, t2, "Edge-Face intersection"))
                            intersect = True
                            break
                    if intersect:
                        break

                if intersect:
                    continue

                c1 = [(pts1[0][k] + pts1[1][k] + pts1[2][k] + pts1[3][k]) / 4.0 for k in range(3)]
                if point_in_tet(c1, pts2[0], pts2[1], pts2[2], pts2[3]):
                    intersections.append((t1, t2, "Volume containment"))
                    continue

                c2 = [(pts2[0][k] + pts2[1][k] + pts2[2][k] + pts2[3][k]) / 4.0 for k in range(3)]
                if point_in_tet(c2, pts1[0], pts1[1], pts1[2], pts1[3]):
                    intersections.append((t1, t2, "Volume containment"))
                    continue

    t_end = time.perf_counter()
    print(f"\nChecked {checked} pairs in {t_end - t_check_start:.2f} seconds.")
    print(f"Total diagnostic time: {t_end - t_start:.2f} seconds.")
    return len(intersections)


def run_debug_pair():
    # Node coordinates
    nodes = {
        114: np.array([0.8960398001979548, 0.11520028962375282, 0.3855411464001847]),
        3726: np.array([0.9305155034896943, 0.05473629785552002, 0.4122172806059337]),
        3788: np.array([0.9112065895749862, 0.0801690422765065, 0.4790513476725678]),
        3384: np.array([0.9452433894503547, 0.10990833466850652, 0.3822269588144048]),
        3071: np.array([0.9223277269243222, 0.1360525151525267, 0.41943979274634224]),
    }

    t1 = [114, 3726, 3788, 3384]
    t2 = [3726, 3071, 3788, 114]

    pts1 = [nodes[v] for v in t1]
    pts2 = [nodes[v] for v in t2]

    edges1 = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
    faces2 = [(1, 2, 3), (0, 2, 3), (0, 1, 3), (0, 1, 2)]

    results = []
    print("--- Edges of Tet1 vs Faces of Tet2 ---")
    for e_idx, (e0, e1) in enumerate(edges1):
        p0, p1 = pts1[e0], pts1[e1]
        for f_idx, (f0, f1, f2) in enumerate(faces2):
            fa, fb, fc = pts2[f0], pts2[f1], pts2[f2]
            res, msg = segment_triangle_intersect_debug(p0, p1, fa, fb, fc)
            print(f"Edge {t1[e0]}-{t1[e1]} vs Face ({t2[f0]},{t2[f1]},{t2[f2]}): {res} -> {msg}")
            results.append((res, msg))
    return results


# ──────────────────────────────────────────────────────────────────────
# 4. Unittest Suite
# ──────────────────────────────────────────────────────────────────────


class TestUnifiedMeshDiagnostics(unittest.TestCase):
    def test_clean_msh_file(self):
        # Create a dummy Gmsh file with duplicate and degenerate elements
        dummy_content = """$MeshFormat
2.2 0 8
$EndMeshFormat
$Nodes
5
1 0.0 0.0 0.0
2 1.0 0.0 0.0
3 0.0 1.0 0.0
4 0.0 0.0 1.0
5 0.0 0.0 -1.0
$EndNodes
$Elements
3
1 4 2 0 1 1 2 3 4
2 4 2 0 1 1 2 3 5
3 4 2 0 1 4 3 2 1
$EndElements
"""
        with tempfile.TemporaryDirectory() as tmpdir:
            input_path = os.path.join(tmpdir, "input.msh")
            output_path = os.path.join(tmpdir, "output.msh")

            with open(input_path, "w") as f:
                f.write(dummy_content)

            success = clean_msh_file(input_path, output_path)
            self.assertTrue(success)

            # Read output and verify
            with open(output_path, "r") as f:
                lines = f.readlines()

            elements_section = False
            elem_lines = []
            for line in lines:
                line = line.strip()
                if line == "$Elements":
                    elements_section = True
                    continue
                if line == "$EndElements":
                    elements_section = False
                    continue
                if elements_section:
                    elem_lines.append(line)

            # The count should be 2 (since the third element is a duplicate of the first)
            self.assertEqual(elem_lines[0], "2")
            self.assertEqual(elem_lines[1].split()[0], "1")
            self.assertEqual(elem_lines[2].split()[0], "2")

    def test_no_intersections(self):
        dummy_content = """$MeshFormat
2.2 0 8
$EndMeshFormat
$Nodes
5
1 0.0 0.0 0.0
2 1.0 0.0 0.0
3 0.0 1.0 0.0
4 0.0 0.0 1.0
5 0.0 0.0 -1.0
$EndNodes
$Elements
2
1 4 2 0 1 1 2 3 4
2 4 2 0 1 1 2 3 5
$EndElements
"""
        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "test.msh")
            with open(path, "w") as f:
                f.write(dummy_content)

            n_intersections = diagnose_mesh(path)
            self.assertEqual(n_intersections, 0)

    # ── collapse_pass rejection-counter instrumentation ───────────────
    _REJECT_KEYS = {
        "dead_or_out_of_bounds",
        "no_removal_flag",
        "boundary_hierarchy",
        "link_condition",
        "collapse_tet_quality",
        "collapse_len_quality",
        "length_reverify",
    }

    @staticmethod
    def _make_short_edge_grid():
        """Tiny 2-tet grid sharing face (a,b,c) with one short edge (a,b)."""
        points = [
            0.0,
            0.0,
            0.0,  # 0: a
            0.1,
            0.0,
            0.0,  # 1: b — close to a → short edge
            0.05,
            1.0,
            0.0,  # 2: c
            0.05,
            0.3,
            1.0,  # 3: d
            0.05,
            0.3,
            -1.0,  # 4: e
        ]
        tets = [0, 1, 2, 3, 0, 1, 2, 4]
        grid = Grid({"points": points, "tetrahedra": tets, "edgeSegments": []})
        n_pts = len(grid.coordinates) // 3
        grid.metricMesh = np.array([1.0, 0.0, 0.0, 1.0, 0.0, 1.0] * n_pts, dtype=np.float64)
        grid.metricLog = grid._assign_node_metric_log()
        return grid

    @staticmethod
    def _parse_breakdown(stdout_text):
        for line in stdout_text.splitlines():
            marker = "Collapse rejection breakdown:"
            if marker in line:
                return ast.literal_eval(line.split(marker, 1)[1].strip())
        return None

    def test_rejection_counters_present(self):
        grid = self._make_short_edge_grid()
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            n = collapse_pass(grid, show_rejections=True)
        out = buf.getvalue()
        self.assertIsInstance(n, int)
        self.assertIn("Collapse rejection breakdown", out)

    def test_rejection_counters_quiet_by_default(self):
        """Without show_rejections the breakdown print is suppressed."""
        grid = self._make_short_edge_grid()
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            collapse_pass(grid)
        self.assertNotIn("Collapse rejection breakdown", buf.getvalue())

    def test_rejection_counters_sum(self):
        grid = self._make_short_edge_grid()
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            collapse_pass(grid, show_rejections=True)
        breakdown = self._parse_breakdown(buf.getvalue())
        self.assertIsNotNone(breakdown)
        self.assertEqual(set(breakdown.keys()), self._REJECT_KEYS)
        self.assertGreaterEqual(sum(breakdown.values()), 0)


if __name__ == "__main__":
    if len(sys.argv) > 1 and not sys.argv[1].startswith("-"):
        # Check CLI action
        cmd = sys.argv[1]
        if cmd == "clean":
            in_file = sys.argv[2]
            out_file = sys.argv[3] if len(sys.argv) > 3 else in_file.replace(".msh", "_cleaned.msh")
            clean_msh_file(in_file, out_file)
        elif cmd == "reorient":
            in_file = sys.argv[2]
            out_file = sys.argv[3] if len(sys.argv) > 3 else in_file
            reorient_msh(in_file, out_file)
        elif cmd == "diagnose":
            in_file = sys.argv[2]
            limit = int(sys.argv[3]) if len(sys.argv) > 3 else 100
            diagnose_mesh(in_file, limit)
        elif cmd == "debug_pair":
            run_debug_pair()
        else:
            print(f"Unknown command: {cmd}")
            print(
                "Usage: python3 test_mesh_diagnostics.py [clean|reorient|diagnose|debug_pair] ..."
            )
    else:
        unittest.main()

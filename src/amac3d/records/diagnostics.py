"""
diagnostics.py — Adaptation statistics, histograms, and convergence tracking.

Role in the engine
-------------------
The engine's instrumentation layer. After each outer pass, ``adapt`` asks this
module to measure the mesh — the edge-length distribution, the element-quality
distribution, the flat-tet count, and the node-classification breakdown — and
``AdaptationTracker`` accumulates those per-iteration records, prints the
human-readable summary, writes ``adaptation_history.json``, and emits the
convergence-plateau *warning*. It is purely observational: it reads the grid and
the metric, never mutates them.

Math / what "healthy" means
---------------------------
Edge length uses the same Riemannian ℓ_M as the operators (``length_in_metric``),
binned around the quasi-unit band:
    fraction_short      : ℓ_M < 1/√2   (want small — collapse target)
    fraction_conforming : ℓ_M ∈ [1/√2, √2]   (want > 95%)
    fraction_long       : ℓ_M > √2     (want small — split target)
Quality uses the Knupp ``tet_quality`` (want mean Q > 0.3, none < 0.01).
``count_flat_tets`` counts flat tets (``tet_is_flat``) for the per-iteration QC line.

Convergence warning (not termination)
-------------------------------------
``print_final_report`` inspects the recorded history and prints a warning when the
conforming-% plateaus across iterations. This is advisory only — it does **not**
stop ``adapt``'s loop; ``adapt`` terminates early on its own convergence
criterion (min/max edge-length extremes stable), with ``iterations`` as a cap.

Provides:
  - compute_edge_lengths: 10-bin histogram, statistics, and conforming fractions.
  - compute_element_qualities: 11-bin quality histogram and statistics.
  - count_flat_tets: non-raising check of flat/degenerate tetrahedra.
  - count_node_classifications: interior/surface/ridge/corner breakdown.
  - print_histogram: text-based console print of distribution bins.
  - IterationRecord: dataclass container of iteration statistics.
  - AdaptationTracker: historical record aggregator with JSON export.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, Dict, List

import numpy as np

if TYPE_CHECKING:
    from amac3d.mesh.grid import Grid

from amac3d.base.kernels import (
    complexity_jit,
    dihedral_angles_jit,
    flat_tet_mask_jit,
    ma_weights_jit,
    tet_qualities_jit,
)
from amac3d.numerics.metric import NOISE_FLOOR, exp_metric_batch, length_in_metric, volume_abs
from amac3d.topology.cavity import collect_edges

# ── Serial reference implementations ───────────────────────────────


def _compute_edge_lengths_serial(grid, edges=None):
    if edges is None:
        edges = collect_edges(grid)
    lengths = []

    for u, v in edges:
        m1 = grid.metricMesh[u * 6 : u * 6 + 6]
        m2 = grid.metricMesh[v * 6 : v * 6 + 6]
        p1 = grid.coordinates[u * 3 : u * 3 + 3]
        p2 = grid.coordinates[v * 3 : v * 3 + 3]
        l_eff = length_in_metric(m1, m2, p1, p2)
        lengths.append(l_eff)

    return _build_edge_length_result(lengths)


def _compute_element_qualities_serial(grid):
    tets = grid.tetrahedra
    qualities = tet_qualities_jit(grid.coordinates, tets, grid.metricMesh).tolist()

    live = np.flatnonzero(tets[0::4] != -1)
    verts = tets.reshape(-1, 4)[live]
    ml = grid.metricLog.reshape(-1, 6)
    mk_log = (ml[verts[:, 0]] + ml[verts[:, 1]] + ml[verts[:, 2]] + ml[verts[:, 3]]) / 4.0
    mk_all = exp_metric_batch(mk_log)
    w = ma_weights_jit(grid.coordinates, tets, live, mk_all)
    ma_weights = list(w[~np.isinf(w)])

    return _build_quality_result(qualities, ma_weights)


def _count_flat_tets_serial(grid):
    return len(flat_tet_indices(grid))


# ── Result builders (shared by serial and parallel paths) ───────────


def _build_edge_length_result(lengths):
    n = len(lengths)
    if n == 0:
        return {
            "values": [],
            "count": 0,
            "min": 0.0,
            "max": 0.0,
            "mean": 0.0,
            "std": 0.0,
            "histogram": {},
            "fraction_short": 0.0,
            "fraction_conforming": 0.0,
            "fraction_long": 0.0,
        }

    lengths_arr = np.array(lengths)
    val_min = float(np.min(lengths_arr))
    val_max = float(np.max(lengths_arr))
    val_mean = float(np.mean(lengths_arr))
    val_std = float(np.std(lengths_arr))

    bins_definition = [
        ("[0.000, 0.250)", lambda x: 0.0 <= x < 0.25),
        ("[0.250, 0.500)", lambda x: 0.25 <= x < 0.50),
        ("[0.500, 0.707)", lambda x: 0.50 <= x < 0.7071067811865475),
        ("[0.707, 0.900)", lambda x: 0.7071067811865475 <= x < 0.90),
        ("[0.900, 1.100)", lambda x: 0.90 <= x < 1.10),
        ("[1.100, 1.414)", lambda x: 1.10 <= x < 1.4142135623730951),
        ("[1.414, 2.000)", lambda x: 1.4142135623730951 <= x < 2.00),
        ("[2.000, 3.000)", lambda x: 2.00 <= x < 3.00),
        ("[3.000, 5.000)", lambda x: 3.00 <= x < 5.00),
        ("[5.000,   inf)", lambda x: x >= 5.00),
    ]

    hist_counts = {name: 0 for name, _ in bins_definition}
    for val in lengths:
        for name, cond in bins_definition:
            if cond(val):
                hist_counts[name] += 1
                break

    collapse_limit = 1.0 / math.sqrt(2.0)
    split_limit = math.sqrt(2.0)

    short_count = sum(1 for x in lengths if x < collapse_limit)
    long_count = sum(1 for x in lengths if x > split_limit)
    conforming_count = n - short_count - long_count

    return {
        "values": lengths,
        "count": n,
        "min": val_min,
        "max": val_max,
        "mean": val_mean,
        "std": val_std,
        "histogram": hist_counts,
        "fraction_short": float(short_count / n),
        "fraction_conforming": float(conforming_count / n),
        "fraction_long": float(long_count / n),
    }


def _build_quality_result(qualities, ma_weights):
    inf = float("inf")
    n = len(qualities)
    if n == 0:
        return {
            "values": [],
            "count": 0,
            "min": 0.0,
            "max": 0.0,
            "mean": 0.0,
            "std": 0.0,
            "histogram": {},
            "fraction_below_0001": 0.0,
            "fraction_above_05": 0.0,
            "marcum_alauzet_max": inf,
            "marcum_alauzet_mean": inf,
        }

    qualities_arr = np.array(qualities)
    val_min = float(np.min(qualities_arr))
    val_max = float(np.max(qualities_arr))
    val_mean = float(np.mean(qualities_arr))
    val_std = float(np.std(qualities_arr))

    bins_definition = [
        ("[0.00, 0.01)", lambda x: 0.0 <= x < 0.01),
        ("[0.01, 0.10)", lambda x: 0.01 <= x < 0.10),
        ("[0.10, 0.20)", lambda x: 0.10 <= x < 0.20),
        ("[0.20, 0.30)", lambda x: 0.20 <= x < 0.30),
        ("[0.30, 0.40)", lambda x: 0.30 <= x < 0.40),
        ("[0.40, 0.50)", lambda x: 0.40 <= x < 0.50),
        ("[0.50, 0.60)", lambda x: 0.50 <= x < 0.60),
        ("[0.60, 0.70)", lambda x: 0.60 <= x < 0.70),
        ("[0.70, 0.80)", lambda x: 0.70 <= x < 0.80),
        ("[0.80, 0.90)", lambda x: 0.80 <= x < 0.90),
        ("[0.90, 1.00]", lambda x: x >= 0.90),
    ]

    hist_counts = {name: 0 for name, _ in bins_definition}
    for val in qualities:
        for name, cond in bins_definition:
            if cond(val):
                hist_counts[name] += 1
                break

    below_0001 = sum(1 for x in qualities if x < 0.001)
    above_05 = sum(1 for x in qualities if x >= 0.5)

    if ma_weights:
        ma_max = max(ma_weights)
        ma_mean = sum(ma_weights) / len(ma_weights)
    else:
        ma_max = inf
        ma_mean = inf

    return {
        "values": qualities,
        "count": n,
        "min": val_min,
        "max": val_max,
        "mean": val_mean,
        "std": val_std,
        "histogram": hist_counts,
        "fraction_below_0001": float(below_0001 / n),
        "fraction_above_05": float(above_05 / n),
        "marcum_alauzet_max": ma_max,
        "marcum_alauzet_mean": ma_mean,
    }


# ── Public dispatchers ──────────────────────────────────────────────


def compute_edge_lengths(grid: Grid) -> dict:
    """
    Collect all unique edges, compute their continuous metric lengths,
    and bin them into 10 categories with statistical summary.

    Results are memoised on ``grid._mesh_version`` — a single cached entry
    is overwritten on each recomputation, so memory is bounded.
    """
    cache = grid._diag_cache
    ver = grid._mesh_version
    cached = cache.get("edge_lengths")
    if cached is not None and cached[0] == ver:
        return cached[1]

    result = _compute_edge_lengths_serial(grid)

    cache["edge_lengths"] = (ver, result)
    return result


def compute_element_qualities(grid: Grid) -> dict:
    """
    Compute tet quality for all active tets using normalised determinant.
    Bins qualities in [0, 1] into 11 categories with statistical summary.
    Also computes Marcum-Alauzet edge-weight stats per element.

    Results are memoised on ``grid._mesh_version`` — a single cached entry
    is overwritten on each recomputation, so memory is bounded.
    """
    cache = grid._diag_cache
    ver = grid._mesh_version
    cached = cache.get("element_qualities")
    if cached is not None and cached[0] == ver:
        return cached[1]

    result = _compute_element_qualities_serial(grid)

    cache["element_qualities"] = (ver, result)
    return result


def min_element_quality(grid: Grid) -> float:
    """Return the minimum positive Knupp tet quality, skipping Marcum-Alauzet.

    This is the fast path for the annealed floor ``q_a`` in ``adapt._anneal_parameters``,
    which only needs min(q); it skips the Marcum-Alauzet stack that
    ``compute_element_qualities`` evaluates on every tet.
    """
    qualities = tet_qualities_jit(grid.coordinates, grid.tetrahedra, grid.metricMesh)
    worst = float("inf")

    for q in qualities.tolist():
        if 0.0 < q < worst:
            worst = q

    return worst if worst < float("inf") else 0.0


def compute_complexity(grid: Grid) -> float:
    """
    Continuous-mesh complexity C = Σ_tets Σ_nodes √det(M_node) · V/4
    (NASA Refine ``ref_adapt_parameter``).

    C is the node budget the metric field implies: a metric-conforming
    quasi-unit mesh has nodes/C ≈ O(1). Refine throttles splitting when
    nodes/C > 3 (node-count overshoot); here it is reported per iteration
    so over/under-resolution relative to the metric is visible.
    """
    return complexity_jit(grid.coordinates, grid.tetrahedra, grid.metricMesh, grid.dead_mask)


def tet_is_flat(grid: Grid, t: int) -> bool:
    """
    Flatness predicate for a single tet index: normalised determinant
    det / max(edge_length²) ≤ 1e-15. Dead tets and tets with dead
    vertices are not flat.
    """
    coords = grid.coordinates
    tets = grid.tetrahedra
    EPSILON = 1e-15

    i = 4 * t
    a_idx, b_idx, c_idx, d_idx = tets[i], tets[i + 1], tets[i + 2], tets[i + 3]
    if a_idx == -1:
        return False

    if (
        grid.dead_mask[a_idx]
        or grid.dead_mask[b_idx]
        or grid.dead_mask[c_idx]
        or grid.dead_mask[d_idx]
    ):
        return False

    a = coords[a_idx * 3 : a_idx * 3 + 3]
    b = coords[b_idx * 3 : b_idx * 3 + 3]
    c = coords[c_idx * 3 : c_idx * 3 + 3]
    d = coords[d_idx * 3 : d_idx * 3 + 3]

    vol = volume_abs(a, b, c, d)
    det_val = 6.0 * vol

    edges = [
        sum((a[k] - b[k]) ** 2 for k in range(3)),
        sum((b[k] - c[k]) ** 2 for k in range(3)),
        sum((c[k] - a[k]) ** 2 for k in range(3)),
        sum((a[k] - d[k]) ** 2 for k in range(3)),
        sum((b[k] - d[k]) ** 2 for k in range(3)),
        sum((c[k] - d[k]) ** 2 for k in range(3)),
    ]
    max_edge_sq = max(edges)
    if max_edge_sq < NOISE_FLOOR:
        return True

    return det_val / max_edge_sq <= EPSILON


def flat_tet_indices(grid: Grid) -> list:
    """
    Indices of all flat (nearly co-planar) tetrahedra, for targeted repair.
    """
    return np.flatnonzero(
        flat_tet_mask_jit(grid.coordinates, grid.tetrahedra, grid.dead_mask)
    ).tolist()


def count_flat_tets(grid: Grid) -> int:
    """
    Check for flat (nearly co-planar) tetrahedra without raising.
    """
    return len(flat_tet_indices(grid))


def physical_space_dihedral_angles(grid: Grid) -> np.ndarray:
    """All 6 dihedral angles (degrees) of every active tet, in physical space."""
    coords = np.asarray(grid.coordinates, dtype=np.float64)
    tets = grid.tetrahedra
    angles = []
    for t in range(len(tets) // 4):
        n0, n1, n2, n3 = (int(tets[4 * t + k]) for k in range(4))
        if n0 == -1:
            continue
        angles.append(dihedral_angles_jit(coords, n0, n1, n2, n3))
    return np.degrees(np.concatenate(angles)) if angles else np.empty(0)


def metric_space_dihedral_angles(grid: Grid) -> np.ndarray:
    """All 6 dihedral angles (degrees) of every active tet, after the mean-metric transform."""
    coords = np.asarray(grid.coordinates, dtype=np.float64)
    metrics = np.asarray(grid.metricMesh, dtype=np.float64)
    tets = grid.tetrahedra
    angles = []
    for t in range(len(tets) // 4):
        verts = [int(tets[4 * t + k]) for k in range(4)]
        if verts[0] == -1:
            continue
        m = sum(metrics[v * 6 : v * 6 + 6] for v in verts) / 4.0
        mat = np.array([[m[0], m[1], m[2]], [m[1], m[3], m[4]], [m[2], m[4], m[5]]])
        w, vec = np.linalg.eigh(mat)
        m_sqrt = vec @ np.diag(np.sqrt(np.clip(w, 0.0, None))) @ vec.T
        pts = np.array([coords[v * 3 : v * 3 + 3] for v in verts])
        pts_t = np.ascontiguousarray((pts @ m_sqrt.T).ravel())
        angles.append(dihedral_angles_jit(pts_t, 0, 1, 2, 3))
    return np.degrees(np.concatenate(angles)) if angles else np.empty(0)


def count_node_classifications(grid: Grid) -> dict:
    """
    Count points in each of the 6 boundary classification levels.
    """
    interior = 0
    surface = 0
    ridge = 0
    corner = 0
    other = 0

    for lv in grid.pointLevels:
        if lv == 0:
            interior += 1
        elif lv == 1:
            surface += 1
        elif lv == 2:
            ridge += 1
        elif lv == 3:
            corner += 1
        else:
            other += 1

    return {
        "interior": interior,
        "surface": surface,
        "ridge": ridge,
        "corner": corner,
        "other": other,
    }


def print_histogram(
    histogram: Dict[str, int], title: str, mark_out_of_bounds: bool = False
) -> None:
    """
    Prints a textual representation of a histogram.
    If mark_out_of_bounds is True, bins outside [0.707, 1.414] will be flagged with a '*'.
    """
    print(f"\n  Distribution: {title}")

    # List of edge bins that are non-conforming
    non_conforming_bins = {
        "[0.000, 0.250)",
        "[0.250, 0.500)",
        "[0.500, 0.707)",
        "[1.414, 2.000)",
        "[2.000, 3.000)",
        "[3.000, 5.000)",
        "[5.000,   inf)",
    }

    for bin_name, count in histogram.items():
        flag = ""
        if mark_out_of_bounds and bin_name in non_conforming_bins:
            flag = " *" if count > 0 else ""
        print(f"    {bin_name:<16}: {count:10d}{flag}")


@dataclass
class IterationRecord:
    """Per-iteration adaptation statistics captured by ``AdaptationTracker``.

    Holds the node/tet counts, operation counts (splits, collapses, swaps,
    smooth moves), flat-tet count, the node-classification breakdown, the
    edge-length and quality histogram-stat dicts, and the wall time for a
    single outer adaptation iteration.
    """

    iteration: int
    n_nodes: int
    n_tets: int
    n_splits: int
    n_collapses: int
    n_swaps_total: int
    n_smooth_moves_total: int
    n_flat_tets: int
    node_classification: dict
    edge_length_stats: dict
    quality_stats: dict
    q_a_tolerance: float
    marcum_alauzet_max: float
    marcum_alauzet_mean: float
    wall_time_s: float
    complexity: float = 0.0  # Σ√det(M)·V — metric node budget
    nodes_per_complexity: float = 0.0  # nnode/C; Refine flags overshoot at >3
    max_node_age: int = 0  # worst stuck-node age


class AdaptationTracker:
    """
    Tracks adaptation statistics across iterations, logs to terminal,
    and saves to a JSON file.
    """

    def __init__(self) -> None:
        self.history: List[IterationRecord] = []

    def record_iteration(self, record: IterationRecord) -> None:
        """Append *record* to the iteration history."""
        self.history.append(record)

    def print_summary(self, record: IterationRecord) -> None:
        """Print a one-iteration summary for *record* to stdout.

        Includes node/tet/operation counts, the node-level breakdown, and the
        edge-length and element-quality histograms with their summary stats.
        """
        print(f"\n--- Iteration {record.iteration} Summary ---")
        print(
            f"  Nodes: {record.n_nodes} | Tets: {record.n_tets} | Flat tets: {record.n_flat_tets}"
        )
        print(
            f"  Operations: Splits={record.n_splits}, Collapses={record.n_collapses}, "
            f"Swaps={record.n_swaps_total}, Smooths={record.n_smooth_moves_total}"
        )
        print(
            f"  Nodes by level: Interior={record.node_classification['interior']}, "
            f"Surface={record.node_classification['surface']}, Ridge={record.node_classification['ridge']}, "
            f"Corner={record.node_classification['corner']}"
        )
        print(f"  Execution time: {record.wall_time_s:.2f} s")
        print(
            f"  Complexity: {record.complexity:.1f} | "
            f"nodes/C: {record.nodes_per_complexity:.2f} | "
            f"max node age: {record.max_node_age}"
        )

        # Edge Length details
        e_stats = record.edge_length_stats
        print_histogram(
            e_stats["histogram"],
            "Edge lengths (conforming range [0.707, 1.414])",
            mark_out_of_bounds=True,
        )
        print(
            f"    min: {e_stats['min']:.4f} | max: {e_stats['max']:.4f} | mean: {e_stats['mean']:.4f} | std: {e_stats['std']:.4f}"
        )
        print(
            f"    Fraction: Short={e_stats['fraction_short']:.4%}, "
            f"Conforming={e_stats['fraction_conforming']:.4%}, Long={e_stats['fraction_long']:.4%}"
        )

        # Quality details
        q_stats = record.quality_stats
        print_histogram(q_stats["histogram"], "Element qualities (higher is better)")
        print(
            f"    min: {q_stats['min']:.4e} | max: {q_stats['max']:.4f} | mean: {q_stats['mean']:.4f} | std: {q_stats['std']:.4f}"
        )
        print(
            f"    Fraction: Quality < 0.001 = {q_stats['fraction_below_0001']:.4%}, "
            f"Quality >= 0.5 = {q_stats['fraction_above_05']:.4%}"
        )
        print(f"  LL absolute floor q_a = {record.q_a_tolerance:.4f}")
        print(
            f"  Marcum-Alauzet edge weight: max={record.marcum_alauzet_max:.4f}, mean={record.marcum_alauzet_mean:.4f}"
        )

    def print_final_report(self) -> None:
        """Print the final convergence diagnostic across all recorded iterations.

        Reports start→final deltas (node/tet counts, edge conformance, quality,
        flat tets), total wall time, and stall warnings (conforming-% plateau,
        declining mean quality, accumulating flat tets) once at least three
        iterations exist.  Does nothing if no iterations were recorded.
        """
        if not self.history:
            return
        first = self.history[0]
        last = self.history[-1]

        print("\n" + "=" * 50)
        print("         FINAL CONVERGENCE DIAGNOSTIC REPORT")
        print("=" * 50)
        print(f"Total Iterations: {len(self.history)}")
        print(f"Node count change: {first.n_nodes} -> {last.n_nodes}")
        print(f"Tet count change:  {first.n_tets} -> {last.n_tets}")

        print("\nEdge Length Conformance:")
        print(
            f"  Start: Conforming={first.edge_length_stats['fraction_conforming']:.2%}, "
            f"Short={first.edge_length_stats['fraction_short']:.2%}, Long={first.edge_length_stats['fraction_long']:.2%}"
        )
        print(
            f"  Final: Conforming={last.edge_length_stats['fraction_conforming']:.2%}, "
            f"Short={last.edge_length_stats['fraction_short']:.2%}, Long={last.edge_length_stats['fraction_long']:.2%}"
        )

        print("\nElement Quality:")
        print(
            f"  Start: min={first.quality_stats['min']:.4e}, mean={first.quality_stats['mean']:.4f}, <0.001={first.quality_stats['fraction_below_0001']:.2%}"
        )
        print(
            f"  Final: min={last.quality_stats['min']:.4e}, mean={last.quality_stats['mean']:.4f}, <0.001={last.quality_stats['fraction_below_0001']:.2%}"
        )

        print("\nMarcum-Alauzet Edge Weight (higher = worse):")
        print(f"  Start: max={first.marcum_alauzet_max:.4f}, mean={first.marcum_alauzet_mean:.4f}")
        print(f"  Final: max={last.marcum_alauzet_max:.4f}, mean={last.marcum_alauzet_mean:.4f}")

        print("\nFlat Tetrahedrals:")
        print(f"  Start: {first.n_flat_tets} | Final: {last.n_flat_tets}")

        total_time = sum(r.wall_time_s for r in self.history)
        print(f"\nTotal adaptation loop wall time: {total_time:.2f} s")

        # ── Convergence stall detection ────────────────────────────
        if len(self.history) >= 3:
            recent = self.history[-3:]
            conforming_trend = [r.edge_length_stats["fraction_conforming"] for r in recent]
            quality_trend = [r.quality_stats["mean"] for r in recent]
            flat_trend = [r.n_flat_tets for r in recent]

            print("\nConvergence Diagnostics:")

            # Conforming % stall
            conf_range = max(conforming_trend) - min(conforming_trend)
            if conf_range < 0.005:
                print(
                    "  ⚠ Conforming % has stalled "
                    f"(range {conf_range:.4f} over last 3 iterations) "
                    "— consider enable_swap=True"
                )

            # Quality decline
            if all(q2 <= q1 for q1, q2 in zip(quality_trend, quality_trend[1:])):
                print("  ⚠ Mean quality is declining — check collapse/split quality gates")

            # Flat tet accumulation (strict rise to a nonzero count — an
            # all-zero trend is healthy, not "increasing")
            if flat_trend[-1] > 0 and all(f2 >= f1 for f1, f2 in zip(flat_trend, flat_trend[1:])):
                print(
                    "  ⚠ Flat tet count is increasing — swap passes needed for topological repair"
                )

            # Marcum-Alauzet max increasing (dihedral degradation)
            ma_trend = [r.marcum_alauzet_max for r in recent]
            if all(m2 > m1 for m1, m2 in zip(ma_trend, ma_trend[1:])):
                print(
                    "  ⚠ Marcum-Alauzet max edge weight is increasing — dihedral angles degrading"
                )

        print("=" * 50)

    def export_json(self, output_dir: str) -> None:
        """Write the iteration history to ``adaptation_history.json``.

        The file is created in *output_dir*; raw per-element value lists are
        stripped from the histogram-stat dicts to keep the JSON lightweight.
        """
        import os

        filepath = os.path.join(output_dir, "adaptation_history.json")

        data_to_save = []
        for record in self.history:
            d = asdict(record)
            # Remove raw values lists to keep JSON lightweight
            if "values" in d["edge_length_stats"]:
                del d["edge_length_stats"]["values"]
            if "values" in d["quality_stats"]:
                del d["quality_stats"]["values"]
            data_to_save.append(d)

        with open(filepath, "w") as f:
            json.dump(data_to_save, f, indent=2)
        print(f"\n  Adaptation history saved to: {filepath}")

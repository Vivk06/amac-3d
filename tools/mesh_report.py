"""
Mesh diagnostic histogram tool for AMAC.

Loads a Netgen .vol mesh with a Medit .sol metric field and produces the
three-panel histogram figure:

    1. Dihedral angle in metric space   (degrees)
    2. Dihedral angle in physical space (degrees)
    3. Edge length in metric space      (l_M)

plus a printed summary table (n_nodes, n_tets, conforming %, mean/min/max Q,
flat tets).

The metric can be read two ways:
  --metric <.sol>              read directly on --mesh (.sol must match --mesh's
                                node count/ordering).
  --metric <.sol> --bg-mesh <.vol>
                                the .sol was sampled on --bg-mesh (a coarser
                                background mesh); interpolated onto --mesh via
                                Log-Euclidean interpolation, reproducing the
                                adaptation pipeline exactly (run/__main__.py::execute).
                                Use this to reproduce adaptation_history.json stats.

Usage:
    python -m tools.mesh_report --geo cases/cross/input/geom/cube.geo \
        --mesh cases/cross/output/default/adapted.vol \
        --bg-mesh cases/cross/input/mesh/cube1241.vol \
        --metric cases/cross/input/metric/cross_1241_s0.1.sol \
        --title "Cross Metric (iter 12)"
"""

from __future__ import annotations

import argparse
import os

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from amac3d.mesh.grid import Grid
from amac3d.numerics.metric import length_in_metric
from amac3d.records.diagnostics import (
    compute_edge_lengths,
    compute_element_qualities,
    count_flat_tets,
    metric_space_dihedral_angles,
    physical_space_dihedral_angles,
)
from amac3d.topology.cavity import collect_edges

# ──────────────── Metric-space edge lengths ────────────────────────


def metric_space_edge_lengths(grid) -> list:
    """l_M for every unique edge in the mesh."""
    coords = grid.coordinates
    metrics = grid.metricMesh
    lengths = []
    for u, v in collect_edges(grid):
        p_u = coords[u * 3 : u * 3 + 3]
        p_v = coords[v * 3 : v * 3 + 3]
        m_u = metrics[u * 6 : u * 6 + 6]
        m_v = metrics[v * 6 : v * 6 + 6]
        lengths.append(length_in_metric(m_u, m_v, p_u, p_v))
    return lengths


# ──────────────── Plotting ──────────────────────────────────────────

_IDEAL_DIHEDRAL = np.degrees(np.arccos(1.0 / 3.0))  # 70.53° for regular tet
_CONFORMING_LO = 1.0 / np.sqrt(2.0)  # 0.707
_CONFORMING_HI = np.sqrt(2.0)  # 1.414


_ANGLE_BINS = [0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120, 130, 140, 150, 160, 170, 180]

_LENGTH_BINS = [0.0, 0.25, 0.50, _CONFORMING_LO, 0.90, 1.10, _CONFORMING_HI, 2.0, 3.0, 5.0]


def _pct_bar(
    ax, data, edges, ideal_lo, ideal_hi, color_normal, color_ideal, xlabel, ylabel="% of Total"
):
    arr = np.array(data)
    counts = np.array(
        [np.sum((arr >= edges[i]) & (arr < edges[i + 1])) for i in range(len(edges) - 1)]
    )
    counts[-1] += np.sum(arr >= edges[-1])
    pcts = 100.0 * counts / max(len(arr), 1)

    labels = []
    for i in range(len(edges) - 1):
        lo, hi = edges[i], edges[i + 1]
        if lo == int(lo) and hi == int(hi):
            labels.append(f"[{int(lo)},{int(hi)})")
        else:
            labels.append(f"[{lo:.2f},{hi:.2f})")

    colors = [
        color_ideal if edges[i] >= ideal_lo and edges[i + 1] <= ideal_hi else color_normal
        for i in range(len(edges) - 1)
    ]

    bars = ax.bar(
        range(len(pcts)), pcts, color=colors, edgecolor="black", linewidth=0.5, width=0.85
    )
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=14)
    ax.set_xlabel(xlabel, fontsize=16)
    ax.set_ylabel(ylabel, fontsize=16)
    ax.tick_params(axis="y", labelsize=14)
    y_top = max(pcts) * 1.15 if max(pcts) > 0 else 1.0
    ax.set_ylim(0, y_top)
    for bar, p in zip(bars, pcts):
        if p >= 1.0:
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.3,
                f"{p:.1f}%",
                ha="center",
                va="bottom",
                fontsize=13,
                fontweight="bold",
            )


def plot_histograms(angles_metric, angles_physical, lengths, title, output, bins):
    base, ext = os.path.splitext(output)
    ideal_color = "#2ca02c"
    ideal_alpha = 0.15
    len_max = min(max(lengths) * 1.05, 4.0)

    # ── Image 1: density histograms ──
    fig1, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(42, 14))

    ax1.axvspan(50, 90, color=ideal_color, alpha=ideal_alpha, label="Ideal region (50°–90°)")
    ax1.axvline(_IDEAL_DIHEDRAL, color=ideal_color, ls="--", lw=1.2)
    ax1.hist(
        angles_metric,
        bins=bins,
        range=(0, 180),
        density=True,
        color="tab:blue",
        edgecolor="black",
        linewidth=0.6,
        label="Edge Primitive",
    )
    ax1.set_xlabel("Dihedral Angle in Metric Space (deg)", fontsize=16)
    ax1.set_ylabel("Normalised Count", fontsize=16)
    ax1.set_xlim(0, 180)
    ax1.set_xticks(np.arange(0, 181, 10))
    ax1.tick_params(labelsize=14)
    ax1.legend(fontsize=15)

    ax2.axvspan(50, 90, color=ideal_color, alpha=ideal_alpha, label="Ideal region (50°–90°)")
    ax2.axvline(_IDEAL_DIHEDRAL, color=ideal_color, ls="--", lw=1.2)
    ax2.hist(
        angles_physical,
        bins=bins,
        range=(0, 180),
        density=True,
        color="tab:blue",
        edgecolor="black",
        linewidth=0.6,
        label="Edge Primitive",
    )
    ax2.set_xlabel("Dihedral Angle in Physical Space (deg)", fontsize=16)
    ax2.set_ylabel("Normalised Count", fontsize=16)
    ax2.set_xlim(0, 180)
    ax2.set_xticks(np.arange(0, 181, 10))
    ax2.tick_params(labelsize=14)
    ax2.legend(fontsize=15)

    ax3.axvspan(
        _CONFORMING_LO,
        _CONFORMING_HI,
        color=ideal_color,
        alpha=ideal_alpha,
        label=f"Conforming [{_CONFORMING_LO:.3f}, {_CONFORMING_HI:.3f}]",
    )
    ax3.hist(
        lengths,
        bins=bins,
        range=(0, len_max),
        density=True,
        color="tab:blue",
        edgecolor="black",
        linewidth=0.6,
        label="Edge Primitive",
    )
    ax3.set_xlabel("Edge Length in Metric Space (ℓ_M)", fontsize=16)
    ax3.set_ylabel("Normalised Count", fontsize=16)
    ax3.set_xlim(0, len_max)
    ax3.set_xticks(np.arange(0, len_max + 0.1, 0.2))
    ax3.tick_params(labelsize=14)
    ax3.legend(fontsize=15)

    hist_path = f"{base}_hist{ext}"
    fig1.suptitle(title, fontsize=20)
    fig1.tight_layout(rect=[0, 0, 1, 0.95])
    fig1.savefig(hist_path, dpi=150, bbox_inches="tight")
    plt.close(fig1)

    # ── Image 2: percentage-in-group bar charts ──
    fig2, (ax4, ax5, ax6) = plt.subplots(1, 3, figsize=(42, 14))

    _pct_bar(
        ax4,
        angles_metric,
        _ANGLE_BINS,
        50,
        90,
        "tab:orange",
        ideal_color,
        "Dihedral Angle in Metric Space (deg)",
    )

    _pct_bar(
        ax5,
        angles_physical,
        _ANGLE_BINS,
        50,
        90,
        "tab:orange",
        ideal_color,
        "Dihedral Angle in Physical Space (deg)",
    )

    len_edges = [e for e in _LENGTH_BINS if e <= len_max]
    if len_edges[-1] < len_max:
        len_edges.append(len_max)
    _pct_bar(
        ax6,
        lengths,
        len_edges,
        _CONFORMING_LO,
        _CONFORMING_HI,
        "tab:orange",
        ideal_color,
        "Edge Length in Metric Space (ℓ_M)",
    )

    pct_path = f"{base}_pct{ext}"
    fig2.suptitle(f"{title} — Distribution by Group", fontsize=20)
    fig2.tight_layout(rect=[0, 0, 1, 0.95])
    fig2.savefig(pct_path, dpi=150, bbox_inches="tight")
    plt.close(fig2)

    return hist_path, pct_path


# ──────────────── Summary stats ─────────────────────────────────────


def print_summary(grid):
    n_nodes = len(grid.coordinates) // 3
    n_tets = len(grid.tetrahedra) // 4
    edge_stats = compute_edge_lengths(grid)
    quality_stats = compute_element_qualities(grid)
    n_flat = count_flat_tets(grid)

    print("──────── Summary ────────")
    print(f"  n_nodes:            {n_nodes}")
    print(f"  n_tets:             {n_tets}")
    print(f"  conforming edges:   {edge_stats['fraction_conforming']:.4%}")
    print(f"  edge length mean:   {edge_stats['mean']:.4f}")
    print(f"  quality mean:       {quality_stats['mean']:.4f}")
    print(f"  quality min/max:    {quality_stats['min']:.4e} / {quality_stats['max']:.4f}")
    print(f"  flat tets:          {n_flat}")
    print("──────────────────────────")


# ──────────────── CLI ───────────────────────────────────────────────


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m tools.mesh_report", description=__doc__)
    ap.add_argument("--geo", required=True, help=".geo geometry file")
    ap.add_argument("--mesh", required=True, help=".vol mesh file")
    ap.add_argument("--metric", required=True, help=".sol metric file")
    ap.add_argument(
        "--bg-mesh",
        help="background/prev .vol mesh that --metric's .sol was sampled on "
        "(reproduces the adaptation pipeline's Log-Euclidean interpolation "
        "via Grid.metric, instead of a pointwise --metric read on --mesh itself)",
    )
    ap.add_argument("--output", help="output PNG path")
    ap.add_argument("--title", help="figure suptitle")
    ap.add_argument("--bins", type=int, default=60, help="number of histogram bins")
    args = ap.parse_args(argv)

    metric_path = None
    metric_function = None
    if args.bg_mesh:
        # Reproduce the adaptation pipeline exactly (run/__main__.py::execute):
        # the .sol is sampled on the coarse background mesh, and every node of the
        # target mesh gets its metric via Log-Euclidean interpolation inside the
        # background mesh's tets (Grid.metric -> search.locate + edge_metric_interpolate).
        bg_grid = Grid.from_mesh(args.geo, args.bg_mesh, metric_path=args.metric)
        metric_function = bg_grid.metric
    else:
        metric_path = args.metric

    grid = Grid.from_mesh(
        args.geo, args.mesh, metric_path=metric_path, metric_function=metric_function
    )

    angles_metric = metric_space_dihedral_angles(grid)
    angles_physical = physical_space_dihedral_angles(grid)
    lengths = metric_space_edge_lengths(grid)

    print_summary(grid)

    mesh_stem = os.path.splitext(os.path.basename(args.mesh))[0]
    output = args.output or f"{mesh_stem}_histograms.png"
    title = args.title or mesh_stem

    hist_path, pct_path = plot_histograms(
        angles_metric, angles_physical, lengths, title, output, args.bins
    )
    print(f"Saved density histograms:  {hist_path}")
    print(f"Saved percentage breakdown: {pct_path}")


if __name__ == "__main__":
    main()

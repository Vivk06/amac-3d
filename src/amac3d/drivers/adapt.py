"""
adapt.py — Outer-loop driver for anisotropic mesh adaptation.

Role in the engine
-------------------
This is the top-level orchestrator: given a Grid with a metric field, it repeats
a fixed 4-phase (ABCD) cycle of edge primitives that together drive every edge
toward the quasi-unit band ℓ_M ∈ [1/√2, √2]. It owns no adaptation logic of its
own — it sequences ``split``, ``collapse``, ``swap`` and ``smooth`` in the order
that keeps the mesh valid, cleans dead elements between destructive passes, runs
the flatness QC, writes per-iteration "bridge" files, and logs statistics through
``diagnostics.AdaptationTracker``.

The 4-phase cycle (per outer iteration)
---------------------------------------
Modelled after NASA Refine's ``ref_adapt_pass``; every swap is gated by the
single ``enable_swap`` flag.

    Phase A — Coarsening:
        swap → collapse-to-quiescence (multi-sweep, clean once after) → swap
    Phase B — Post-coarsen smoothing:
        smooth → swap
    Phase C — Refinement:
        split → collapse-to-quiescence (multi-sweep, clean once after) → swap
    Phase D — Final smoothing:
        smooth → swap
    Quality / IO / Diagnostics:
        count_flat_tets → export bridge → log stats

**Multi-sweep collapse.** Phases A and C do not call ``collapse_pass`` once;
they call ``_collapse_to_quiescence``, which repeats ``collapse_pass``
(no cleaning between sweeps; the caller runs ``cleanDeadElements`` once afterwards)
until a sweep collapses nothing (or yields fewer than
``COLLAPSE_QUIESCENCE_FRACTION`` of the first sweep's collapses;
``MAX_COLLAPSE_SWEEPS`` is a pathological-loop safety cap only). A single
pass colours each
tet it touches and so performs at most one collapse per tet; the extra sweeps
recover those deferrals. The Phase-C post-split collapse also removes
the short sub-edges that splitting a long edge creates, in the same iteration
rather than the next one.

Convergence
-----------
``iterations`` is a cap. The loop self-terminates when the min/max
edge-length extremes change by < ``RATIO_STABLE_TOL`` for 2 consecutive
iterations, at least ``MIN_ITERATIONS`` have run, and no node has been stuck
for ``MAX_NODE_AGE`` smooth passes (unless the band is already healthy).
``diagnostics.print_final_report`` separately emits an advisory warning when the
conforming-% plateaus.

Constants
---------
    MAX_COLLAPSE_SWEEPS          = 30     safety cap per multi-sweep collapse loop
    COLLAPSE_QUIESCENCE_FRACTION = 0.02   early-out floor within a loop

Functions:
    adapt(grid, iterations, ...) -> Grid  — outer-loop driver
"""

from __future__ import annotations

from typing import TYPE_CHECKING, List

from amac3d.mesh.mesh_io import export_mesh, export_vol
from amac3d.numerics.metric import COLLAPSE_THRESHOLD, SPLIT_THRESHOLD
from amac3d.operators.collapse import CollapseMemo, collapse_pass, repair_flat_tets
from amac3d.operators.smooth import smooth_pass
from amac3d.operators.split import split_pass
from amac3d.operators.swap import local_reconnection
from amac3d.records.diagnostics import (
    AdaptationTracker,
    IterationRecord,
    compute_complexity,
    compute_edge_lengths,
    compute_element_qualities,
    count_flat_tets,
    count_node_classifications,
    flat_tet_indices,
    min_element_quality,
)

if TYPE_CHECKING:
    from amac3d.mesh.grid import Grid


# Safety cap: with tet_colour removed and 1-ring poisoning in
# place, each sweep does much more work. Expect <= 6 sweeps; the cap bounds a
# pathological loop only.
MAX_COLLAPSE_SWEEPS = 30
COLLAPSE_QUIESCENCE_FRACTION = 0.02  # stop when a sweep yields < 2% of the first sweep

# Split/collapse hysteresis: the post-split collapse (Phase C1b) only removes
# edges below this floor, sparing near-band edges [POST_SPLIT_COLLAPSE_THRESHOLD,
# 1/√2) that a split just created. Leaving them for smoothing to equilibrate
# breaks the split→collapse→re-split churn that stalls conforming-% convergence.
POST_SPLIT_COLLAPSE_THRESHOLD = 0.6

# ── Refine-calibrated annealing and termination ──────────────────────
# Q_A_CAP: the annealed absolute LL floor never exceeds this — NASA Refine's
# target_quality = max(min(0.1, worst_Q), 1e-3) (ref_adapt.c:300). Without the
# cap, a good mesh raises its own floor and blocks legitimate operations.
Q_A_CAP = 0.1
# Convergence termination (ref_adapt_parameter + ref_subcommand.c): stop when
# the min/max edge-length extremes change < RATIO_STABLE_TOL relatively for
# two consecutive iterations, at least MIN_ITERATIONS have run, and no node
# has been stuck unmoved for MAX_NODE_AGE smooth passes (unless the band is
# already healthy).
RATIO_STABLE_TOL = 0.01
MIN_ITERATIONS = 5
MAX_NODE_AGE = 50


# ──────────────── Annealed Gate Parameters ────────────────────────


def _anneal_parameters(grid: "Grid") -> dict:
    """Compute the per-call annealed gates (NASA Refine ref_adapt_parameter).

    Returns a dict with:
      q_a             — absolute LL floor: max(1e-3, min(Q_A_CAP, worst_Q)).
                        Capped so a good mesh cannot raise its own floor and
                        block legitimate operations (Refine caps at 0.1).
                        worst_Q is the minimum *positive* Knupp quality:
                        exact-zero (flat) tets are excluded so a few
                        degenerate tets cannot drag q_a down to 1e-3 for the
                        whole mesh. Flat tets are handled by the repair pass
                        (``repair_flat_tets``), not by relaxing the global floor.
      post_min_ratio, post_max_ratio — the *ratcheting* post-operation
                        edge-length band: never stricter than the current
                        mesh extremes (min(worst_short, 1/√2) /
                        max(worst_long, √2)), so operations may not worsen
                        the extremes but are not held to the ideal band
                        while the mesh is far from it. Two Refine easing
                        rules then lower the min bound so a high floor
                        cannot block splits (ref_adapt.c:317-327).
      min_ratio, max_ratio — the raw current extremes (for termination).

    Called at iteration start AND again before Phase C (split): coarsening
    and smoothing change worst_Q and the extremes, so the refinement phases
    gate on fresh values (Refine re-runs ref_adapt_parameter mid-pass).
    """
    q_a = max(1e-3, min(Q_A_CAP, min_element_quality(grid)))

    stats = compute_edge_lengths(grid)
    min_ratio = stats["min"]
    max_ratio = stats["max"]

    post_min = min(min_ratio, COLLAPSE_THRESHOLD)
    post_max = max(max_ratio, SPLIT_THRESHOLD)

    # Easing rule 1: extremes far apart — allow shorter post-op edges so
    # splitting the very long edges is not blocked by the short-side bound.
    if post_max > 4.0 and post_min > 0.4:
        post_min *= 4.0 / post_max
    # Easing rule 2: near convergence — "prevent high lower limit from
    # stopping split" (Refine comment verbatim).
    elif 1.6 < post_max < 3.5 and post_min > 0.4:
        post_min *= 1.4 / post_max

    return {
        "q_a": q_a,
        "post_min_ratio": post_min,
        "post_max_ratio": post_max,
        "min_ratio": min_ratio,
        "max_ratio": max_ratio,
    }


# ──────────────── Collapse Helper ─────────────────────────────────


def _collapse_to_quiescence(
    grid: "Grid",
    max_sweeps: int,
    show_rejections: bool,
    q_r: float = 1.0,
    q_a: float = 1e-3,
    collapse_threshold: float = COLLAPSE_THRESHOLD,
    post_min_ratio: float = 1e-3,
    post_max_ratio: float = 4.0,
) -> List[int]:
    """Run bounded collapse sweeps until quiescence.

    Dead elements are NOT cleaned between sweeps — collapse_edge maintains
    ballOfNode incrementally, and collect_edges / shell_of_edge skip dead
    tets via the [-1] sentinel.  The caller cleans once after this returns
    (boundary maps are stale until then).  Stops when a sweep collapses nothing or falls below
    ``COLLAPSE_QUIESCENCE_FRACTION`` of the first sweep.
    """
    sweep_counts: List[int] = []
    n_first = 0
    memo = CollapseMemo()
    for sweep in range(max_sweeps):
        n_sweep = collapse_pass(
            grid,
            show_rejections=show_rejections,
            q_r=q_r,
            q_a=q_a,
            collapse_threshold=collapse_threshold,
            post_min_ratio=post_min_ratio,
            post_max_ratio=post_max_ratio,
            memo=memo,
        )
        sweep_counts.append(n_sweep)
        if sweep == 0:
            n_first = n_sweep
        if n_sweep == 0 or n_sweep < COLLAPSE_QUIESCENCE_FRACTION * n_first:
            break
    return sweep_counts


def _print_collapse_summary(grid: "Grid", sweep_counts: List[int]) -> None:
    """Print the sweep sequence and the resulting short-edge fraction."""
    total = sum(sweep_counts)
    seq = " + ".join(str(n) for n in sweep_counts)
    print(f"       Sweeps: {seq} = {total} collapses (dead elements cleaned after quiescence)")
    stats = compute_edge_lengths(grid)
    print(f"       Shorter edges fraction: {stats['fraction_short']:.6f}")


# ──────────────── Swap Helper ─────────────────────────────────────


def _run_swap(
    grid: "Grid", label: str, verbose: bool = True, q_r: float = 1.0, q_a: float = 1e-3
) -> int:
    """Run a single swap pass and clean dead elements."""
    print(f"  [{label}] Swap pass")
    swaps = local_reconnection(
        grid, criterion="min-dihedral", max_passes=1, verbose=False, q_r=q_r, q_a=q_a
    )
    if swaps > 0:
        grid.cleanDeadElements()
    if verbose:
        print(f"       Swaps: {swaps}")
    return swaps


# ──────────────── Adaptation Driver ───────────────────────────────


def adapt(
    grid: "Grid",
    iterations: int,
    output_dir: str = "output",
    enable_swap: bool = True,
    bridge_format: str = "msh",
    collapse_sweeps: int = MAX_COLLAPSE_SWEEPS,
    show_collapse_rejections: bool = False,
    show_split_rejections: bool = False,
) -> "Grid":
    """
    Run the edge-primitive mesh adaptation loop.

    Cycle order (modelled after NASA Refine's ``ref_adapt_pass``):

        Phase A — Coarsening:
            swap → collapse-to-quiescence (multi-sweep) → swap
        Phase B — Post-coarsen smoothing:
            smooth → swap
        Phase C — Refinement:
            split → collapse-to-quiescence (multi-sweep) → swap
        Phase D — Final smoothing:
            smooth → swap

    Parameters
    ----------
    grid : Grid
    iterations : int
        Maximum number of outer adaptation passes (a cap, not a
        duration). The loop self-terminates when the min/max edge-length
        extremes change < 1% for two consecutive iterations (Refine-style
        convergence test; see the constants block).
    output_dir : str
        Directory for bridging/output files.
    enable_swap : bool
        If True, run the local reconnection (swap) pass at each stage.
        Set to False for faster runs on large meshes where the swap
        cost is prohibitive.
    bridge_format : str
        Bridge output format: ``'msh'``, ``'vol'``, or ``'both'``.
    collapse_sweeps : int
        Maximum collapse sweeps per multi-sweep loop (Phases A2 and C1b).
    show_collapse_rejections : bool
        If True, print the per-sweep collapse rejection breakdown.
    show_split_rejections : bool
        If True, print the per-pass split rejection breakdown (Phase C1).

    Returns
    -------
    Grid
        The adapted grid.
    """
    import os
    import time

    os.makedirs(output_dir, exist_ok=True)

    from amac3d.base.kernels import warmup as _jit_warmup

    _jit_warmup()

    print(f"Adaptation started (swap={'ON' if enable_swap else 'OFF'}).")

    import numba

    print(
        f"  Parallel: numba threads={numba.get_num_threads()}, "
        f"threading layer={numba.config.THREADING_LAYER}"
    )

    tracker = AdaptationTracker()

    # Convergence-termination state: the loop stops early when
    # the edge-length extremes stabilise for two consecutive iterations.
    last_min_ratio: float = None
    last_max_ratio: float = None
    converged_prev = False
    for i in range(iterations):
        t_start = time.perf_counter()
        print(f"\n=== Iteration {i + 1}/{iterations} ===")

        # ── Loseille-Löhner annealed gating parameters ───────────
        params = _anneal_parameters(grid)
        q_a = params["q_a"]
        post_min_ratio = params["post_min_ratio"]
        post_max_ratio = params["post_max_ratio"]
        print(
            f"  Annealed gates: q_a={q_a:.4f}, "
            f"post-edge band [{post_min_ratio:.3f}, {post_max_ratio:.2f}]"
        )
        q_a_split = 1e-3
        q_r_split = float("inf")
        q_r_collapse = 2.0
        q_r_coarsen = 1.05
        q_r_smooth_1 = 1.03
        q_r_refine = 1.01
        q_r_smooth_2 = 1.00

        n_swaps_total = 0
        n_smooth_moves_total = 0

        # ── Active-edge restriction ──────────────────────────────
        grid.update_active_edges()
        if grid._active_edge_frac < 1.0:
            print(f"  Active-edge scan: {grid._active_edge_frac:.1%} of edges non-conforming")

        # ── Phase A: Coarsening (swap → collapse → clean → swap) ──
        if enable_swap:
            n_swaps_total += _run_swap(grid, "A1", q_r=q_r_coarsen, q_a=q_a)

        print("  [A2] Collapse pass (multi-sweep)")
        sweep_counts = _collapse_to_quiescence(
            grid,
            collapse_sweeps,
            show_collapse_rejections,
            q_r=q_r_collapse,
            q_a=q_a,
            post_min_ratio=post_min_ratio,
            post_max_ratio=post_max_ratio,
        )
        grid.cleanDeadElements()
        _print_collapse_summary(grid, sweep_counts)
        n_collapses = sum(sweep_counts)

        if enable_swap:
            n_swaps_total += _run_swap(grid, "A4", q_r=q_r_coarsen, q_a=q_a)

        # ── Phase B: Post-coarsen smoothing (smooth → swap) ───────
        print("  [B1] Smooth pass (post-coarsen)")
        n_smooth_moves_total += smooth_pass(grid, q_a=q_a)

        if enable_swap:
            n_swaps_total += _run_swap(grid, "B2", q_r=q_r_smooth_1, q_a=q_a)

        # ── Re-anneal before refinement (Refine mid-pass param) ─────────
        # Coarsening + smoothing changed worst_Q and the edge extremes;
        # the refinement phases gate on fresh values.
        params = _anneal_parameters(grid)
        q_a = params["q_a"]
        post_min_ratio = params["post_min_ratio"]
        post_max_ratio = params["post_max_ratio"]
        print(
            f"  Re-annealed gates: q_a={q_a:.4f}, "
            f"post-edge band [{post_min_ratio:.3f}, {post_max_ratio:.2f}]"
        )

        # Refresh active-edge mask after coarsening changed topology
        grid.update_active_edges()
        if grid._active_edge_frac < 1.0:
            print(f"  Active-edge scan (re-annealed): {grid._active_edge_frac:.1%} non-conforming")

        # ── Phase C: Refinement (split → collapse → swap) ──
        print("  [C1] Split pass")
        n_splits = split_pass(
            grid,
            q_r=q_r_split,
            q_a=q_a_split,
            show_rejections=show_split_rejections,
            post_min_ratio=post_min_ratio,
            post_max_ratio=post_max_ratio,
        )
        grid.clear_active_edges()

        print("  [C1b] Post-split collapse (multi-sweep)")
        sweep_counts = _collapse_to_quiescence(
            grid,
            collapse_sweeps,
            show_collapse_rejections,
            q_r=q_r_collapse,
            q_a=q_a,
            collapse_threshold=POST_SPLIT_COLLAPSE_THRESHOLD,
            post_min_ratio=post_min_ratio,
            post_max_ratio=post_max_ratio,
        )
        grid.cleanDeadElements()
        _print_collapse_summary(grid, sweep_counts)
        n_collapses += sum(sweep_counts)

        if enable_swap:
            n_swaps_total += _run_swap(grid, "C2", q_r=q_r_refine, q_a=q_a)

        # ── Phase D: Final smoothing (smooth → swap) ──────────────
        print("  [D1] Smooth pass (final)")
        n_smooth_moves_total += smooth_pass(grid, q_a=q_a)

        if enable_swap:
            n_swaps_total += _run_swap(grid, "D2", q_r=q_r_smooth_2, q_a=q_a)

        t_end = time.perf_counter()
        elapsed = t_end - t_start

        # ── Quality check ─────────────────────────────────────────
        print("  [QC] Flatness check")
        flat_tets = flat_tet_indices(grid)
        n_flat = len(flat_tets)
        if n_flat == 0:
            print("  ✓ No flat tetrahedra")
        else:
            # Flat tets self-perpetuate: their edges are usually
            # metric-conforming (invisible to collapse), their degenerate
            # face can be a boundary face (off-limits to swap), and their
            # nodes ridge-constrained (immovable). Repair them here so
            # they never survive into the next iteration.
            print(f"  ⚠ Found {n_flat} flat tetrahedra")
            print("  [QC-R] Flat-tet repair pass")
            n_repaired = repair_flat_tets(grid, flat_tets)
            if n_repaired > 0:
                grid.cleanDeadElements()
            n_flat = count_flat_tets(grid)
            if n_flat == 0:
                print(f"       Repaired via {n_repaired} collapses — no flat tetrahedra remain")
            else:
                print(
                    f"       Repaired via {n_repaired} collapses — "
                    f"⚠ {n_flat} remain unrepairable this iteration"
                )

        # ── Bridging output ───────────────────────────────────────
        bridge_path = os.path.join(output_dir, f"bridge_{i}")
        if bridge_format in ("msh", "both"):
            export_mesh(grid, bridge_path, "msh")
            print(f"  Bridge file written: {bridge_path}.msh")
        if bridge_format in ("vol", "both"):
            export_vol(grid, bridge_path + ".vol")
            print(f"  Bridge file written: {bridge_path}.vol")

        # ── Metrics collection and summary output ─────────────────
        edge_stats = compute_edge_lengths(grid)
        quality_stats = compute_element_qualities(grid)
        node_class = count_node_classifications(grid)
        n_nodes = len(grid.coordinates) // 3
        complexity = compute_complexity(grid)
        nodes_per_complexity = n_nodes / complexity if complexity > 0.0 else 0.0
        max_node_age = max(grid.nodeAge) if grid.nodeAge else 0

        record = IterationRecord(
            iteration=i + 1,
            n_nodes=n_nodes,
            n_tets=len(grid.tetrahedra) // 4,
            n_splits=n_splits,
            n_collapses=n_collapses,
            n_swaps_total=n_swaps_total,
            n_smooth_moves_total=n_smooth_moves_total,
            n_flat_tets=n_flat,
            node_classification=node_class,
            edge_length_stats=edge_stats,
            quality_stats=quality_stats,
            q_a_tolerance=q_a,
            marcum_alauzet_max=quality_stats["marcum_alauzet_max"],
            marcum_alauzet_mean=quality_stats["marcum_alauzet_mean"],
            wall_time_s=elapsed,
            complexity=complexity,
            nodes_per_complexity=nodes_per_complexity,
            max_node_age=max_node_age,
        )
        tracker.record_iteration(record)
        tracker.print_summary(record)

        # ── Convergence termination ───────────────────────────────
        # Refine-style: stop when the min/max edge-length extremes change
        # < 1% relatively for two consecutive iterations, at least
        # MIN_ITERATIONS have run, and no movable node has been stuck
        # for MAX_NODE_AGE smooth passes (unless the band is healthy).
        min_r = edge_stats["min"]
        max_r = edge_stats["max"]
        converged_now = False
        if last_min_ratio is not None and min_r > 0.0 and max_r > 0.0:
            stable = (
                abs(min_r - last_min_ratio) < RATIO_STABLE_TOL * last_min_ratio
                and abs(max_r - last_max_ratio) < RATIO_STABLE_TOL * last_max_ratio
            )
            unstuck = max_node_age < MAX_NODE_AGE or (min_r > 0.1 and max_r < 3.0)
            converged_now = stable and unstuck
        if converged_now and converged_prev and (i + 1) >= min(MIN_ITERATIONS, iterations):
            print(
                f"\n  ✓ Converged: edge-length extremes stable "
                f"(<{RATIO_STABLE_TOL:.0%} change) for 2 consecutive "
                f"iterations — terminating at iteration "
                f"{i + 1}/{iterations}"
            )
            break
        last_min_ratio, last_max_ratio = min_r, max_r
        converged_prev = converged_now

    # ── Final report and export ───────────────────────────────────
    tracker.export_json(output_dir)
    tracker.print_final_report()

    print("\nAdaptation complete.")
    return grid

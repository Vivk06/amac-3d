# Project status

Scope: the measurements made on the 0.2.0 release tree, the recorded measurements of the
development engine with their conditions, the stored serial bridge-hash baseline, the open and
closed issues, the accepted limits and the reproducibility limits. Status: current for 0.2.0.
Source of truth: `tools/baseline/accel_baseline.json` and the measurements recorded here with
their conditions. Method and bands: [gate methodology](../reference/gate_methodology.md).

Provenance. Except for the first section, every number here was measured on the development
engine before this release. Commit identifiers (for example `0cfec0d`) name engine states in
that development history, which is not part of this repository. Run IDs in dated records use
the development names: H4 is `cases/cross` run `hmin0.0125`, S1 is `cases/cross` run
`default`, and C1–C3 are the runs of `cases/cylinder`; X3 is the cross metric with
`h_max = 0.125` in `tests/data/cross_1241_hmax0.125.sol`; S2–S4, H1–H3, X1 and X2 were other
cross metrics of a sensitivity study whose files are not in this repository. These records
are history, not evidence measured on the 0.2.0 tree, unless the first section says so.

## Measurement on this release

Measured on 2026-12-17 from the 0.2.0 release tree (the public candidate checkout with its own
`.venv`: Python 3.14.4, numpy 2.4.6, numba 0.66.0, llvmlite 0.48.0, TBB interface 12190, ESP
1.29 installed), following the scratch-copy bridge-hash check of the
[gate methodology](../reference/gate_methodology.md#toolsbridge_hash_checkpy):

| Check | Command | Result |
| --- | --- | --- |
| Bridge-hash check, `hmin0.0125` | `python -m run cases/cross/input/configs/cross.toml hmin0.0125 --iterations 12 --threads 4 --output <scratch>` with `NUMBA_NUM_THREADS=4`, then `python -m tools.bridge_hash_check --run-dir <scratch>` | `12 match, 0 differ, 0 missing, 0 extra`; gate pair `bridge_1`, `bridge_2` matches; exit 0 |
| Full-run records | the run's `adaptation_history.json` against `full_run.per_iteration` of `accel_baseline.json` (counts, edge-length and quality statistics) | all 12 records equal |
| Final mesh | the same run | 650 nodes, 2,696 tets, 89.44 % conforming, mean Q 0.5400, min Q 7.5425e-02, no tet with Q < 0.001, 0 flat tets; this meets the 0.1.0 coarse-cross quality bands (conforming ≥ 86 %, mean Q ≥ 0.52) |
| Wall time | the same run (`Total adaptation loop wall time`) | 32.70 s with 4 threads; the machine was running the unit suite at the same time, so this is not a timing gate |
| Unadapted input values | the Python checks in [reference values](#reference-values-of-the-bundled-input) | equal to the recorded values |

No other adaptation was run for the release. The `default` reference-history check of the
gate methodology was not run, because the repository ships no `default` reference history.

## Study measures

The study the recorded runs belong to measured how the anisotropy the engine realises follows
changes in the analytic metric (since 2026-11-30): the conforming-edge fraction (metric length
in [1/√2, √2]) with its short and long shares, and the realised complexity. Zero flat tets is a
validity requirement. Q, the Knupp quality in the metric, is recorded but is not a criterion,
because an analytic metric stands for no flow solution whose accuracy the element shape would
affect; the quality criteria in use until 2026-11-30 were mean Q > 0.3 and zero elements with
Q < 0.01. An earlier 95 % conforming target was dropped on 2026-11-04 because it is out of
reach for most metrics.

## Recorded results of the development engine

On the final development engine (2026-11-29, `4e48843`; H4 on the bridge-identical `edb5f1c`),
20 iterations: S1 reached 85.16 % conforming and H4 89.74 %; the best sensitivity-study run,
X1, reached 91.59 %; every run had 0 flat tets. The cylinder runs C1–C3 reached 72.40 %,
80.60 % and 72.77 % (2026-11-30, `52273ee`, whose `src/` equals `4e48843`; C3 stopped at
iteration 6 while still changing). These runs used a shared 80-core machine; their wall times
are not comparable with the laptop runs before them.

On 2026-11-05 (`4da7d28`, one process, 4 threads): H4 at 12 iterations gave 2,696 tets,
89.44 % conforming, mean Q 0.5400, 0 flat; X3 at 20 iterations gave 6,896 tets, 76.47 %
conforming, mean Q 0.2778, minimum Q 2.690e-03, 0 flat or inverted tets. These are the
figures the 0.1.0 guide reported. Its other eight 20-iteration sensitivity runs used an
earlier engine state and were not repeated after the surface-label and reprojection fixes.

The cube example runs of 2026-07-11 (an early engine, 12-iteration cap), whose inputs are the
runs `default` of `cases/adjoint`, `default` of `cases/cross` and `july2026` of `cases/cylinder`:

| Run | Engine | Conforming | Mean Q | Min Q | Flat tets | Quality verdict (until 2026-11-30) |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| adjoint metric | 2026-07-11 engine, 12 iterations | 94.73 % | 0.7278 | 7.9141e-02 | 0 | passes |
| cross metric | same | 82.83 % | 0.4032 | 2.4771e-02 | 0 | passes |
| cylinder metric | same, 9 iterations (converged) | 91.91 % | 0.5804 | 1.6119e-03 | 0 | fails Q < 0.01 |

Development milestones with measurements (all serial, one process): exact kernels for the
operator hot paths cut a split, collapse and two-iteration smoothing on an S2 bridge mesh from
71.5 s to 8.1 s with a bit-identical mesh (2026-10-08); exact swap kernels cut a swap pass on S2
`bridge_0` from 8.54 s to 1.59 s and the 12-iteration H4 from 241.58 s to 178.92 s with equal
bridges (2026-10-09); exact kernels for the collapse gates and the swap scoring brought H4 to
48.88 s at 12 iterations and S1 to 473.61 s at 20 iterations (`--threads 4`, 2026-10-11). The
corrected cycle at `83f486b` passed the engine re-validation bands on 2026-11-03.

### Reference values of the bundled input

The unadapted `cube1241.vol` with the cross metric `cross_1241_s0.1.sol` (the background and
working grids of [guide §9](../amac_3d_guide.md#9-library-use) before `adapt`), checked at
`99cc6bd` (2026-10-08), `39c6f83` (2026-12-08) and on the 0.2.0 tree (2026-12-17):

| Quantity | Value |
| --- | --- |
| Conforming edges | 24.5 % |
| Metric edge range | [0.548, 12.665] |
| Mean quality | 0.315 |
| Flat tets, hanging nodes | 0, 0 |
| Node levels | interior 855, surface 294, ridge 84, corner 8 |
| Complexity | 2243.1 |
| One pass each of split, collapse (with compaction), swap (`max_passes=1`), smooth (`iterations=1`) | 231 splits, 78 collapses, 23 swaps, 820 moves |

## Current serial bridge-hash baseline

`tools/baseline/accel_baseline.json` is the stored serial reference (since 2026-10-08),
re-captured on the corrected cycle on 2026-12-08. Field meanings and the computation of `f`
and `study_scale_ref`: [gate methodology](../reference/gate_methodology.md#toolsbaselineaccel_baselinejson).

| Field | Value |
| --- | --- |
| Case, iterations, workers | `cases/cross` run `hmin0.0125` (H4), 12 iterations, one process, `--threads 4` with `NUMBA_NUM_THREADS=4`; engine `0cfec0d` (2026-12-08), results equal to `4e48843` |
| Capture | made in a scratch copy of the development tree, run not kept. The commands as recorded, `python -m run cases/sensitivity_tests.toml H4 --iterations 12 --threads 4 --output /tmp/amac_capture/H4_capture` then `python -m tests.tools.populate_baseline --h4-dir /tmp/amac_capture/H4_capture`, use the case file and tool path of that time; the current equivalent is in the [gate methodology](../reference/gate_methodology.md#toolspopulate_baselinepy-bridge-hashes-full-run-f-study_scale_ref) |
| Wall time | 31.18 s (0.0087 h; adaptation loop) |
| Final mesh | 650 nodes, 2,696 tets |
| Conforming, mean Q, min Q, flat tets | 89.44 %, 0.5400, 7.543e-02, 0 |
| Reference | H4, 12 iterations, 5 workers, 4844.26 s, 660 nodes, 2,766 tets, 88.45 %, mean Q 0.5466 (earlier engine `9265255`) |
| f (serial over reference) | 0.0064 (31.18 s / 4844.26 s) |
| study_scale_ref | 0.13 h (19.56 h × 0.0064; a constructed serial `default`-run reference for study-scale gates) |
| Serial bridge hashes | `bridge_0` … `bridge_11` under `bridge_hashes.all_bridge_hashes`; the gate pair `bridge_1` `ba3141fc…`, `bridge_2` `a1353583…` |
| Environment | Python 3.14.4 (build of Aug 20 2026, GCC 15.2.0), numpy 2.4.6, scipy 1.18.0, numba 0.66.0, llvmlite 0.48.0 |
| Same-cycle check | the capture run matched 12 of 12; a 20-iteration H4 run (`edb5f1c`, 2026-11-29) matched `bridge_0` to `bridge_11`, its eight later bridges listed as extra (checked 2026-12-08) |
| Operator timings | the `operator_timings` field holds `PENDING`; the stored timings are in `tools/baseline/operator_timings.json` (below) |

`populate_baseline.py` wrote the bridge-hash and full-run records, `f` and `study_scale_ref`;
`engine_version`, `git_sha` and `environment` were set by hand to `0cfec0d` and the capturing
interpreter. Serial and 5-worker bridge hashes differ because the mesh of the worker-based
engines depended on the worker count; hashes are comparable only at equal workers.

`tools/baseline/operator_timings.json` stores one serial timing per item on the 6,144-tet
`cube1241.vol` mesh with the X3 metric: `collapse_pass` 9.77 s (64 collapses), `split_pass`
127.17 s (2,807 splits), `smooth_pass_3iter` 113.64 s (1,513 moves),
`compute_element_qualities` 38.89 s, `compute_edge_lengths` 0.092 s (7,768 edges),
`check_local_intersection_aggregate` 11.12 s (timed through `collapse_pass`). The file records
no engine commit or environment (last changed 2026-07-30, `fbd7e40`), so its timings are
unattributed; it serves as a ratio reference for `tools/bench.py --baseline` only.

Superseded captures, not baselines:

- 2026-10-09, `e098f0f`: 68.48 s, 706 nodes, 2,894 tets, 87.70 %, mean Q 0.5265, min Q
  6.653e-02, f = 0.0141. Replaced because the 2026-11-03 cycle correction changed outcomes.
- 2026-10-08, `5ac083d`, the first capture known to be serial: 241.58 s, 706 nodes, 2,894 tets,
  87.70 %, mean Q 0.5265, f = 0.0499. Replaced because a split mesh-version fix moved
  coordinates by roundoff.
- 2026-08-05, whole-loop JIT engine, labelled one worker but possibly up to 15: 339.11 s, 634
  nodes, 2,569 tets, 89.59 %, mean Q 0.5558, f = 0.07.

## Open issues

| ID | Severity | Summary |
| --- | --- | --- |
| OI-A3 | Low | `src/amac3d/topology/octree.py::PointOctree.closest_node_in_ray` allocates closures; it is not on the measured hot path. A `scipy.spatial.cKDTree` replacement is declined until profiling promotes it. |
| OI-A4 | Low | NASA refine's `ref_cavity_enlarge_visible` fallback would cut the pass count further; it is a large new subsystem. |
| OI-B3 | Low | The analytic generator (`tools/analytic_metric.py::cylinder_metric`) does not reproduce the July 2026 cylinder metric file `cases/cylinder/input/metric/testMetricCylinder_1241_0.03.sol`. Against the generator of 2026-11-26 (θ = `atan2(x, y)`), `M12`, `M13`, `M23` and `M33` matched and `M11` and `M22` of the file were larger at every node, consistent with an unrecorded term such as a size floor. The generator of this release (θ = `atan2(y, x)`) also differs in `M12` (maximum relative error 1.0; `M11`, `M22` 17.75; checked 2026-12-17) ([algorithm §9.2](../algorithm.md#92-cylinder-cylinder)). The file is the record of run `july2026` only; C1–C3 use generator output reproduced byte for byte by `tests/integration/test_cases.py`. |
| GAP-002 | Accepted | No internal Hessian recovery from flow solutions; metrics are analytic or supplied as `.sol` files. |

## Closed issues

| ID | Closed by |
| --- | --- |
| OI-B4 | 2026-12-01: the cylinder generator used θ = `atan2(x, y)`, which put the fine size h1 along (y, x)/r, radial only on the plane x = y. It uses θ = `atan2(y, x)` since 2026-11-30 (`tests/integration/test_metric_generator.py` checks h1 is radial); C1–C3 were regenerated and rerun (`52273ee`). The direction changed the realised complexity and moved conformity by under 2 pp. |
| QUAL-001 | 2026-11-30: the study measures realised anisotropy, not element quality, so the X3 mean Q (0.2778) and minimum Q (2.69e-03) are recorded, not criteria. X3 has had no flat or inverted tet since the surface-label and reprojection fixes, reproduced exactly on `4e48843`. |
| QUAL-002 | 2026-11-03: the corrected cycle at `83f486b` passed all five archived-case re-validation bands, including X3. |
| OI-B1 | 2026-10-08/09: the worker count is read at call time; the serial baseline was re-captured. Records before 2026-10-08 labelled "workers 1" may have run with up to 15 workers; since 2026-10-09 no operator uses workers. |
| OI-A1 | 2026-10-09: exact swap kernels; one swap pass on S2 `bridge_0` 8.54 s → 1.59 s with a bit-identical mesh. Swap stays serial. |
| OI-B2 | 2026-10-08: topology-only version counter `Grid._topo_version` with a cached CSR rebuild. On an S2 bridge mesh (20,074 tets, serial, kernels warm): smooth after split without a clean 48.4 s → 13.9 s (CSR rebuilds 2265 → 1). |
| PERF-001 | 2026-09-15: active-edge restriction and the H4 serial aggregate gate. |
| OI-06 | 2026-10-08: `tests/fixtures.py::SUITE_MAP["all"]` lists every banded test module. |
| OI-07 | Python 3.14 is the pinned interpreter; the shared-memory plumbing it concerned was removed. |
| GAP-001 | EGADS integration complete; validated against ESP 1.29 on 2026-09-15. |

## Accepted limits

- The engine depends on neither the worker nor the thread count. Stored runs of engines that
  smoothed interior nodes as a Jacobi batch in worker processes depend on the worker count;
  bit-identity comparisons with them run in one process.
- The active-edge restriction applies to the split scan only; collapse scans the full edge
  list, because its removal-flag pipeline needs every short edge at every node.
- AMAC assumes one connected mesh and one EGADS body, and it generates no initial mesh. CAD face
  mapping confidence is advisory, a failed inverse evaluation falls back silently, and no
  curved-geometry adaptation gate has been run.
- On 2026-10-08 S1 missed its aggregate band (conforming ≥ 81.5 %, mean Q ≥ 0.40): the serial
  S1 at `5ac083d` gave 80.49 % and mean Q 0.3946. Later S1 runs clear both legs (85.16 %,
  0.4343 on the final development engine), but no matched run re-computes the full band.
- Wall time grew about as N^1.5 on the reference engine (S1 to S2: 2.53× the tets, 4.0× the
  time); over S1–S4 of 2026-11-04, loop wall time ∝ tets^1.306. The target of at most 2 h for a
  20-iteration adaptation at 100k tets (for CFD outer-loop use) was measured by S3 only: inside
  it on a laptop and just outside it on a shared machine.

## Reproducibility limits

| Limit | Detail |
| --- | --- |
| Development history | The commits named in this file are in the development history, not in this repository; the engine of this release reproduces the `0cfec0d` baseline bridge for bridge ([measurement on this release](#measurement-on-this-release)). Runs, logs and analysis files cited by dated records are not shipped. |
| Projection and cycle-order measurement | An earlier choice of straight-line ridge snapping, analytical plane and sphere projection was measured on the default cube, 4 iterations: mean quality 0.274, maximum surface protrusion about 0, volume 1.0; a curvature-corrected variant gave mean quality 0.254, maximum protrusion 0.375, volume 1.127. The source data are not shipped, so the figures cannot be re-derived. |
| NASA refine reference | Citations of refine source files and functions name the refine source the collapse restructure follows; that source is not part of this repository. |
| Adjoint case background mesh | `cases/adjoint` runs `default` on `netgen_prev.vol`, while the acceptance tests in `tests/integration/test_end_to_end.py` build the background grid for the adjoint metric from `cube1241.vol`; kept as is. |
| Missing H4 EGADS log | An H4 cube run with the cube STEP model is reported without an identifiable log. |

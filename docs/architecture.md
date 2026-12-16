# AMAC architecture

Scope: what exists in the repository, which module owns which responsibility, and the contracts between them (Grid fields and invariants, sentinels, classification, gating parameters, projection dispatch, JIT kernels, parallel plumbing, test layout). Status: current. Source of truth: the code under `src/amac3d/`, `run/`, `tools/` and `tests/`; this file names symbols as `path.py::symbol`.

Other documents: equations and the ABCD algorithm in [`docs/algorithm.md`](algorithm.md); procedures (setup, runs, conversion, analysis, library use, verification and tests) in the [guide](amac_3d_guide.md); signatures in [`docs/reference/api_reference.md`](reference/api_reference.md); file layouts in [`docs/reference/file_formats.md`](reference/file_formats.md); engine-change gates in [`docs/reference/gate_methodology.md`](reference/gate_methodology.md); measurements in [`docs/results/project_status.md`](results/project_status.md). Commit identifiers quoted with a measurement name engine states in the development history from which this release was prepared; that history is not part of this repository.

## 1. Repository tree

Directories marked *(data)* hold stored inputs, outputs or records. Code must not be added there.

| Path | Role |
|---|---|
| `src/amac3d/` | Engine package: 19 modules (section 3). |
| `run/` | The case runner only: `python -m run <case-file> <ID>`. `case.py` loads, resolves and checks cases and owns the run guards (`preflight`: inputs exist, no overwrite without `--force`); `__main__.py::execute` runs one resolved case. |
| `cases/<case>/` | One self-contained case per folder (`adjoint`, `cross`, `cylinder`): the case file `input/configs/<case>.toml` with each run's inputs, metric sha256 and generator recipe; the case's own geometry (`input/geom/`), meshes (`input/mesh/`) and metric fields (`input/metric/`); local run outputs in `output/<ID>/` ([file formats §10](reference/file_formats.md#10-case-files-casescaseinputconfigscasetoml)). |
| `tools/analytic_metric.py` | `python -m tools.analytic_metric`: writes `.sol` fields from registered analytic metrics (`cross`, `cylinder`, `uniform`) and computes a metric's complexity over the unit cube (`complexity`). |
| `tests/data/` *(data)* | Test- and bench-only inputs: STEP models `cylinder.step`, `sphere.step` and metric fields `cross_1241_s0.2.sol`, `cross_1241_hmax0.125.sol`. |
| run outputs | Local, under `cases/<case>/output/<ID>/` ([file formats §7](reference/file_formats.md#7-output-directory-tree)); untracked. |
| `tools/convert_mesh.py` | `python -m tools.convert_mesh`: standalone `.msh` → `.vol` converter with geometric surface retagging and ridge edge segments. It stays separate from `amac3d.mesh.mesh_io::convert_msh_to_vol`, which writes neither ridge segments nor reclassified tags; likewise the tests' own file parsers are independent oracles, not merged into the engine readers. |
| `tools/mesh_report.py` | `python -m tools.mesh_report`: histogram figures and summary of a mesh: metric-space and physical-space dihedral angles (computed by `records/diagnostics.py` on `base/kernels.py::dihedral_angles_jit`: records may not import `operators/swap.py`, and matplotlib stays out of the engine) and metric edge lengths. |
| `tools/boundary_fidelity.py` | `python -m tools.boundary_fidelity`: distance from adapted boundary nodes to the EGADS face or edge they belong to. Needs pyEGADS. |
| `tools/` | User analysis tools (the four rows above), developer gates, baseline capture and surface-tag audit (section 12). |
| `tests/` | Unit and integration tests, runner and fixtures (section 12). |
| `tools/baseline/` *(data)* | Frozen gate baselines. |
| `docs/` | Documentation; the [guide](amac_3d_guide.md) is the entry point. |
| `setup.sh`, `activate.sh` | Environment: venv build, pin install and install checks, and the optional ESP prebuilt download, extraction and import check (`setup.sh`); venv activation and TBB threading-layer selection (`activate.sh`). |
| `pyproject.toml`, `verify.sh` | The package metadata (distribution `amac-3d`, import package `amac3d`, LGPL-2.1-only), the pinned packages in `[dependency-groups]` (`engine`, `analysis`, `dev`, Ruff included) and the Ruff format and lint configuration; and the one read-only verification command: environment, format check, lint, layers, unit tests, case check. |
| `ESP129/`, `downloads/` | ESP install and its tarball. Not committed. |
| `.venv/` | Pinned virtual environment. Not committed. |

`tools/` is the single home for developer and gate commands. The test discovery command
`python -m unittest discover tests` still collects only tests below `tests/`.

## Layer model

In a checkout the package runs uninstalled: `activate.sh` adds `src/` and the repository root to
`PYTHONPATH`. `pip install .` builds a wheel that holds the `amac3d` package only (`run/`,
`tools/`, `cases/` and `tests/` stay in the checkout). `tools/check_layers.py` checks every package import. A band may import its own
band or a lower one. Imports between bands at the same rank are rejected. The check resolves
relative and function-local imports. Imports inside `if TYPE_CHECKING` are recorded but do not
create runtime dependencies. Band `__init__.py` files contain no imports.

| Rank | Band | Modules | Purpose |
| ---: | --- | --- | --- |
| 0 | `base` | `adjacency`, `kernels`, `parallel` | Low-level mesh primitives and parallel kernels |
| 1 | `numerics` | `metric` | Tensor operations and quality formulas |
| 2 | `topology` | `cavity`, `octree`, `search`, `cleanup` | Local connectivity and spatial lookup |
| 3 | `geometry` | `egads_adapter`, `projection`, `intersection` | Boundary projection and geometric validity |
| 4 | `mesh` | `grid`, `mesh_io` | Mesh container and file bridge |
| 5 | `records` | `diagnostics` | Derived mesh measurements |
| 6 | `operators` | `split`, `collapse`, `swap`, `smooth` | Local mesh mutations |
| 7 | `drivers` | `adapt` | Adaptation cycle |

The order follows the runtime import graph. `Grid` constructs its mesh through the lower
metric, topology and geometry services; six lower modules refer to `Grid` only in type
annotations. No arithmetic or algorithm contract depends on this directory layout.

## 2. Data flow

```
.geo ──mesh_io.import_geo──┐
.vol ──mesh_io.import_mesh─┼─► Grid.from_mesh ──► Grid (background: metric from .sol)
.sol ──mesh_io.import_metric┘          │
.step ──EgadsModel + build_topo_map (optional, egads_path)
                                   │
            Grid.from_mesh(..., metric_function=background.metric)
                                   ▼
                         Grid (working mesh)
                                   │
                    adapt.adapt(grid, iterations, output_dir, ...)
                     ├─ per iteration: swap / collapse / smooth / split passes
                     ├─ mesh_io.export_mesh / mesh_io.export_vol ──► bridge_<i>.msh | .vol
                     └─ diagnostics.AdaptationTracker ──────► adaptation_history.json
                                   ▼
          mesh_io.export_mesh (driver) ──► final .msh / .vtk
          mesh_io.convert_msh_to_vol or tools/convert_mesh.py ──► .vol
```

The run drivers build two grids from the same `.geo`. The background grid reads the `.sol` and stays unmodified; the working grid samples its metric through `background.metric`, a callable stored as `Grid.bgMetricFunction`. Every node that moves or is created re-samples through that callable (`Grid.resample_node_metric`), so the metric field follows the nodes instead of staying frozen at load-time positions. `Grid.metric(x, y, z)` on the background grid locates the containing tet (`search.locate`) and blends the four vertex log-metrics with barycentric weights.

`Grid.from_mesh` order: parse `.geo` (when a path is given) and `.vol`; construct the `Grid` (winding normalisation, boundary extraction, per-face surface tags, CSR ball, classification); attach the metric (`.sol` array, or the callable evaluated at every node); build face adjacency and the point octree; load the EGADS model and topology map when `egads_path` is set.

`adapt` runs the iterations in one process (section 11), writes one bridge file per iteration and the history JSON. It returns the mutated grid; the caller exports the final mesh.

## 3. Module ownership

Signatures and return contracts: [api_reference.md](reference/api_reference.md).

| Module | Owns | Main public symbols | Reads / calls |
|---|---|---|---|
| `adapt.py` | Outer loop: phase sequencing, annealed gate parameters, flat-tet QC and repair, bridge export, history, convergence termination | `adapt` | split, collapse, swap, smooth, mesh_io, diagnostics, parallel, kernels (`warmup`) |
| `grid.py` | Mesh state, construction, classification, compaction, metric re-sampling, active-edge cache | `Grid`, `validate_mesh`, `POINT_*` | mesh_io, metric, adjacency, octree, search, kernels, egads_adapter (lazy) |
| `split.py` | Edge split (ℓ_M > √2): split point, shell re-tiling, boundary projection of the new node, sub-edge band | `split_pass`, `split_edge`, `subdivide_shell`, `bdy_edge_subdivide`, `split_quality`, `count_hanging_nodes` | metric, cavity, projection, intersection, kernels |
| `collapse.py` | Edge collapse (ℓ_M below threshold), boundary-hierarchy direction, duplicate-cell test, flat-tet repair | `collapse_pass`, `collapse_edge`, `check_duplicate_cell`, `check_link_condition`, `collapse_tet_quality`, `collapse_len_quality`, `repair_flat_tets` | metric, cavity, projection, intersection, diagnostics, kernels |
| `swap.py` | Edge swaps and 2→3 face swaps with Freitag adaptive thresholds | `local_reconnection`, `get_edge_swap_configs`, `perform_edge_swap`, `compute_adaptive_thresholds` | metric, cavity, adjacency |
| `smooth.py` | Pliant-spring vertex smoothing, ridge → surface → interior | `smooth_pass`, `smooth_tet_node`, `smooth_boundary_node` | metric, cavity, projection, intersection, parallel, kernels, egads_adapter (bounding box) |
| `projection.py` | Boundary projection and surface classification (section 9) | `project_to_surface`, `project_to_curve`, `classify_point_to_surface`, `build_bezier_patch`, `compute_vertex_normals` | metric, adjacency, cavity, egads_adapter (lazy) |
| `egads_adapter.py` | pyEGADS wrapper, surface ID/`ednr` ↔ EGADS topology map | `EgadsModel`, `TopoMap`, `build_topo_map`, `project_to_*_egads`, `classify_point_egads`, `get_bounding_box` | pyEGADS (imported inside functions only) |
| `metric.py` | Riemannian primitives: lengths, Knupp quality, log/exp, Log-Euclidean interpolation, LL gate, volumes | see API reference | numpy, kernels (lazy) |
| `kernels.py` | Numba JIT kernels (section 10) | `check_local_intersection_jit`, `*_candidate_scan_jit`, `compute_edge_active_jit`, `compact_arrays_jit`, `warmup` | numba |
| `intersection.py` | Local self-intersection guard (wrapper over the JIT kernel) | `check_local_intersection`, `segment_triangle_intersect`, `point_in_tet` | kernels, metric |
| `parallel.py` | The coloured-smoothing size threshold (section 11) | `SMALL_MESH_NODES` | none |
| `diagnostics.py` | Diagnostics and history (read-only on the grid) | `compute_edge_lengths`, `compute_element_qualities`, `min_element_quality`, `compute_complexity`, flat-tet predicates, metric- and physical-space dihedral angles, `AdaptationTracker`, `IterationRecord` | metric, cavity, kernels |
| `mesh_io.py` | File readers and writers, in-process `.msh` → `.vol` converter, validators | `import_geo`, `import_mesh`, `import_metric`, `export_mesh`, `export_vol`, `convert_msh_to_vol`, `validate_*_file` | adjacency |
| `cavity.py` | Connectivity queries (shell, edges, faces, neighbours); reads no coordinates or metric | `shell_of_edge`, `is_bdy_edge`, `collect_edges`, `collect_faces`, `nodes_around_node`, `edges_around_node`, `boundary_faces_of_node`, `collect_tet_faces`, `collect_tet_edges` | grid fields |
| `adjacency.py` | Packed face keys and face adjacency (the only sanctioned face-to-tet lookup) | `pack_face`, `unpack_face`, `build_adjacency` | none |
| `search.py` | Point location by barycentric ray-walk with octree seed and brute-force fallback | `locate`, `traverse` | metric, kernels, grid octree/adjacency |
| `octree.py` | Point octree for nearest-node queries | `PointOctree`, `build_point_octree` | metric |
| `cleanup.py` | Mesh hygiene: degenerate, duplicate, non-manifold overlap and floating-cavity removal | `clean_mesh` | metric, grid |

`adjacency.pack_face` packs three vertex indices as `(a << 40) | (b << 20) | c` after sorting. Keys are exact for node indices below 2^20 = 1,048,576; larger meshes overflow the 20-bit fields and produce colliding keys. `faceSurfMap`, `build_adjacency` and the split and collapse face remaps all depend on this key.

`clean_mesh`, `validate_mesh` and `count_hanging_nodes` are not called by `adapt` or the run drivers; tests and manual diagnostics call them.

### Operator guards

Each operator applies these checks before it commits (the algorithm is in [algorithm §6](algorithm.md#6-operator-acceptance)).

| Operator | Checks, in evaluation order |
|---|---|
| Collapse (`collapse._apply_collapses`) | dead/flag check → metric length re-verify → boundary hierarchy and surface/curve compatibility (`_normalise_collapse_direction`) → duplicate-cell test (`check_duplicate_cell`; it also rejects a merge that recreates a face of a live tet outside the shell) → post-collapse edge band with no-worse escape (`collapse_len_quality`) → `collapse_tet_quality`: signed volume ≥ 1e-12, boundary-face quality ≥ 1e-8, LL gate on the worst tet quality, boundary crease, and `check_local_intersection` unless every node of the cavity is interior. After a boundary collapse, `_reproject_surviving_node` skips a projection that leaves any live tet of the ball with signed volume below 1e-12 |
| Flat-tet repair (`collapse.repair_flat_tets`) | metric-length candidate gate bypassed; boundary hierarchy → `check_duplicate_cell` (the ordinary path's manifold test) → `collapse_tet_quality(q_r=inf, q_a=1e-8)` → `collapse_len_quality` with its default band. The caller runs `cleanDeadElements` after a non-zero return. `check_link_condition` remains only as the reference implementation that `tests/operators/test_duplicate_cell_condition.py` compares against; the rejection-counter naming is in the [API reference](reference/api_reference.md). |
| Split (`split._apply_splits`) | dead check → length re-verify → `shell_of_edge` → complete shell (`_is_complete_shell`: closed ring, or open fan whose two end faces are boundary faces) → `split_quality`: sub-tet signed volume ≥ 1e-12, LL gate with relative floor, `check_local_intersection` → sub-edge band (`_split_subedge_ratios_ok`) → commit, then `_new_split_tets_valid` after boundary re-projection (restores the validated point if a sub-tet degenerates). A new boundary node takes its surface from the surfaces of its face's vertices, decided by distance (`projection.classify_point_to_surface`), and a ridge node projects only through edges whose two endpoints lie on that ridge (`projection.project_to_curve`) |
| Swap (`swap.local_reconnection`) | skip edges whose two endpoints both have `pointLevels ≥ 1` (surface-surface, surface-ridge, ridge-ridge and corner pairs alike) → per configuration: cavity volume conserved (`_swap_conserves_volume`), positive volumes, no duplicate tet → accept on Freitag criterion (new worst > old worst) or, for edge swaps only, on the metric-quality LL gate → `perform_edge_swap` re-checks manifold and volume |
| Smooth (`smooth`) | trial position from pliant forces with up to 4 backoff halvings, clamped to the domain (EGADS bounding box, else `.geo` planes) → trial quality ≥ `q_a` and > old quality − 1e-8 → `check_local_intersection` → commit and `resample_node_metric` |

The split boundary-edge decision has two parts. `_apply_splits` treats an edge as a boundary edge when its shell is an open fan (some ring vertex appears in only one shell tet; those vertices give the parent boundary faces whose `faceSurfMap` tags the split re-keys). Projection of the split point (`get_projected_midpoint`) and boundary classification of the new node (`bdy_edge_subdivide`, then `Grid.reclassify_node`) additionally require both endpoints in `grid.bdyPointsSet` (`cavity.is_bdy_edge`, which collapse also uses). An open-fan edge always has both endpoints on the boundary, so the open-fan test decides in practice.

The swap boundary guard (`pointLevels[a] >= 1 and pointLevels[b] >= 1`) skips every edge whose endpoints are both off the interior, so no swap changes an edge between two boundary nodes.

## 4. The `Grid` data structure

`src/amac3d/mesh/grid.py::Grid` is the single mesh container. Every operator reads and mutates its fields in place.

### Fields

`Np` = node slots including dead ones; `Nt` = tet slots including dead ones. The `Grid` fields
and methods with camelCase names (`ballOfNode`, `bdyPoints`, `cleanDeadElements`) keep them;
new identifiers are snake_case.

| Field | Shape / type | Meaning and invariants |
|---|---|---|
| `coordinates` | `float64[3Np]` | `[x0,y0,z0, x1,…]`. Dead nodes hold NaN. |
| `tetrahedra` | `int32[4Nt]` | 0-based vertex indices. Dead tets are `[-1,-1,-1,-1]`. Positive signed volume after load (`_normalise_tet_orientation` swaps vertices 2 and 3 of any negative tet; runs inside `Grid.__init__`). `swap.local_reconnection` converts it to a Python list for the duration of the pass and back to `int32` on return. |
| `metricMesh` | `float64[6Np]` | Per-node SPD tensor `[M11,M12,M13,M22,M23,M33]` (section 5). Empty when no metric was given. Collapse writes `-1` into a dead node's six entries. |
| `metricLog` | `float64[6Np]` | `log(M)` per node, same packing; built in one batched `eigh` (`_assign_node_metric_log` → `metric.log_metric_batch`) and updated per node by `resample_node_metric` and `subdivide_shell`. |
| `bgMetricFunction` | callable or `None` | `f(x, y, z) → [6 floats]`. Set when `from_mesh` receives `metric_function`; drives `resample_node_metric`. |
| `dead_mask` | `bool[Np]` | Authoritative dead-node test. Never test coordinates for NaN. |
| `ball_ptr`, `ball_idx` | `int32[Np+1]`, `int32[Σ]` | CSR list of incident tets per node, built from `tetrahedra` by `kernels.build_ball_csr_jit`. Rebuilt only by `__init__`, `refresh_ball_csr` and `cleanDeadElements` (invariants below). |
| `ballOfNode` | property → `dict[int, list[int]]` | Lazy dict view built from the CSR on first access (`_ball_dict`); operators that mutate topology update this dict. `ball_of(node)` returns the dict entry when the dict exists, else the CSR slice. |
| `adjacents` | `list[int]` (4Nt) | Face adjacency from `adjacency.build_adjacency`; `-1` on boundary faces. |
| `adjPointTets` | `list[int]` (Np) | One incident tet per node; seeds `search.locate`. |
| `octree` | `PointOctree` | Nearest-node index from `octree.build_point_octree`. |
| `pointLevels` | `list[int]` (Np) | 6-level classification (section 6). Collapse writes `-1` for the dying node. |
| `nodeAge` | `list[int]` (Np) | Stuck-node counter. `smooth_pass` resets it on a move and increments it otherwise for ridge, surface and interior nodes; `collapse` resets the surviving node and increments a candidate that found no admissible collapse; collapse candidates above `collapse.MAX_COLLAPSE_NODE_AGE` (20) are skipped. Split appends 0. `adapt` reads `max(nodeAge)` for convergence termination. |
| `faceSurfMap` | `dict[int, int]` | Packed face key (`adjacency.pack_face`) → surface ID. Authoritative per-face boundary tag. Seeded geometry-first by `_classify_face_geo` (all three vertices on the analytical surface and, for a plane, normal alignment > 0.99; smallest surface ID wins a tie), falling back to the `.vol` face-descriptor tag `surfnr + 1`. Re-keyed by split and collapse, remapped by `cleanDeadElements`. |
| `bdyPoints`, `bdyPointsSet` | `list[int]`, `set[int]` | Nodes on a boundary face. The set mirrors the list for O(1) lookup; `reclassify_node`, `cleanDeadElements`, `split.bdy_edge_subdivide` and `collapse._bdy_edge_collapse` keep both. Deregistration leaves `-1` placeholders in the list until compaction. |
| `bdyFacePoints` | `list[int]` | Boundary nodes that are neither ridge nor corner. |
| `bdyEdgePoints` | `list[(node, ednr)]` | Ridge nodes with their curve number. |
| `bdyFaceMap` | `dict[int, int]` | Node → surface ID (secondary, node-keyed). |
| `bdyEdgeMap` | `dict[int, int]` | Node → curve number `ednr`. |
| `cornerPoints` | `list[(node, set[ednr])]` | Nodes on three or more distinct edge-segment curves. |
| `cornerPointSurfMap` | `dict[int, set[int]]` | Ridge/corner node → adjacent surface IDs (from the `.vol` edge segments; split-created ridge nodes inherit it through `_inherit_corner_surfs`). Read by the collapse compatibility rule and the smoothing filter that admits a ridge or corner neighbour only on the same surface. |
| `cornerEdgeMap` | `dict[(int,int), int]` | Corner pair → shared `ednr`; used when splitting a corner-corner edge. |
| `solidData` | `dict` or `None` | `mesh_io.import_geo` result: `surfaceList` (plane/sphere dicts with `surf_id`) and `classifyPointToSurface`. |
| `xMin`…`zMax` | `float` | Bounding box; recomputed by `cleanDeadElements`. |
| `egadsModel`, `topoMap` | `EgadsModel`, `TopoMap` or `None` | Set by `from_mesh(..., egads_path=…)`. Used only by the serial boundary projection. |
| `_mesh_version` | `int` | Monotonic counter keying `_geom_cache` (edges and vertex normals for projection) and `_diag_cache` (one cached result each for `compute_edge_lengths` and `compute_element_qualities`). |
| `_active_scan_edges`, `_active_scan_edge_list`, `_active_edge_frac` | `int32[N_active,2]` or `None`, `list` or `None`, `float` | Active-edge cache: the non-conforming edges (ℓ_M outside [1/√2, √2]) and their fraction. `None` / `1.0` means "scan the full edge list". |
| `_prev_tet_idx` | `int` | Last tet found by `Grid.metric`; seeds the next `locate`. |

### Invariants

- **Dead nodes.** `dead_mask` decides. Section 7 lists every sentinel.
- **Per-node arrays grow and shrink together.** `split.subdivide_shell` appends to `coordinates`, `dead_mask`, `metricMesh` and `metricLog` and adds a `ballOfNode` entry; `_apply_splits` appends to `nodeAge` and `pointLevels`. `cleanDeadElements` compacts all of them.
- **Compaction.** `Grid.cleanDeadElements` first merges coincident live nodes (spatial hash at tolerance 1e-10, the lowest index survives, the higher boundary level and its maps transfer) and kills degenerate and duplicate tets; then `kernels.compact_arrays_jit` compacts coordinates, metrics and tets; then it remaps every node-keyed structure (`pointLevels`, `nodeAge`, `bdy*` lists and maps, `faceSurfMap`, `cornerPointSurfMap`, `cornerPoints`, `cornerEdgeMap`), rebuilds the CSR ball, `dead_mask`, bounding box, adjacency, `adjPointTets` and octree, clears the active-edge cache and bumps `_mesh_version`. Boundary maps are valid for lookup only after this call. `TopoMap.node_map` is keyed by load-time node index and is not remapped; no engine code reads it after `build_topo_map`.
- **`_mesh_version`.** Bumped by `reclassify_node`, `resample_node_metric` (on every call, even without a background function), `cleanDeadElements`, and every committed swap (`swap.perform_edge_swap` for edge swaps, `swap.local_reconnection` for face swaps). Split reaches it through `resample_node_metric` and `reclassify_node`, collapse through `reclassify_node`, smoothing through `resample_node_metric`. `adapt._run_swap` also calls `cleanDeadElements` after any pass with at least one swap.
- **CSR ball staleness.** Operators update the `ballOfNode` dict, not the CSR. Every operator leaves `tetrahedra` and the dict consistent at each commit (dead tets are `[-1,-1,-1,-1]`, a dead node has an empty ball), so a CSR built from `tetrahedra` holds the same tet set per node as the dict; only the order within a ball may differ, and `check_local_intersection_jit` returns an OR over candidates, so the order does not change its result. `check_local_intersection` rebuilds the CSR from `tetrahedra` with `kernels.build_ball_csr_jit` when `Grid.csr_is_stale()` is true; a test stand-in without `refresh_ball_csr` falls back to building from the dict. `Grid._topo_version` counts committed topology changes: `split.subdivide_shell`, `collapse.collapse_edge`, each committed swap in `swap.py`, `cleanDeadElements` and the `ballOfNode` setter bump it. The CSR records the version it was built at (`_ball_csr_topo_version`), and `csr_is_stale()` also keeps the size check. `_mesh_version` is not used for this, because `resample_node_metric` bumps it on every smoothing move. `check_local_intersection` stores its rebuild back on the grid (`Grid.refresh_ball_csr`, which calls `Grid.set_ball_csr`; the dict stays authoritative), so the CSR is rebuilt at most once per topology version.
- **Active-edge cache.** `adapt` calls `Grid.update_active_edges` at iteration start and again after the re-anneal before refinement; `compute_edge_active_jit` marks each edge, and the cache is stored only when 0 < N_active < N_edges. `split_pass` scans `Grid.get_scan_edges()` (the cached list, else the full `cavity.collect_edges`). `collapse_pass` always scans the full edge list: its removal-flag pipeline needs every short edge at every node. `cleanDeadElements` and `clear_active_edges` (called by `adapt` after the split pass) invalidate the cache.
- **Rebuilt-at-compaction structures.** `adjacents`, `adjPointTets` and `octree` describe the mesh at the last `from_mesh` or `cleanDeadElements`. Only the background grid uses them for point location, and the background grid is never mutated.

## 5. Metric tensor storage

Each node carries a symmetric positive-definite 3×3 tensor packed as six floats in upper-triangular row-major order `[M11, M12, M13, M22, M23, M33]`. The same packing is used by `.sol` files, `metricMesh`, `metricLog`, `bgMetricFunction` return values, every kernel and every registered analytic metric. Interpolation between tensors is Log-Euclidean (`metric.edge_metric_interpolate`, `Grid.metric`), never component-wise linear. `metric.log_metric` clamps eigenvalues at `EIG_FLOOR = 1e-300` before the logarithm. The formulas are in the [algorithm guide](algorithm.md).

## 6. Node classification

`src/amac3d/mesh/grid.py` defines six levels:

| Level | Constant | DOF | Projection target | Assigned by |
|---|---|---|---|---|
| 0 | `POINT_INTERIOR` | 3 | none | not on a boundary face |
| 1 | `POINT_SURFACE` | 2 | `projection.project_to_surface` | on a boundary face, not on an edge-segment curve |
| 2 | `POINT_RIDGE` | 1 | `projection.project_to_curve` | endpoint of edge segments of exactly one curve (`ednr`) |
| 3 | `POINT_CORNER` | 0 | immovable | endpoint of edge segments of three or more curves |
| 4 | `POINT_INTERFACE` | n/a | reserved | not assigned |
| 5 | `POINT_LOCKED` | n/a | reserved | not assigned |

`Grid.classifyPoints` derives levels from the `.vol` `edgesegmentsgi2` section (curve numbers per endpoint) and the boundary-face set; a node on segments of exactly two curves gets no ridge or corner entry and falls to level 1 if it lies on a boundary face. A mesh file without edge segments therefore yields only levels 0 and 1. `Grid.reclassify_node` repairs one node after a local change: it demotes a node with no boundary face to level 0 and strips its boundary registration, promotes an interior-labelled node on a boundary face to level 1 (surface ID from the majority tag of its incident faces, else geometry), and keeps an existing ridge or corner level while the node stays on the boundary.

The levels govern three behaviours:

- **Collapse direction** (`collapse._normalise_collapse_direction`): the lower-level node dies, `pointLevels[collapsed] ≤ pointLevels[surviving]`; an interior node dies before a boundary node; a corner never dies. Compatibility: a dying surface node needs the same surface ID as a surviving surface node, or membership in the surviving ridge or corner node's `cornerPointSurfMap`; a dying ridge node needs the same `ednr` as a surviving ridge node, or membership in the surviving corner's curve set. The function returns `None` when no legal direction exists. `_apply_collapses` resets the dying candidate to the scanned node before each incident edge, so a direction swap made for one edge does not carry into the next attempt.
- **Smoothing order**: ridge nodes, then surface nodes (both serial Gauss-Seidel), then interior nodes; corners never move.
- **Split projection**: the endpoint level pair selects the target (surface-surface with a shared surface ID, surface-ridge, surface-corner → surface; ridge-ridge with a shared `ednr`, ridge-corner, corner-corner with a `cornerEdgeMap` entry → curve; otherwise the nearest surface).

## 7. Dead-element sentinels

| Entity | Sentinel | Written by |
|---|---|---|
| Node | `dead_mask[i] = True` and `coordinates[3i:3i+3] = NaN` | `collapse.collapse_edge`, coincident-node merge in `cleanDeadElements` |
| Node metric | `metricMesh[6i:6i+6] = metricLog[6i:6i+6] = -1` | `collapse.collapse_edge`. Kernels treat `m[0] == -1` as "no metric" |
| Node level | `pointLevels[i] = -1` | `collapse.collapse_edge` |
| Tet | `tetrahedra[4t:4t+4] = [-1,-1,-1,-1]`; tests check the first entry | collapse, split re-tiling, swap, `cleanup.clean_mesh`, `cleanDeadElements` (degenerate and duplicate tets) |

Sentinels let a pass mutate in place without reallocation. `cleanDeadElements` removes them; adapt calls it after each collapse-to-quiescence loop, after every swap pass with at least one swap, and after a non-zero flat-tet repair.

## 8. Loseille-Löhner gating per operator

`metric.check_loseille_lohner_gate(q_old, q_new, q_r, q_a)` accepts when `q_new ≥ q_old / q_r` and `q_new ≥ q_a`. `adapt` computes the annealed `q_a` and the post-operation edge band with `_anneal_parameters` at iteration start and again before Phase C, and passes per call site the `q_r`, `q_a` and band values listed in [algorithm §5](algorithm.md#5-the-loseillelohner-gate) (per operator), [§7.1](algorithm.md#71-abcd-cycle) (per phase) and [§7.2](algorithm.md#72-annealed-gates-and-the-ratcheting-edge-band) (annealing and band). `enable_swap=False` removes every swap call.

Two operators do not take `q_r` as a plain gate. `adapt` holds `q_r_smooth_1 = 1.03` and `q_r_smooth_2 = 1.00` and passes them to the swaps that follow smoothing (B2, D2), not to smoothing:

- **Smooth.** `smooth_pass`, `smooth_tet_node` and `smooth_boundary_node` have no `q_r` parameter. A move is accepted when the trial ball quality is at least `q_a` and greater than the old ball quality minus `QUALITY_IMPROVEMENT_TOL = 1e-8` (the no-worse rule).
- **Swap.** The LL gate with `(q_r, q_a)` applies only as the second acceptance path for edge swaps, when the Freitag dihedral criterion rejects the best configuration. Face swaps accept on the selected criterion alone.

## 9. Boundary projection dispatch

| Function | Tier 1 | Tier 2 | Tier 3 |
|---|---|---|---|
| `projection.project_to_surface(point, grid, surf_id)` | EGADS: `project_to_surface_egads` when `grid.egadsModel` and `grid.topoMap` are set and `surf_id` is mapped (`EG_invEvaluate` then `EG_evaluate`) | Analytical: plane or sphere from `solidData['surfaceList']` with matching `surf_id` | Discrete: nearest boundary triangle on `surf_id` (by `faceSurfMap`, else vertex membership), PN-triangle cubic Bézier patch (Vlachos 2001) from cached vertex normals |
| `projection.project_to_curve(point, grid, ednr)` | EGADS: `project_to_curve_egads` when `ednr` is mapped | none (no analytical curve tier) | Discrete: nearest ridge segment on `ednr`, point on the straight segment (the quadratic Bézier control point carries a zero normal offset) |
| `projection.classify_point_to_surface(x, y, z, grid)` | EGADS: nearest mapped face | none | Discrete: nearest boundary triangle; its `faceSurfMap` tag, else a vertex's `bdyFaceMap` entry. The boundary-face list (faces in exactly one tet, dead tets included, in order of first appearance) comes from `projection._boundary_face_list`, a vectorised scan cached on the grid keyed on `_topo_version` and the tet count; the first face at the minimum distance wins a tie |

An EGADS function returns `None` (or `-1` for classification) on a missing mapping or an `EG_invEvaluate` failure, and the dispatcher falls through to the next tier. `build_topo_map` matches each surface ID to the EGADS face nearest the centroid of its tagged triangles and warns when fewer than 95% of those triangles are nearest to that face; it matches each `ednr` to the EGADS edge with the smallest maximum projection distance over the curve's ridge and corner nodes, matches corner nodes to the nearest EGADS node, and logs edges that are not adjacent to any mapped face. `EgadsModel` raises `ValueError` unless the STEP/IGES file holds exactly one body. Projection runs only in the serial boundary sweeps: levels 1 and 2 smooth serially. The metric field still comes from the `.sol` or `bgMetricFunction` when EGADS is active.

The discrete tiers snap ridges along straight segments and filter surface faces permissively by surface ID. A curvature-corrected variant produced boundary protrusion and domain-volume inflation on the default cube; the measured comparison is recorded in [`docs/results/project_status.md`](results/project_status.md#reproducibility-limits).

## 10. JIT kernels

`src/amac3d/base/kernels.py` holds every Numba kernel. All carry `@njit(cache=True, nogil=True)`; `fastmath` is forbidden. `cache=True` keeps compiled kernels on disk, so a run does not recompile them.

| Kind | Kernel | Notes |
|---|---|---|
| Leaf (inlined into callers) | `_signed_volume_jit`, `_gamma_m_gamma_jit`, `_gamma_m_gamma_scalar_jit`, `_det_metric_jit`, `_segment_triangle_intersect_jit`, `_point_in_tet_jit`, `_length_in_metric_jit`, `_tet_quality_jit`, `_metric_bilinear_jit` | `metric.signed_volume`, `gamma_m_gamma`, `det_metric`, `length_in_metric` and `tet_quality` delegate to these through lazy imports. `intersection.segment_triangle_intersect` and `point_in_tet` stay pure-Python reference implementations. |
| Whole loop, serial | `check_local_intersection_jit` | CSR-ball candidate gathering, AABB pre-filter, shared-vertex skip, Möller-Trumbore edge-face tests both ways, centroid containment. Serial: it runs inside the `prange` body of `smooth_colour_trials_jit`, and a reintroduced forked worker must not call a `parallel=True` kernel. |
| Whole loop, `parallel=True` (`prange` over edges) | `collapse_candidate_scan_jit`, `split_candidate_scan_jit`, `compute_edge_active_jit` | Called from the serial dispatch paths in the parent. Edges with out-of-range indices or a `-1` metric are marked active by `compute_edge_active_jit`; dead-node edges are not. |
| Whole loop, serial | `compact_arrays_jit` | Prefix-sum node map and scatter for `cleanDeadElements`; empty metric inputs give length-0 outputs. |
| Whole loop, serial | `build_ball_csr_jit` | Node-to-tet CSR from flat `tetrahedra` (counts, prefix sum, fill in tet order; a tet whose first entry is `-1` is skipped). Backs `Grid._build_ball_csr` and the stale-CSR rebuilds. |
| Whole loop, serial | `_bary_coords_tet_jit`, `traverse_jit`, `brute_force_locate_jit` | Exact ports of `metric.bary_coords_tet`, `search.traverse` and the brute-force step of `search.locate` (same tolerances, summation order, exit-face tie-break and cycle test), so `Grid.metric` returns bit-identical tensors. `search.locate` keeps its three steps in Python and calls these kernels; the int32 copy of `adjacents` is cached on the grid keyed on `_mesh_version`. |
| Whole loop, serial | `ball_min_quality_jit`, `tet_volume_quality_jit`, `edge_length_nodes_jit` | Gate evaluation on node indices: the minimum quality over a ball with an optional moved node (`smooth._evaluate_quality_arrays`), signed volume and quality of one tet with an optional overridden node and metric (`collapse.collapse_tet_quality`, `split.split_quality`), and the metric length of an edge (`collapse.collapse_len_quality`). They call the same leaf kernels in the same order as the `metric.py` wrappers, so every accept/reject decision is unchanged; Python keeps the dead-node checks and branch order. |
| Whole loop, serial | `pliant_force_sum_jit` | The pliant smoothing force summed over a given neighbour list in list order, bitwise equal to accumulating `smooth._pliant_force_arrays` (skipped neighbours still add +0.0). Used by `smooth._pliant_force_total` (`smooth_tet_node`, `smooth_boundary_node`) and `_smooth_one_node_jit`. |
| Whole loop, serial | `tet_qualities_jit`, `ma_weights_jit`, `complexity_jit`, `flat_tet_mask_jit` | Exact ports of the per-iteration diagnostics in `diagnostics.py`: Knupp quality of every live tet (also `min_element_quality`), Marcum-Alauzet weights from batched element-mean metrics (`metric.exp_metric_batch`, bitwise equal to per-row `exp_metric`), continuous complexity in the old accumulation order, and the `tet_is_flat` predicate over all tets. |
| Whole loop, serial | `dihedral_angles_jit`, `solid_angle_jit`, `tet_angle_measures_jit` | Exact ports of the swap angle measures on node indices: the six dihedral angles of a tet (`swap.dihedral_angle`), the solid angle at a vertex (`swap.solid_angle`), and (minimum dihedral, maximum dihedral, maximum solid angle) in one call for `swap._is_poor_quality` and `swap._evaluate_quality`. They keep the face, pair and summation order, the clamped `acos` and CPython's `min`/`max` and `ValueError` semantics, so the swap pass makes the same swaps. Node indices, not a tet array, because `local_reconnection` evaluates candidate tets appended to a list. |
| Whole loop, serial | `mesh_angle_extrema_jit` | Exact port of the `swap.compute_adaptive_thresholds` loop: (found, minimum dihedral, maximum dihedral, maximum solid angle) over the live tets, with the same skips (deleted tets, dead nodes, `volume_abs ≤ 1e-12`) and CPython's `min`/`max` semantics (first value kept, replaced on strict comparison), through `tet_angle_measures_jit`. `compute_adaptive_thresholds` keeps its return dict. |
| Whole loop, serial | `edge_swap_configs_jit` | Exact port of the volume test of `swap.get_edge_swap_configs`: for each pattern, rotation, ring triangle and apex (`v_top` then `v_bot`) it rejects a configuration with a dead node or a tet of `signed_volume ≤ 0`, and returns the valid configurations in the loop order. The shell lookup, the ring construction and the pattern tables stay in Python. |
| Whole loop, serial | `swap_conserves_volume_jit`, `config_min_quality_jit` | Exact ports of `swap._swap_conserves_volume` and `swap._metric_quality_of_new_config` on rows of node indices. The volume guard returns false for a deleted old tet or a dead node, sums `abs(signed_volume)` over the old tets and then the new tets in row order, and accepts when the totals agree within `tol · max(1, old total)`. The quality kernel takes the minimum of the `tet_volume_quality_jit` quality over the rows, keeping CPython's `min` semantics (replace on strict `<`). `swap._metric_quality_of_config` calls `tet_volume_quality_jit` directly. The swap wrappers gather the node ids of the few shell tets in Python, because `local_reconnection` holds `tetrahedra` as a list. |
| Whole loop, serial | `swap_score_configs_jit` | Exact port of the edge-swap configuration scoring in `swap.local_reconnection` for the `min-dihedral` criterion: per configuration, in order, the volume guard (`swap_conserves_volume_jit`, when a shell is given), then per tet `-1e6` for a dead node or `signed_volume ≤ 1e-15`, else the minimum dihedral angle; it keeps the first configuration with the strictly greatest minimum. Returns `(index, minimum)`, index `-1` when none is kept. Other criteria and configurations of unequal size take the Python loop. |
| Whole loop, serial | `_sort4_jit`, `duplicate_cell_jit`, `collapse_len_quality_jit`, `collapse_tet_local_jit` | Exact ports of the collapse gates on node indices and small ball arrays built from `ballOfNode`: the duplicate-cell test (`collapse.check_duplicate_cell`), the post-collapse edge-length band with the no-worse clause (`collapse.collapse_len_quality`; it gathers the neighbours itself, which is exact because the result does not depend on their order), and the tet part of the collapse quality gate (old worst quality, signed volume, quality early exit, Loseille-Lohner gate). Face qualities, the crease and the intersection checks stay in Python and run after the tet part passes. |
| Whole loop, serial | `node_neighbours_csr_jit`, `greedy_colour_jit` | Sorted unique neighbours per node as a CSR; greedy distance-2 colouring of a candidate mask in increasing node index (no two candidates within two edges share a colour). |
| Whole loop, `parallel=True` (`prange` over nodes) | `smooth_colour_trials_jit` | One colour class of the coloured interior smoothing: per node the force, backoff, domain clamp, ball quality and intersection check (serial helpers `_smooth_one_node_jit`, `_clamp_trial_jit`), writing only a trial position and an accept flag. Runs in the engine process; commits stay serial. |

`kernels.warmup()` is plain Python. `adapt` calls it at entry so compilation and typing errors surface before the first pass. `kernels.py` imports no engine module, so a module may import it at module level (`search`, `split`, `collapse`, `report`) or inside a function body (the others, and the `metric.py` wrappers). `activate.sh` selects and enforces the TBB threading layer (setup in [guide §2](amac_3d_guide.md#2-install-and-activate)).

## 11. Parallel plumbing

Parallelism is Numba threads inside the one engine process, in the four `parallel=True` kernels of `src/amac3d/base/kernels.py`: `collapse_candidate_scan_jit`, `split_candidate_scan_jit`, `compute_edge_active_jit` and `smooth_colour_trials_jit` (the coloured interior smoothing). No operator dispatches to worker processes, and the engine has no process pool or shared memory. A reintroduced pool must guard CSR reads, handle per-worker state and shared-memory cleanup safely, keep the TBB layer (Numba installs fork handlers for `tbb` but not for `omp`) and call no `parallel=True` kernel from a worker.

`src/amac3d/base/parallel.py` holds:

| Element | Contract |
|---|---|
| `SMALL_MESH_NODES = 2000` | Interior-node count at or above which `smooth_pass` runs `_smooth_pass_coloured`; read at call time. |

Users:

- `split_pass` and `collapse_pass` run their serial bodies, whose candidate scans are `prange` kernels, and accept `engine_pool` only for call compatibility.
- `smooth_pass`: below `SMALL_MESH_NODES` interior nodes it runs `_smooth_pass_serial`; at or above, `_smooth_pass_coloured`: levels 2 and 1 serial, then one `prange` call of `kernels.smooth_colour_trials_jit` per distance-2 colour class on the live arrays, and a serial commit through `_commit_if_safe` (quality re-check and `resample_node_metric`, no intersection re-check). The result does not depend on the thread count.
- `diagnostics.compute_edge_lengths` and `compute_element_qualities` run serially.

Every parallel function keeps a `_<name>_serial` fallback. Background-metric evaluation stays serial.

**Threads at run time.** AMAC runs in one process. `adapt` prints the thread count and threading layer at the start of a run (`Parallel: numba threads=…, threading layer=…`). `python -m run <case-file> <ID> --threads N` calls `numba.set_num_threads(min(N, NUMBA_NUM_THREADS))` before the run; the `prange` kernels give identical results at any thread count. Records made before 2026-10-08 and labelled "workers 1", including the superseded 2026-08-05 capture of `accel_baseline.json`, may have run with up to 15 workers ([project status](results/project_status.md#closed-issues)); bit-identity comparisons of such records use one worker.

## 12. Test layout

| Path | Role |
|---|---|
| `tests/<band>/test_*.py`, `tests/integration/test_*.py` | Unittest modules organized by the layer they exercise; integration covers cases, full adaptation, I/O, metric generation, surface tags and the public example workflows (`test_release_workflows.py`). EGADS tests skip when pyEGADS is absent. `test_acceptance_runs.py` starts adaptations and is skipped unless `AMAC_ACCEPTANCE=1`. |
| `tests/fixtures.py` | The one owner of every test input and stored-run path (absolute paths into `cases/<case>/` and `tests/data/`); `load_test_mesh()` (default inputs `cube.geo` and `cube1241.vol` of `cases/cross`, `adj_metric_reorder.sol` of `cases/adjoint`), `ACTIVE_PATHS` resolved at call time, `set_active_paths()`, and `SUITE_MAP`. |
| `tests/runner.py` | Flag runner: `--suite NAME…` (keys of `SUITE_MAP`), `--mesh`, `--geo`, `--metric`, `--vol` overrides pushed into `ACTIVE_PATHS` before tests load, `-v`. Exit code 0 on success. `python -m unittest discover tests` remains the full-suite entry point. |
| `tools/audit_surface_tags.py` | Importable surface-tag auditor with a small CLI; not a test module. |
| `tools/mesh_hash.py` | SHA-256 over sorted live tets and coordinates rounded to 12 significant digits (`mesh_hash(grid)` skips dead nodes through `grid.dead_mask`; `mesh_hash_msh(path)`). |
| `tools/bench.py` | Serial micro-benchmark harness (six timed items on `cube1241.vol` with `tests/data/cross_1241_hmax0.125.sol`). |
| `tools/populate_baseline.py` | Fills `tools/baseline/accel_baseline.json` from an `hmin0.0125` output directory. |
| `tools/bridge_hash_check.py` | Read-only bridge-hash check: bridge hashes of a run directory against `bridge_hashes.all_bridge_hashes` ([gate methodology](reference/gate_methodology.md#toolsbridge_hash_checkpy)). |
| `tools/egads_smoke.py` | EGADS installation gate (unit-cube STEP topology and projection accuracy). |
| `tools/baseline/` *(data)* | `accel_baseline.json` (read by `bridge_hash_check.py`, written by `populate_baseline.py`) and `operator_timings.json` (read by `bench.py --baseline`); capture conditions in the [gate methodology](reference/gate_methodology.md#baseline-files-and-their-capture-conditions). |

`SUITE_MAP['all']` lists every banded test module, matching `unittest discover tests`; the other keys group modules by subject (`tests/fixtures.py::SUITE_MAP`). Tier definitions, hashing rules and gate procedure: [`docs/reference/gate_methodology.md`](reference/gate_methodology.md). Commands and skips: [guide §10](amac_3d_guide.md#10-verification-and-tests).

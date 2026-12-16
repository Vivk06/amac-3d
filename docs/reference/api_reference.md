# AMAC API reference

Scope: public signatures of the `src/amac3d/` package and the `run` package (the case runner), and the command-line interfaces of the repository tools in `tools/`, each with a one-line behaviour and return contract. Status: current. Source of truth: the code; every signature below was checked against the 0.2.0 tree with `inspect.signature` (2026-12-17). Names with a leading underscore are internal and omitted unless a contract depends on them.

Module responsibilities, Grid invariants and gating: [`docs/architecture.md`](../architecture.md). Equations: [`docs/algorithm.md`](../algorithm.md). Usage walkthroughs: the [guide](../amac_3d_guide.md). File layouts: [`file_formats.md`](file_formats.md).

Conventions used by every module: coordinates are `float64` arrays of stride 3, tetrahedra `int32` arrays of stride 4 (0-based), metric tensors six floats `[M11, M12, M13, M22, M23, M33]`. A point argument is a 3-sequence. "Accept/reject" functions that return `int` return `1` for accept and `0` for reject.

## grid.py

Import from `amac3d.mesh.grid`.

| Symbol | Behaviour and return |
|---|---|
| `Grid.from_mesh(geo_path, mesh_path, metric_path=None, metric_function=None, egads_path=None) -> Grid` (classmethod) | Builds a grid from files: `.geo` (or `None` for no analytical surfaces), Netgen `.vol`, and either a `.sol`/`.mtr` path or a callable `f(x, y, z) -> [6 floats]`. With `egads_path` (STEP/IGES) it loads an `EgadsModel` and builds the `TopoMap`; needs pyEGADS. |
| `Grid(mesh_obj, solid_data=None)` | Constructor from an `mesh_io.import_mesh` dict and an optional `mesh_io.import_geo` dict. Normalises winding, extracts the boundary, seeds `faceSurfMap`, builds the CSR ball and classifies nodes. Raises `RuntimeError` on orphan points or an unclassifiable boundary face point. No metric is attached. |
| `Grid.metric(x, y, z) -> list[float]` | Metric at a point: `bgMetricFunction` when set, else Log-Euclidean blend inside the containing tet. Raises `ValueError` when the point lies outside every tet. |
| `Grid.classifyPoints() -> list[int]` | Level per node (0–3) from edge segments and the boundary-face set. |
| `Grid.reclassify_node(node) -> int` | Recomputes one node's level from topology and repairs its boundary registration; returns the new level, `-1` for a dead node. Bumps `_mesh_version`. |
| `Grid.cleanDeadElements() -> None` | Merges coincident nodes, compacts dead nodes and tets, remaps every node-keyed structure, rebuilds CSR ball, adjacency and octree, clears the active-edge cache, bumps `_mesh_version`. |
| `Grid.resample_node_metric(node) -> None` | Re-evaluates `metricMesh` and `metricLog` for one node from `bgMetricFunction` at its current position; no-op without a background function; keeps the old metric when the function raises `ValueError`. Bumps `_mesh_version` on every call. |
| `Grid.update_active_edges() -> None` | Recomputes the compacted list of non-conforming edges with `kernels.compute_edge_active_jit`. |
| `Grid.get_scan_edges() -> (edge_list, edges_arr, n_edges)` | The cached active edges when present, else the full `cavity.collect_edges` list and its `int32 (N, 2)` array. |
| `Grid.clear_active_edges() -> None` | Invalidates the active-edge cache. |
| `Grid.ball_of(node)` | Incident tet indices: the `ballOfNode` dict entry when the dict exists, else the CSR slice; `[]` for an out-of-range node. |
| `Grid.ballOfNode` (property, settable) | Lazy `dict[int, list[int]]` view of the CSR ball. |
| `Grid.refresh_ball_csr() -> None` | Rebuilds the CSR from `tetrahedra` and records it at the current topology version; the dict cache is kept and stays authoritative. |
| `Grid.csr_is_stale() -> bool` | `True` when the CSR was built at an older topology version or its length differs from the node count. |
| `Grid.set_ball_csr(ptr, idx) -> None` | Stores a CSR built elsewhere and records it at the current topology version. |
| `validate_mesh(grid) -> dict` | Counts `duplicate_tets`, `degenerate_tets`, `overlapping_faces` (faces in more than two live tets) and `negative_volume_tets`. |
| `POINT_INTERIOR`, `POINT_SURFACE`, `POINT_RIDGE`, `POINT_CORNER`, `POINT_INTERFACE`, `POINT_LOCKED` | Levels 0–5. |
| `FLATNESS_EPSILON = 1e-15` | Flatness threshold constant. |

Field list and invariants: [architecture §4](../architecture.md).

## adapt.py

Import from `amac3d.drivers.adapt`.

| Symbol | Behaviour and return |
|---|---|
| `adapt(grid, iterations, output_dir='output', enable_swap=True, bridge_format='msh', collapse_sweeps=30, show_collapse_rejections=False, show_split_rejections=False) -> Grid` | Runs up to `iterations` ABCD passes on `grid` in place and returns it. Stops early when the edge-length extremes change by less than 1% for two consecutive iterations (after at least `min(5, iterations)` iterations, with the stuck-node guard). Writes `bridge_<i>` per iteration in `bridge_format` (`'msh'`, `'vol'` or `'both'`) and `adaptation_history.json` into `output_dir` (created if missing). `enable_swap=False` drops every swap pass; `collapse_sweeps` caps each collapse-to-quiescence loop; the two `show_*` flags print rejection breakdowns. |

Module constants: `MAX_COLLAPSE_SWEEPS = 30`, `COLLAPSE_QUIESCENCE_FRACTION = 0.02`, `POST_SPLIT_COLLAPSE_THRESHOLD = 0.6`, `Q_A_CAP = 0.1`, `RATIO_STABLE_TOL = 0.01`, `MIN_ITERATIONS = 5`, `MAX_NODE_AGE = 50`. Their roles: [algorithm §7 and §11](../algorithm.md) and [architecture §8](../architecture.md).

## split.py

Import from `amac3d.operators.split`.

| Symbol | Behaviour and return |
|---|---|
| `split_pass(grid, q_r=1.0, q_a=1e-3, show_rejections=False, post_min_ratio=0.0, post_max_ratio=inf, engine_pool=None) -> int` | Splits edges with ℓ_M > √2, longest first, over `grid.get_scan_edges()`; returns the number of splits. `post_min_ratio`/`post_max_ratio` bound every sub-edge (defaults disable the check). The candidate scan is the parent's `prange` kernel; `engine_pool` is accepted for call compatibility and unused (the same holds for `collapse_pass`). |
| `split_edge(grid, p1, p2) -> (point, metric)` | Computes the split point (arc-length weight clipped to [0.05, 0.95]) and its Log-Euclidean metric. Does not modify the grid. |
| `subdivide_shell(grid, p1, p2, point, shell, metric=None) -> None` | Appends the new node (coordinates, `dead_mask`, metric, log-metric, ball entry) and replaces each shell tet with two sub-tets. Does not touch `pointLevels` or `nodeAge`. |
| `bdy_edge_subdivide(grid, p1, p2) -> None` | Classifies and projects the last-inserted node by the endpoint levels, then `grid.reclassify_node`. |
| `get_projected_midpoint(grid, p1, p2, point) -> list[float]` | Projected candidate point without modifying the grid; returns `point` unchanged unless both endpoints are boundary nodes. |
| `split_quality(grid, u, v, new_point, new_metric, shell, q_r=1.0, q_a=1e-3, _reject=None) -> int` | Annotated `-> float`. 1 when every sub-tet has signed volume ≥ 1e-12, the worst sub-tet quality passes the LL gate with floor `min(q_a, max(0.1 × shell worst, 1e-8))` and does not self-intersect; else 0. |
| `count_hanging_nodes(grid, tol=1e-9) -> int` | Number of boundary T-junctions; 0 means conforming. |
| `SPLIT_THRESHOLD = √2` | Split candidate threshold. |

## collapse.py

Import from `amac3d.operators.collapse`.

| Symbol | Behaviour and return |
|---|---|
| `collapse_pass(grid, show_rejections=False, q_r=1.0, q_a=1e-3, collapse_threshold=1/√2, post_min_ratio=1e-3, post_max_ratio=ALPHA_LEN*L_UP, engine_pool=None, memo=None) -> int` | One collapse sweep over the full edge list: candidates below `collapse_threshold`, nodes visited by ascending shortest incident edge, 1-ring poisoning after each success; returns the number of collapses. Leaves dead sentinels; the caller runs `cleanDeadElements`. `post_max_ratio` defaults to `2.8284 × √2 ≈ 3.99996`. `memo` is a `CollapseMemo` shared by the sweeps of one `adapt._collapse_to_quiescence` call; with it, a candidate whose local quality test failed is skipped while neither its ball nor the geometry of its nodes has changed. |
| `CollapseMemo()` | Per-loop state for `collapse_pass(memo=...)`: a commit counter, `topo_stamp` (nodes of the rewritten and killed tets of each commit), `geo_stamp` (the commit's `pc` and `po`) and `rejected[(pc, po)]`. Valid only while node and tet indices are stable, that is within one collapse-to-quiescence loop before `cleanDeadElements`. |
| `collapse_edge(grid, pc, po, ball_pc, ball_po, shell) -> bool` | Merges `pc` into `po`: rewrites surviving tets, kills the shell tets and `pc`, updates `ballOfNode`, boundary maps and `faceSurfMap`, reclassifies and re-projects `po`. |
| `check_duplicate_cell(grid, pc, po, shell) -> bool` | Manifold test: `False` when substituting `po` for `pc` in a surviving tet reproduces a tet already in `ball(po)`. The guard in `collapse_pass` and in `repair_flat_tets`. The `link_condition` key of the collapse rejection counters counts its rejections (name kept for output compatibility). |
| `check_link_condition(grid, u, v, shell) -> bool` | Link condition `Lk(u) ∩ Lk(v) = Lk(uv)`. Reference implementation only: `tests/operators/test_duplicate_cell_condition.py` compares `check_duplicate_cell` against it; no operator calls it. |
| `collapse_tet_quality(grid, pc, po, ball_pc, shell, q_r=1.0, q_a=1e-3, _local_done=False) -> int` | 1 when every surviving tet has signed volume ≥ 1e-12, every resulting boundary face (one in `faceSurfMap`) has face quality ≥ 1e-8, the worst tet quality passes the LL gate against the old worst, no boundary face creases (`check_boundary_crease`), and the merged cavity does not self-intersect (check skipped for all-interior cavities); else 0. Annotated `-> float`. `_local_done=True` skips the tet and face part when the caller has already run it and it passed. |
| `collapse_len_quality(grid, edges, u_idx, pc, post_min_ratio=1e-3, post_max_ratio=ALPHA_LEN*L_UP) -> int` | 1 when every edge from `po` to `pc`'s former neighbours lies in the band, or when the local extremes do not worsen; else 0. |
| `check_boundary_crease(grid, pc, po, ball_pc, crease_threshold=0.866) -> bool` | `False` when any incident boundary face normal rotates by more than 30° (dot product below `crease_threshold`). |
| `repair_flat_tets(grid, flat_tets) -> int` | For each flat tet, collapses its shortest admissible edge without the metric-length gate; returns repairs made. The caller runs `cleanDeadElements` after a non-zero return. |
| Constants | `COLLAPSE_THRESHOLD = 1/√2`, `ALPHA_LEN = 2.8284`, `L_UP = √2`, `MAX_COLLAPSE_NODE_AGE = 20`. |

## swap.py

Import from `amac3d.operators.swap`.

| Symbol | Behaviour and return |
|---|---|
| `local_reconnection(grid, criterion='min-dihedral', max_passes=3, verbose=True, q_r=1.0, q_a=1e-3) -> int` | Edge swaps, then 2→3 face swaps, on tets that fail Freitag's adaptive thresholds; returns the swap count. Every committed swap bumps `grid._mesh_version`. `criterion` is `'min-dihedral'`, `'max-dihedral'`, `'max-solid'` or `'volume'`. Converts `grid.tetrahedra` to a list during the call and back to `int32` on return. `adapt` calls it with `max_passes=1`. |
| `get_edge_swap_configs(grid, edge, shell=None) -> list[list[list[int]]]` | Candidate re-triangulations of the edge's shell whose tets all have positive volume. `shell` is a precomputed `cavity.shell_of_edge` result, used instead of recomputing it. |
| `perform_edge_swap(grid, edge, new_config, active_tets, face_to_tets_map=None) -> bool` | Applies one configuration; returns `False` when it would break the manifold or fail cavity-volume conservation. A committed swap bumps `grid._mesh_version`. |
| `compute_adaptive_thresholds(grid) -> dict \| None` | Keys `smallDihedralThreshold` = min(30°, mesh min + 10°), `largeDihedralThreshold` = max(150°, mesh max − 20°), `largeSolidThreshold` = max(240°, mesh max solid − 60°), and the three mesh extremes; radians. `None` without valid tets. |
| `dihedral_angle(grid, tet_idx) -> list[float]` | Six dihedral angles in radians. |
| `solid_angle(grid, tet_idx, vertex) -> float` | Solid angle at a vertex (spherical excess). |

## smooth.py

Import from `amac3d.operators.smooth`.

| Symbol | Behaviour and return |
|---|---|
| `smooth_pass(grid, iterations=3, verbose=True, q_a=1e-3, engine_pool=None) -> int` | Up to `iterations` sweeps of ridge, then surface, then interior nodes; stops early on a sweep with no moves; returns the number of accepted moves and updates `grid.nodeAge`. Meshes with at least `SMALL_MESH_NODES` interior nodes run the coloured thread-parallel interior path ([algorithm §6.4](../algorithm.md#6-operator-acceptance)), smaller ones the serial pass; the worker count plays no role and `engine_pool` is unused. Acceptance is the no-worse rule (trial ball quality > old − `QUALITY_IMPROVEMENT_TOL`) plus `q_a`; there is no `q_r` parameter. |
| `smooth_tet_node(grid, node, q_a=1e-3) -> bool` | Moves one interior node by the pliant force with up to 4 backoff halvings; `True` when a move was committed. |
| `smooth_boundary_node(grid, node, q_a=1e-3) -> bool` | Same for a surface or ridge node, re-projected to its surface or curve. |
| Constants | `SMOOTH_ALPHA = 0.2`, `QUALITY_FLOOR = 1e-3`, `QUALITY_IMPROVEMENT_TOL = 1e-8`, `BACKOFF_TRIES = 4`. |

## projection.py

Import from `amac3d.geometry.projection`.

| Symbol | Behaviour and return |
|---|---|
| `project_to_surface(point, grid, surf_id) -> list[float]` | Projection onto surface `surf_id`: EGADS, else analytical plane/sphere, else PN-triangle patch. |
| `project_to_curve(point, grid, ednr) -> list[float]` | Projection onto curve `ednr`: EGADS, else nearest ridge segment. Returns `point` when the curve has no ridge edges. |
| `project_to_plane(point, origin, normal) -> list[float]` | Orthogonal projection onto a plane. |
| `classify_point_to_surface(x, y, z, grid) -> int` | Surface ID of the nearest boundary face (EGADS first when loaded); `-1` without boundary faces. |
| `compute_vertex_normals(grid) -> dict[int, list[float]]` | Area-weighted unit normals of boundary nodes. |
| `build_bezier_patch(p0, p1, p2, n0, n1, n2) -> BezierPatch` | Cubic PN-triangle patch; `BezierPatch.evaluate(u, v) -> list[float]` evaluates at barycentric `(u, v, 1 − u − v)`. |

## egads_adapter.py

Import from `amac3d.geometry.egads_adapter`.

pyEGADS is imported inside function bodies; importing the module never fails. Calls that need pyEGADS raise `ImportError` when it is missing.

| Symbol | Behaviour and return |
|---|---|
| `EgadsModel(step_path)` | Loads a STEP/IGES file into an EGADS context. Raises `ValueError` unless the model holds exactly one body. Attributes `ctx`, `model`, `body`, `faces`, `edges`, `nodes`; properties `n_faces`, `n_edges`, `n_nodes`. |
| `TopoMap` (dataclass) | `face_map` (surface ID → Face), `edge_map` (ednr → Edge), `node_map` (corner node index → Node), `face_map_inv` (Face index → surface ID), `edge_map_inv` (Edge index → ednr). |
| `build_topo_map(model, grid) -> TopoMap` | Face matching by tagged-triangle centroid (warns below 95% agreement), edge matching by smallest maximum node projection distance, corner matching by nearest EGADS node, then an adjacency consistency check (warnings only). Requires `grid.faceSurfMap` tags. |
| `project_to_surface_egads(point, model, topo, surf_id) -> list[float] \| None` | `EG_invEvaluate` + `EG_evaluate` on the mapped face; `None` when unmapped or on failure. |
| `project_to_curve_egads(point, model, topo, ednr) -> list[float] \| None` | Same on the mapped edge. |
| `classify_point_egads(x, y, z, model, topo) -> int` | Surface ID of the nearest mapped face; `-1` when none is mapped. |
| `get_bounding_box(model) -> (min_xyz, max_xyz)` | Two `np.ndarray` corners of the body bounding box. |

## metric.py

Import from `amac3d.numerics.metric`.

| Symbol | Behaviour and return |
|---|---|
| `length_in_metric(m1, m2, p1, p2) -> float` | Continuous Riemannian edge length with the endpoint tensors (Taylor branch near isotropy). Delegates to `kernels._length_in_metric_jit`. |
| `length_in_node_metric(node_metric, seg_start, seg_end) -> float` | Edge length in one tensor. |
| `tet_quality(a, b, c, d, metrics, dets) -> float` | Knupp quality, 0.0 for degenerate or inverted tets; `metrics` is four 6-vectors, `dets` their determinants. |
| `face_quality(a, b, c, metrics) -> float` | Triangle quality in the metric. |
| `marcum_alauzet_edge_weight(a, b, c, d, metrics, det_mk, mk=None) -> float` | Marcum-Alauzet weight (higher is worse). Passing the element mean metric `mk` skips four logs and one exp. |
| `check_loseille_lohner_gate(q_old, q_new, q_r, q_a) -> bool` | `q_new >= q_old / q_r and q_new >= q_a`. |
| `log_metric(m6) -> list[float]`, `exp_metric(m6) -> list[float]` | Spectral matrix log and exp of a packed tensor (`np.linalg.eigh`); eigenvalues clamped at `EIG_FLOOR = 1e-300` for the log. |
| `log_metric_batch(m6_flat) -> np.ndarray` | `(N, 6) → (N, 6)` packed logs in one stacked `eigh`. |
| `exp_metric_batch(m6_flat) -> np.ndarray` | `(N, 6) → (N, 6)` packed exponentials in one stacked `eigh`; bitwise equal to per-row `exp_metric` (`tests/numerics/test_kernels_equivalence.py`). |
| `edge_metric_interpolate(grid, p1, p2, point) -> list[float]` | Log-Euclidean blend of the metrics of nodes `p1`, `p2`, weighted by the Euclidean distance ratio of `point` from `p1`; returns `p1`'s metric for a zero-length edge. |
| `signed_volume(a, b, c, d) -> float`, `volume_abs(a, b, c, d) -> float` | Tet volume (sign convention with reference vertex `d`) and its absolute value. |
| `det_metric(m) -> float`, `gamma_m_gamma(gamma, metric) -> float`, `metric_bilinear(u, v, M) -> float` | Determinant, `√(γᵀMγ)`, and `uᵀMv` for a packed tensor. |
| `bary_coords_tet(p0, p1, p2, p3, point) -> list[float]` | Barycentric coordinates by volume ratios. |
| `area_of_triangle`, `face_normal`, `cross_product`, `dot_product`, `norm_of_vec`, `unit_vec` | Vector helpers. |
| Constants | `SPLIT_THRESHOLD = √2`, `COLLAPSE_THRESHOLD = 1/√2`, `QUALITY_CONSTANT = 36/∛3`, `FACE_QUALITY_CONSTANT = 4/√3`, `TAYLOR_THRESHOLD = 1e-6`, `NOISE_FLOOR = 1e-15`, `EIG_FLOOR = 1e-300`. |

## kernels.py

Import from `amac3d.base.kernels`.

All kernels: `@njit(cache=True, nogil=True)`, no `fastmath`. Arrays are `float64`/`int32`/`bool` numpy arrays.

| Symbol | Behaviour and return |
|---|---|
| `check_local_intersection_jit(coords, tets, ball_ptr, ball_idx, dead_mask, tets_to_check, override_node, override_xyz, ignored_mask) -> bool` | `True` on the first intersection between a proposed tet (`tets_to_check`, shape `(M, 4)`, `-1` allowed as the override vertex) and a live, non-ignored grid tet. `override_node = -1` disables the coordinate override. Serial. |
| `collapse_candidate_scan_jit(coords, mm, dead_mask, edges, n_points, threshold) -> (removal_flags, min_node_length, short_edges, short_lengths, n_short)` | Edges with ℓ_M < `threshold`; use the first `n_short` entries. `parallel=True`. |
| `split_candidate_scan_jit(coords, mm, dead_mask, edges, n_points, threshold) -> (long_edges, long_lengths, n_long)` | Edges with ℓ_M > `threshold`; use the first `n_long` entries. `parallel=True`. |
| `compute_edge_active_jit(coords, mm, dead_mask, edges, n_points) -> (active_mask, n_active)` | Marks edges with ℓ_M outside [1/√2, √2]; out-of-range indices or a `-1` metric count as active, dead-node edges as inactive. `parallel=True`. |
| `compact_arrays_jit(coords, metric, metric_log, tets, dead_mask) -> (point_map, new_coords, new_metric, new_metric_log, new_tets)` | Prefix-sum compaction: `point_map[i]` is the new index or `-1`; dead tets dropped and survivors remapped. |
| `warmup() -> None` | Compiles every kernel on tiny inputs and prints the elapsed time. Plain Python. |

## intersection.py

Import from `amac3d.geometry.intersection`.

| Symbol | Behaviour and return |
|---|---|
| `check_local_intersection(grid, tets_to_check, coords_override=None, ignored_tets=None) -> bool` | `True` when any proposed tet (list of 4-vertex lists) intersects a live grid tet outside `ignored_tets`. `coords_override` holds at most one `{node: [x, y, z]}` entry (node `-1` stands for a node not yet inserted). When `grid.csr_is_stale()`, refreshes the grid's CSR from `tetrahedra` (`Grid.refresh_ball_csr`); it changes nothing else on the grid. |
| `segment_triangle_intersect(p0, p1, a, b, c, epsilon=1e-7) -> bool` | Möller-Trumbore segment-triangle test (Python reference). |
| `point_in_tet(p, a, b, c, d, epsilon=1e-7) -> bool` | Sign-consistent barycentric containment (Python reference). |

## parallel.py

Import from `amac3d.base.parallel`.

| Symbol | Behaviour and return |
|---|---|
| `SMALL_MESH_NODES = 2000` | Interior-node count at or above which `smooth_pass` takes the coloured path; read at call time. No operator dispatches to worker processes ([architecture §11](../architecture.md#11-parallel-plumbing)). |

## diagnostics.py

Import from `amac3d.records.diagnostics`.

| Symbol | Behaviour and return |
|---|---|
| `compute_edge_lengths(grid) -> dict` | Keys `values`, `count`, `min`, `max`, `mean`, `std`, `histogram` (10 bins, section 6 of [file_formats.md](file_formats.md)), `fraction_short` (< 1/√2), `fraction_conforming`, `fraction_long` (> √2). Memoised on `grid._mesh_version` (one entry). |
| `compute_element_qualities(grid) -> dict` | Keys `values`, `count`, `min`, `max`, `mean`, `std`, `histogram` (11 bins), `fraction_below_0001` (< 0.001), `fraction_above_05` (≥ 0.5), `marcum_alauzet_max`, `marcum_alauzet_mean`. Knupp quality of every live tet. Memoised on `grid._mesh_version`. |
| `min_element_quality(grid) -> float` | Minimum positive Knupp quality (zeros excluded), 0.0 when none is positive. No Marcum-Alauzet work. |
| `compute_complexity(grid) -> float` | Continuous-mesh complexity Σ_tets Σ_nodes √det(M)·V/4. |
| `tet_is_flat(grid, t) -> bool`, `flat_tet_indices(grid) -> list`, `count_flat_tets(grid) -> int` | Flatness: normalised determinant `6V / max(edge²) ≤ 1e-15`; dead tets and tets with dead vertices are not flat. |
| `physical_space_dihedral_angles(grid) -> ndarray`, `metric_space_dihedral_angles(grid) -> ndarray` | The six dihedral angles of every live tet in degrees, in tet order, from `base.kernels.dihedral_angles_jit`; the metric-space form first maps the tet's points by the square root of its four nodes' mean metric. Inputs of the `tools.mesh_report` histograms. |
| `count_node_classifications(grid) -> dict` | Keys `interior`, `surface`, `ridge`, `corner`, `other`. |
| `print_histogram(histogram, title, mark_out_of_bounds=False) -> None` | Text histogram; marks non-conforming edge bins with `*`. |
| `IterationRecord` (dataclass) | One iteration's statistics ([file_formats.md](file_formats.md), section 7). |
| `AdaptationTracker()` | `record_iteration(record)`, `print_summary(record)`, `print_final_report()` (start→final deltas and stall warnings once at least three iterations exist), `export_json(output_dir)` (writes `adaptation_history.json` without the `values` lists). Attribute `history: list[IterationRecord]`. |

## mesh_io.py

Import from `amac3d.mesh.mesh_io`.

| Symbol | Behaviour and return |
|---|---|
| `import_geo(geo_path) -> dict` | `surfaceList` (plane and sphere dicts with `surf_id`) and `classifyPointToSurface(x, y, z) -> surf_id \| None` (tolerance 1e-8). |
| `import_mesh(mesh_path) -> dict` | Netgen `.vol` only. Keys `points`, `tetrahedra`, `bdytriangles` (0-based), `edgeSegments`, `bdyTriangleTags`, `faceDescriptors`. |
| `import_metric(metric_path) -> list[float]` | Flat list of six components per node from a Medit `.sol`/`.mtr`. |
| `export_mesh(grid, filename, fmt='msh') -> None` | Writes `filename + '.msh'` (Gmsh 2.2 ASCII), `'.vtk'` (VTK ASCII, `# vtk DataFile Version 3.0`) or both (`fmt='both'`); raises `ValueError` on another `fmt`. Creates the directory. |
| `export_vol(grid, filename) -> None` | Writes Netgen `.vol` to `filename` (extension included) from the grid's boundary maps. |
| `export_bridge(grid, filename, iteration) -> None` | Writes `<filename>_bridge_<iteration>.msh`. `adapt` does not call it. |
| `convert_msh_to_vol(msh_path, vol_path) -> None` | In-process Gmsh 2.2 → Netgen `.vol` without `.geo` and without edge segments. Reconciles surface elements with the volume boundary (added faces take the majority tag) and raises `ValueError` before writing when a surface physical ID is ≤ 0. |
| `validate_msh_file(path) -> dict` | Keys `valid`, `version`, `n_nodes`, `n_tets`, `n_tris`, `surf_phys_ids`, `errors`. |
| `validate_vol_file(path) -> dict` | Keys `valid`, `n_points`, `n_surface_elements`, `n_volume_elements`, `has_edge_segments`, `errors`. |

## cavity.py, adjacency.py, search.py, octree.py, cleanup.py

Import from `amac3d.topology.cavity`, `amac3d.base.adjacency`,
`amac3d.topology.search`, `amac3d.topology.octree` and `amac3d.topology.cleanup`.

| Symbol | Behaviour and return |
|---|---|
| `cavity.shell_of_edge(grid, a, b) -> list[int]` | Live tets containing edge `(a, b)`; raises `ValueError` when none does. |
| `cavity.collect_edges(grid) -> list[(int, int)]` | Unique sorted edges of live tets. |
| `cavity.collect_faces(grid) -> list[(int, int, int)]` | Unique sorted faces of live tets. |
| `cavity.nodes_around_node(grid, node) -> list[int]` | Edge neighbours of a node. |
| `cavity.edges_around_node(edges, node) -> list[int]` | Indices into `edges` of the edges incident to `node` (linear scan). |
| `cavity.boundary_faces_of_node(grid, node) -> list[tuple]` | Faces at `node` that belong to exactly one tet. |
| `cavity.collect_tet_faces(tetrahedra, tet_idx) -> list[tuple]`, `cavity.collect_tet_edges(tetrahedra, tet_idx) -> list[tuple]` | Four faces (face *i* opposite vertex *i*) and six edges of one tet. |
| `adjacency.pack_face(u, v, w) -> int` | Sorts the three indices and packs them as `(a << 40) \| (b << 20) \| c`; exact for indices < 2^20. |
| `adjacency.unpack_face(key) -> (int, int, int)` | Inverse of `pack_face`, sorted. |
| `adjacency.build_adjacency(tetrahedra, n_points) -> list[int]` | Length `4·Nt`; entry `4t + f` is the tet across face `f` of tet `t`, `-1` on the boundary. |
| `search.locate(x, y, z, grid, start_tet=None) -> int` | Containing tet: octree-seeded ray-walk, then walks from the octree leaf's balls, then brute force; `-1` outside the domain. |
| `search.traverse(grid, start_tet, goal_point) -> (bool, int)` | One barycentric ray-walk; `(found, tet_idx)`. |
| `octree.build_point_octree(grid) -> PointOctree` | Octree over node indices with the grid bounding box plus padding. |
| `octree.PointOctree(bounds, global_coordinates, capacity=8, depth=0)` | `.insert(point) -> bool`, `.search_nearest(x, y, z) -> int` (`-1` when empty), `.closest_node_in_ray(point, direction, max_length=inf) -> PointOctree \| None`, `.children_points(out) -> None`. |
| `cleanup.clean_mesh(grid) -> int` | Kills degenerate, duplicate and non-manifold-overlap tets and floating cavities (up to 50 passes), compacts when anything was removed; returns the number removed. |

## run (the case runner)

| Symbol | Behaviour and return |
|---|---|
| `run.case.load(case_file) -> dict` | Parses a case file with `tomllib` and validates every table; raises `CaseError` with every problem found. |
| `run.case.resolve(case_file, case_id, *, iterations=None, output=None, threads=None) -> (cfg, sources)` | One case's configuration dict (paths absolute, `adapt()` keyword arguments, output directory, thread count) and the source of each value (`cli`, `case`, `defaults`, `engine` or `runner`). Raises `CaseError` for an unknown ID or an invalid file. |
| `run.case.preflight(cfg, force=False) -> list` | The guards a run needs: one message per input path that is not a file, plus one when the output directory holds `adaptation_history.json` and not `force`. Empty means a run may start. |
| `run.case.check(cfg, force=False) -> (ok, lines)` | The read-only `--check`: inputs exist (through `preflight`), metric node count equals the background mesh's, `metric_sha256` agrees, the output policy as an `INFO` line (an existing `adaptation_history.json` is reported, not failed), and a given STEP model loads (one `SKIP` line, not a failure, when pyEGADS is not importable). Starts no adaptation. |
| `run.case.record(cfg, sources, argv) -> dict` | The content of `run.toml` ([file formats §7](file_formats.md#7-output-directory-tree)). |
| `run.case.write_run_toml(path, rec)` | Writes that content with `dumps_toml`. |
| `run.case.dumps_toml(d) -> str` | Minimal TOML writer for scalars, lists of scalars and nested tables; `None` is omitted. |
| `run.case.case_table(cfg) -> dict` | The `[case]` table of `run.toml`: `cfg` without the thread count and `None` values. |
| `run.case.CaseError(errors)` | Exception; `errors` lists every problem. |
| `run.__main__.execute(cfg, force=False, on_start=None) -> int` | Runs one resolved case: returns 1 with one `ERROR:` line per `preflight` message; otherwise creates the output directory, logs stdout and stderr to the console and `<case_id>.log`, sets the thread count, calls `on_start` (the CLI writes `run.toml` there), loads the background and working grids, calls `adapt`, exports `adapted_<ID>.vtk` and returns 0. |
| `run.__main__.main(argv=None) -> int` | The command line below; returns the exit status. |

Case-file keys: [file formats §10](file_formats.md#10-case-files-casescaseinputconfigscasetoml).

## Command-line tools

Run from the repository root after `source activate.sh`. Procedures and examples: the [guide](../amac_3d_guide.md).

### `python -m run`

`python -m run CASE_FILE CASE_ID [--threads N] [--iterations N] [--output DIR] [--force] [--check | --print-config]`

| Argument | Meaning |
|---|---|
| `CASE_FILE`, `CASE_ID` | A case file `cases/<case>/input/configs/<case>.toml` and one `[runs.<ID>]` in it; an unknown ID exits 1 with the valid list. |
| `--threads N` | `prange` threads, capped at `NUMBA_NUM_THREADS`; default Numba's launch value. |
| `--iterations N` | Iteration cap; default the run's `iterations`. |
| `--output DIR` | Output directory; default `cases/<case>/output/<ID>/`. |
| `--force` | Overwrite an output directory that holds `adaptation_history.json`. |
| `--check` | Read-only input check (`run.case.check`); exit 0 or 1. |
| `--print-config` | Print the resolved case and the source of every value as TOML; exit 0. |

Exit status 1 on a case-file error or a failed `preflight` (a missing input, or an existing `adaptation_history.json` without `--force`), with one `ERROR:` line per problem.

### `tools/convert_mesh.py`

`python -m tools.convert_mesh INPUT_MSH [OUTPUT_VOL] [--geo GEO] [--with-edges] [--verbose]`

| Argument | Meaning |
|---|---|
| `INPUT_MSH` | Gmsh 2.2 ASCII mesh. |
| `OUTPUT_VOL` | Output `.vol`; default is the input path with `.vol`. |
| `--geo GEO` | `.geo` for geometric surface reclassification: a face is retagged only when all three vertices lie on one analytical surface and, for a plane, its normal aligns. |
| `--with-edges` | Writes the `edgesegmentsgi2` ridge section. |
| `--verbose` | Detailed diagnostics. |

Exit code 1 on any error. The same converter is importable as `tools/convert_mesh.py::convert_msh_to_vol(msh_path, vol_path, geo_path=None, with_edges=False, verbose=False)`. Besides retagging it removes duplicate, degenerate and overlapping tets, repairs the surface list against the volume boundary, reports hanging nodes and rejects non-positive physical IDs.

### `tools/mesh_report.py`

`python -m tools.mesh_report --geo GEO --mesh VOL --metric SOL [--bg-mesh VOL] [--output PNG] [--title TEXT] [--bins N]`

| Flag | Meaning |
|---|---|
| `--geo` (required) | `.geo` file. |
| `--mesh` (required) | Mesh to analyse, Netgen `.vol`. |
| `--metric` (required) | `.sol` field. Without `--bg-mesh` it must match `--mesh` node for node. |
| `--bg-mesh` | Mesh the `.sol` was sampled on; the metric is then interpolated onto `--mesh` through `Grid.metric`, as in an adaptation run. |
| `--output` | Base PNG path; default `<mesh stem>_histograms.png` in the working directory. Writes `<base>_hist.png` (density histograms) and `<base>_pct.png` (percentage bars). |
| `--title` | Figure title; default the mesh stem. |
| `--bins` | Histogram bins, default 60. |

Prints a summary (node and tet counts, conforming fraction, quality statistics, flat tets). Public functions: `metric_space_edge_lengths(grid)`, `plot_histograms(...)`, `print_summary(grid)`; the dihedral angles come from `amac3d.records.diagnostics` ([diagnostics.py](#diagnosticspy)).

### `tools/boundary_fidelity.py`

`python -m tools.boundary_fidelity --geo GEO --mesh VOL --step STEP [--metric SOL]`: distance of each boundary node of the mesh from its EGADS face or edge (max, mean, RMS, coverage). Needs pyEGADS.

### `tools/analytic_metric.py`

`python -m tools.analytic_metric SUBCOMMAND ...`

| Subcommand | Flags | Effect |
|---|---|---|
| `generate` | `--mesh VOL` (required), `--metric NAME` (required), `--output/-o SOL`, `--param/-p KEY=VALUE` (repeatable) | Evaluates the metric at every `.vol` point and writes a `.sol`. Default output name `testMetric<Name>_<n_nodes>_<scale>.sol` in the working directory. |
| `validate` | `--mesh`, `--metric`, `--reference SOL` (required), `--verbose/-v`, `--tolerance/-t FLOAT`, `--param/-p` | Compares a generated field with a reference `.sol` (relative and absolute errors per component, worst node). With `--tolerance`, exits 1 when the maximum relative error exceeds it. |
| `list` | none | Prints registered metrics and their default parameters. |
| `complexity` | `--metric NAME` (required), `--param/-p KEY=VALUE` (repeatable), `--tol FLOAT` (default 1e-3), `--n-max N` (default 400) | Prints the complexity C = ∫ √det M over the unit cube [0, 1]³: midpoint quadrature at n = 25, 50, 100, … cells per axis, a Richardson value per pair, and the result once successive Richardson values agree within `--tol` (cross at `scale=1.0`: 40,955.5 at n = 200 in about 6 s). |

Importable: `complexity_midpoint(metric_name, n, params=None) -> float` (one level) and `complexity(metric_name, params=None, tol=1e-3, n0=25, n_max=400) -> dict` (`complexity`, `n`, `midpoint`, `converged`, `levels`). Unknown metric or parameter names raise `KeyError`.

Registered metrics (`METRIC_REGISTRY`, added with `@register_metric(name, description, defaults)`):

| Name | Tensor | Default parameters |
|---|---|---|
| `cross` | `scale · diag(hx⁻², hy⁻², hz⁻²)`, `h_dir = min(2^(alpha_scale·\|coord − center\|) · h_min, h_max)` | `h_min=0.003125`, `h_max=0.0625`, `alpha_scale=40.0`, `center_x=center_y=center_z=0.5`, `scale=0.1` |
| `cylinder` | `scale · Rᵀ diag(h1⁻², h2⁻², h_z⁻²) R` around `r_center` in the xy-plane | `h1_base=0.002`, `h1_growth=5.0`, `h2_base=0.05`, `h2_growth=2.0`, `h_max=0.1`, `h_z=0.003125`, `alpha_scale=10.0`, `r_center=0.75`, `scale=0.03` |
| `uniform` | `scale / h² · I` | `h=0.1`, `scale=1.0` |

### `tests/runner.py`

Flags and suites: [architecture §12](../architecture.md).

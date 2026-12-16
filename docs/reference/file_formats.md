# AMAC file formats

Scope: every file AMAC reads or writes (`.geo`, `.vol`, `.sol`/`.mtr`, `.msh`, `.vtk`, `.step`), the directory tree an adaptation run writes and its `run.toml`, every field of `adaptation_history.json`, the provenance manifest of the local `.msh` bridges, and the case file format. Status: current. Source of truth: `src/amac3d/mesh/mesh_io.py`, `src/amac3d/records/diagnostics.py::IterationRecord` and `AdaptationTracker`, `src/amac3d/drivers/adapt.py::adapt`, `run/case.py`, `run/__main__.py`, `cases/*/input/configs/*.toml`, `tools/convert_mesh.py`, `tools/analytic_metric.py`.

Index convention: files use 1-based node indices; `mesh_io` converts to 0-based on import and back on export. Signatures of the readers and writers: [`api_reference.md`](api_reference.md). Conversion procedures: [guide §8](../amac_3d_guide.md#8-mesh-conversion). Commit identifiers quoted below name engine states in the development history from which this release was prepared; that history is not part of this repository.

| Extension | Read by | Written by |
|---|---|---|
| `.geo` | `mesh_io.import_geo`, `tools/convert_mesh.py` (`--geo`) | none |
| `.vol` | `mesh_io.import_mesh`, `tools/analytic_metric.py`, `mesh_io.validate_vol_file` | `mesh_io.export_vol` (`bridge_format='vol'`), `mesh_io.convert_msh_to_vol`, `tools/convert_mesh.py` |
| `.sol`, `.mtr` | `mesh_io.import_metric`, `tools/analytic_metric.py validate` | `tools/analytic_metric.py generate` |
| `.msh` | `mesh_io.convert_msh_to_vol`, `tools/convert_mesh.py`, `mesh_io.validate_msh_file`, `tools/mesh_hash.py` | `mesh_io.export_mesh` (bridge files, final export) |
| `.vtk` | none | `mesh_io.export_mesh` |
| `.step`, `.iges` | `egads_adapter.EgadsModel` | none |

## 1. `.geo`: analytical surfaces

A Netgen CSG file. `mesh_io.import_geo` reads only the primitive calls it can project onto analytically:

| Pattern (regex, any position in a line) | Becomes |
|---|---|
| `plane(ox, oy, oz; nx, ny, nz)` | `{'type': 'plane', 'surf_id': k, 'origin': [...], 'normal': [...]}` |
| `sphere(cx, cy, cz; r)` | `{'type': 'sphere', 'surf_id': k, 'center': [...], 'radius': r}` |

- `surf_id` counts from 1 in order of appearance (planes before spheres within one line). This number is the surface ID used by `faceSurfMap`, `bdyFaceMap`, projection and export.
- Lines starting with `#` and blank lines are skipped. Everything else (`algebraic3d`, `solid … = … and …`, `tlo`, `-bc=` flags, other primitives such as `orthobrick`) is ignored, so a domain built from other primitives yields an empty `surfaceList` and no analytical projection.
- Plane normals point out of the domain in Netgen's convention; `classifyPointToSurface` uses the plane equation with tolerance 1e-8 and returns the first matching surface or `None`.
- `tools/convert_mesh.py` has its own reader that counts `plane` lines and `sphere` lines containing `solid` in file order, with the same 1-based numbering for files written one primitive per line.

`cube.geo` (each case's `input/geom/cube.geo`) defines the unit cube by six planes (`x=0`, `y=0`, `z=0` with outward normals `-x`, `-y`, `-z`, then `x=1`, `y=1`, `z=1`), giving surface IDs 1 to 6.

## 2. `.vol`: Netgen volume mesh

ASCII, keyword-sectioned. A section is a keyword line, a count line, then that many rows.

| Section | Row layout (1-based node indices) | `mesh_io.import_mesh` use |
|---|---|---|
| `points` | `x y z` | `points`, in file order; node `i` of the file becomes index `i − 1`. |
| `volumeelements` | `matnr np p1 p2 p3 p4` | Rows with `np == 4` become `tetrahedra`; other element types are skipped. |
| `surfaceelements` | `fd bcnr domin domout np p1 p2 p3` | Vertices from columns 6–8 into `bdytriangles`; column 1 (face-descriptor index, 1-based) into `bdyTriangleTags`. |
| `facedescriptors` | `surfnr domin domout tlosurf bcprop` | `faceDescriptors` tuples (values parsed through `float`, so `-1` and `0.0` are accepted). |
| `edgesegmentsgi2` | `surfid ? p1 p2 ? ? sf1 sf2 ednr1 dist1 ednr2 dist2` | `edgeSegments` dicts. `Grid` uses `ednr1` (curve number) and `surf_id` per endpoint to build ridge, corner and `cornerPointSurfMap` entries. |

Other sections (`mesh3d`, `dimension`, `geomtype`, `pointelements`, `materials`, `bcnames`, `face_colours`, `face_transparencies`, `endmesh`) are ignored.

Consequences for input meshes:

- The boundary is derived from the tets (faces that belong to exactly one tet), not from `surfaceelements`. `surfaceelements` supply surface tags only.
- Per-face tags: `Grid` classifies each boundary face against the `.geo` surfaces first; the file tag `surfnr + 1` of the face's descriptor is the fallback when geometry cannot place the face or no `.geo` is given. Netgen's `surfnr` numbering is producer-specific and is not trusted over geometry, so surface tags survive a round trip through I/O.
- Ridge and corner classification needs `edgesegmentsgi2`. Without it every boundary node is a surface node (level 1).
- Tet winding may be either orientation in the file; `Grid` flips negative tets on load.

Writers:

| Writer | Sections written | Notes |
|---|---|---|
| `mesh_io.export_vol(grid, path)` | `facedescriptors` (one per surface ID, `surfnr = surf_id − 1`, `domin 1`, `domout 0`), `surfaceelements` (outward-oriented boundary faces), `volumeelements`, `points` (`%.16f`), `pointelements 0`, `face_colours` | Surface IDs from `faceSurfMap`, then node maps, then geometry, else 1. No edge segments. `adapt` uses it for `bridge_format` `'vol'` or `'both'`. |
| `mesh_io.convert_msh_to_vol(msh, vol)` | `facedescriptors` (`fd 1 0 -1 phys`), `surfaceelements`, `volumeelements`, `points`, `pointelements`, `materials`, `bcnames`, `face_colours`, `face_transparencies` | Repairs the surface list against the volume boundary; added faces take the majority tag. Raises `ValueError` for a physical ID ≤ 0. No edge segments. |
| `tools/convert_mesh.py` | Netgen layout as above, plus `edgesegmentsgi2` with `--with-edges` | With `--geo` it retags faces from geometry. Its output can be re-imported with ridge classification intact. |

A `.vol` written without edge segments loses ridge and corner levels when it is loaded again.

## 3. `.sol` / `.mtr`: Medit metric field

```
MeshVersionFormatted 2
Dimension 3
SolAtVertices
<N>
1 3

 M11 M12 M13 M22 M23 M33
 ...                         (N data lines)

End
```

- One symmetric tensor per node, in `.vol` `points` order, as six floats `[M11, M12, M13, M22, M23, M33]` (upper triangle, row-major). `1 3` declares one field of type 3 (symmetric matrix).
- `mesh_io.import_metric` skips the first 6 lines and the last 2 lines, then reads every non-blank line as floats. The header must therefore be exactly five lines plus one blank line, and the file must end with a blank line and `End`. The parser does not check `N` against the mesh.
- `.mtr` uses the same reader.
- Each tensor must be symmetric positive definite: all eigenvalues strictly positive. `metric.log_metric` clamps eigenvalues at 1e-300 instead of failing, so a non-SPD tensor produces meaningless lengths rather than an error.
- `M = (1/h²)·I` requests isotropic spacing `h`. The generator writes values as `%.16e` separated by three spaces with a leading space.
- Other Medit/libMeshb producers may order the six symmetric-matrix components differently. Check the producer's order before loading a field with non-zero off-diagonal terms.

## 4. `.msh`: Gmsh 2.2 ASCII (bridge and export format)

`mesh_io.export_mesh(grid, base, 'msh')` writes `base.msh`:

```
$MeshFormat
2.2 0 8
$EndMeshFormat
$PhysicalNames
<n_surfaces + 1>
2 <sid> "surface_<sid>"        (one per surface ID present, ascending)
3 1 "volume_1"
$EndPhysicalNames
$Nodes
<Np>
<i> x y z                       (1-based, %.16e, every node slot)
$EndNodes
$Elements
<n_tris + n_tets>
<k> 2 2 <sid> <sid> a b c       (boundary triangles first)
<k> 4 2 1 1 a b c d             (then live tets)
$EndElements
```

- Element type 2 is a triangle, type 4 a tetrahedron; the two tags are physical and elementary entity. Triangles carry their surface ID in both; tets carry `1 1`.
- Boundary triangles are the faces of exactly one live tet, ordered by the owning tet's positive orientation. Their surface ID comes from `faceSurfMap`, then node-map consensus, then geometry, else 1.
- Node slots are written as stored. `adapt` compacts dead nodes before each bridge export, so bridge files contain no NaN coordinates.
- `mesh_io.import_mesh` does not read `.msh`. Convert with `mesh_io.convert_msh_to_vol` or `tools/convert_mesh.py` to load an adapted mesh.

## 5. `.vtk`: VTK ASCII, visualisation only

`mesh_io.export_mesh(grid, base, 'vtk')` writes `base.vtk`: header `# vtk DataFile Version 3.0`, title `Anisotropic Mesh Adaptation Engine Output`, `ASCII`, `DATASET UNSTRUCTURED_GRID`; `POINTS Np float`; `CELLS` with live tets (`4 a b c d`) followed by boundary triangles (`3 a b c`), 0-based; `CELL_TYPES` 10 for tets and 5 for triangles. It carries no point or cell data: surface IDs and the metric are not exported. No AMAC tool reads it back.

## 6. `.step` / `.iges`: CAD input for EGADS

`Grid.from_mesh(..., egads_path=PATH)` loads the file with `EG_loadModel` through `egads_adapter.EgadsModel`.

- The model must contain exactly one body; otherwise `ValueError`.
- The CAD geometry must coincide with the mesh boundary. `build_topo_map` matches mesh surface IDs (from `faceSurfMap`) to EGADS faces and mesh curve numbers (from `.vol` edge segments) to EGADS edges by projection distance, and logs a warning when fewer than 95% of a surface's triangles are nearest to the matched face.
- STEP models: `cases/cross/input/geom/cube.step` (unit cube); the test models `tests/data/cylinder.step` and `tests/data/sphere.step`.
- The metric still comes from the `.sol` or the background function.

## 7. Output directory tree

`adapt(grid, iterations, output_dir, bridge_format=...)` writes, in `output_dir`:

| File | Content |
|---|---|
| `bridge_<i>.msh` | Mesh after iteration `i + 1` (`i` is 0-based). Written for every completed iteration, including the one at which convergence termination stops the loop; the highest index is the final adapted mesh. |
| `bridge_<i>.vol` | Same mesh in Netgen format, when `bridge_format` is `'vol'` or `'both'` (no edge segments). |
| `adaptation_history.json` | Section 8. Written once, after the loop ends. |

The case runner (`python -m run <case-file> <ID>`) adds `run.toml`, a log of all stdout and stderr (timestamped, via `logging`) and a final export:

| Case file | Output directory | Log | Final export |
|---|---|---|---|
| `cases/<case>/input/configs/<case>.toml` | `cases/<case>/output/<ID>/` (`--output` overrides it) | `<ID>.log` | `adapted_<ID>.vtk` |

The runner exits with an error when `adaptation_history.json` already exists in the target directory, unless `--force` is given. `.gitignore` excludes `cases/*/output/` and a root `output/`. The 0.1.0 release runner `python -m run.adapt <case.toml>` wrote `[run].output_dir` (default `output/` beside its case file) with `resolved_case.json`, `adaptation.log`, `bridge_<i>.msh`, `adaptation_history.json` and `<output_name>.vtk`; `run.toml` replaces `resolved_case.json`.

`run.toml` is written before adaptation starts, by `run/case.py::record`. Its tables: `[case]` holds every resolved setting (paths absolute, `case_name` from the case file's `[case].name`, with `[case.engine]` for the `adapt()` keyword arguments and `[case.recipe]` when the case has one); `[sources]` names where each value came from (`cli`, `case`, `defaults`, `engine` or `runner`); `[inputs]` holds the sha256 of the case file and of every input file; `[run]` holds `argv`, `git_head`, `dirty` (uncommitted changes under `run/case.py::PROVENANCE_PATHS`: `src run tools cases`), `src_run_sha256` (`find src/amac3d run -name '*.py' | sort | xargs sha256sum | sha256sum` over `run/case.py::HASHED_SOURCES`, run in the repository root), `threads`, `threading_layer`, the Python, NumPy and Numba versions, `host` and `start_utc`. `git_head` is the commit of the checkout the run started from.

Local-only trees, excluded by `.gitignore`:

| Path | Content |
|---|---|
| `cases/<case>/output/<ID>/` | Run outputs of the default output directory, including a Netgen conversion of the last bridge (`adapted.vol`) made for `tools/mesh_report.py`. |
| `output/` | A root output directory for ad-hoc runs. |

## 8. `adaptation_history.json`

A JSON array with one object per completed iteration, in order. `diagnostics.AdaptationTracker.export_json` writes `dataclasses.asdict(IterationRecord)` for each record with the `values` lists removed from both statistics dicts, indented by 2. Python's encoder writes non-finite floats as `Infinity`, which strict JSON parsers reject; `marcum_alauzet_*` are infinite when no tet yields a finite weight.

| Field | Type | Meaning (as filled by `adapt.adapt`) |
|---|---|---|
| `iteration` | int | 1-based iteration number. |
| `n_nodes` | int | Node slots after the iteration (compacted, so equal to live nodes). |
| `n_tets` | int | Tet slots after the iteration. |
| `n_splits` | int | Splits in Phase C1. |
| `n_collapses` | int | Collapses summed over every sweep of A2 and C1b. Flat-tet repair collapses are not counted. |
| `n_swaps_total` | int | Swaps over all swap passes of the iteration. |
| `n_smooth_moves_total` | int | Accepted moves over B1 and D1. |
| `n_flat_tets` | int | Flat tets left after the QC repair pass. |
| `node_classification` | object | `interior`, `surface`, `ridge`, `corner`, `other` node counts. |
| `edge_length_stats` | object | Metric edge lengths over all unique edges: `count`, `min`, `max`, `mean`, `std`, `histogram`, `fraction_short` (ℓ_M < 1/√2), `fraction_conforming` (1/√2 ≤ ℓ_M ≤ √2), `fraction_long` (ℓ_M > √2). |
| `edge_length_stats.histogram` | object | Counts in bins `[0.000, 0.250)`, `[0.250, 0.500)`, `[0.500, 0.707)`, `[0.707, 0.900)`, `[0.900, 1.100)`, `[1.100, 1.414)`, `[1.414, 2.000)`, `[2.000, 3.000)`, `[3.000, 5.000)`, `[5.000,   inf)` (key strings as written). |
| `quality_stats` | object | Knupp quality of every live tet: `count`, `min`, `max`, `mean`, `std`, `histogram`, `fraction_below_0001` (Q < 0.001), `fraction_above_05` (Q ≥ 0.5), `marcum_alauzet_max`, `marcum_alauzet_mean`. |
| `quality_stats.histogram` | object | Counts in bins `[0.00, 0.01)`, `[0.01, 0.10)`, then steps of 0.10 up to `[0.80, 0.90)`, and `[0.90, 1.00]`. |
| `q_a_tolerance` | float | Annealed absolute LL floor `q_a` of the re-anneal before Phase C, which gates C and D. |
| `marcum_alauzet_max`, `marcum_alauzet_mean` | float | Copies of the `quality_stats` values (higher is worse). |
| `wall_time_s` | float | Seconds from iteration start to the end of Phase D. Excludes flat-tet QC and repair, bridge export and statistics. |
| `complexity` | float | Continuous-mesh complexity Σ √det(M)·V/4 over tets and their vertices. |
| `nodes_per_complexity` | float | `n_nodes / complexity`; 0.0 when complexity is 0. |
| `max_node_age` | int | `max(grid.nodeAge)`, the stuck-node indicator read by convergence termination. |

`tools/mesh_report.py --bg-mesh` reproduces the edge-length and quality statistics of a bridge mesh from its `.vol` conversion ([api_reference.md](api_reference.md)).

## 9. Bridge files

`.msh` bridge files are not tracked (`.gitignore`: `*.msh`); a run's bridges stay on the machine
that produced them. Check a local copy with `sha256sum <path>` or `python -m tools.mesh_hash <path>`.

## 10. Case files: `cases/<case>/input/configs/<case>.toml`

A case is one folder, `cases/<case>/`, that holds everything its runs read and write:

| Path | Content |
|---|---|
| `input/configs/<case>.toml` | the case file |
| `input/geom/` | `.geo` and `.step` geometry |
| `input/mesh/` | `.vol` background and start meshes |
| `input/metric/` | `.sol` metric files; a stored input keeps its file name |
| `output/<ID>/` | run outputs (local, `.gitignore`) |

A case carries its own copy of every input it uses; no file is shared between case folders. Test- and bench-only inputs live in `tests/data/`, and
`tests/fixtures.py` owns every test input path. The case file is read with `tomllib` by
`run/case.py::load`; `resolve` turns one run into the configuration that
`run/__main__.py::execute` takes. How to run a case: [guide §4](../amac_3d_guide.md#4-run-a-case). To add a run, add a `[runs.<ID>]` table, put a new metric file in the case's `input/metric/` as
`<family>_<nodes>_<param><value>.sol`, record its sha256 and recipe, and run `--check`; a new
geometry or mesh is a new case folder with its own copies of every input.

| Table | Key | Type | Meaning |
|---|---|---|---|
| `[case]` (required) | `name` (required) | string | the case name, equal to the folder name by convention (not enforced); recorded as `case_name` |
| | `log_prefix` (required) | string | logger identity; the log file is `<ID>.log` |
| | `description` | string | one line |
| `[defaults]` (optional) | any key of the next row except `description`, `metric_sha256`, `recipe` | | values every run inherits |
| `[runs.<ID>]` (one or more) | `description` (required) | string | one line |
| | `geometry`, `background_mesh`, `start_mesh`, `metric` (required, here or in `[defaults]`) | path | `.geo` file; the `.vol` the metric file is sampled on; the `.vol` adaptation starts from; the `.sol` metric file |
| | `iterations` (required, here or in `[defaults]`) | integer | iteration cap; `--iterations` overrides it |
| | `step` | path | STEP file for exact B-rep projection (`Grid.from_mesh(egads_path=)`); needs ESP |
| | `enable_swap`, `bridge_format`, `collapse_sweeps`, `show_collapse_rejections`, `show_split_rejections` | as in `adapt()` | `adapt()` keyword arguments; no shipped run sets them, so the engine defaults apply (swap on, `"msh"` bridges, 30 collapse sweeps, no rejection counters) |
| | `metric_sha256` | 64 lowercase hex characters | sha256 of the metric file, checked by `--check` |
| | `recipe` | inline table `{ family, params }` | the analytic generator call that wrote the metric file, evaluated on `background_mesh`; `tests/integration/test_cases.py` regenerates every recipe byte for byte |

A run ID that is not a bare TOML key is quoted (`[runs."hmin0.0125"]`). Paths resolve against
the case folder, `cases/<case>/` (`run/case.py::resolve`), from any working directory.
Precedence: command line > `[runs.<ID>]` > `[defaults]` > the `adapt()` signature defaults;
`--print-config` prints the source of every value. Unknown keys, wrong types and missing
required keys are errors, all reported together. The thread count is never stored in a case
file.

| Case | Runs | Inputs |
|---|---|---|
| `adjoint` | `default` | `cube.geo`, `netgen_prev.vol`, `adj_metric_reorder.sol` |
| `cross` | `default` (cross metric at the generator defaults; S1 in dated records), `hmin0.0125` (H4 in dated records; the bridge-hash gate case), `step` (as `default` with `step = "input/geom/cube.step"`) | `cube.geo`, `cube.step`, `cube1241.vol`, `cross_1241_s0.1.sol`, `cross_1241_hmin0.0125.sol` |
| `cylinder` | `july2026` (the July 2026 cylinder metric file), `C1`–`C3` (cylinder scaling) | `cube.geo`, `cube1241.vol`, `testMetricCylinder_1241_0.03.sol`, `cyl_1241_s{0.0239,0.0478,0.1195}.sol` |

A case folder holds its inputs, case file and outputs, so it can be copied, archived or removed
as one unit, and a new geometry is a new case folder. One TOML file keeps the case identity,
shared settings and runs in one place with exactly one level of defaults, read with the standard
library. Numerical defaults stay in the `src/amac3d/drivers/adapt.py::adapt` signature and module
constants and are never restated in a case file.

The 0.1.0 release used one `case.toml` per example with `[input]`, `[adapt]` and `[run]` tables.
Its keys map as follows: `[input] geometry`, `mesh_prev`, `mesh`, `metric`, `egads` become
`geometry`, `background_mesh`, `start_mesh`, `metric`, `step`; `[adapt]` keys keep their names
(`iterations`, `enable_swap`, `bridge_format`, `collapse_sweeps`, `show_*_rejections`); `[run]
output_dir`, `output_name`, `output_format` and `log_file` give way to the runner's fixed layout
(`--output`, `adapted_<ID>.vtk`, `<ID>.log`).

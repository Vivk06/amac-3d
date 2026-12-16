# AMAC 3D guide

A guide to metric-driven tetrahedral adaptation with amac-3d 0.2.0: installation, the bundled
cross and STEP examples, metric generation and checks, case configuration, outputs and
diagnostics, mesh conversion, recorded results and their limits, and troubleshooting.

Status: current for 0.2.0. Source of truth: `setup.sh`, `activate.sh`, `pyproject.toml`,
`verify.sh`, `run/`, `cases/*/input/configs/*.toml` and `tools/`. Other documents:
[architecture](architecture.md) (modules, the `Grid` structure, kernels, test layout),
[algorithm](algorithm.md) (equations and the adaptation cycle),
[API reference](reference/api_reference.md) (signatures and every CLI flag),
[file formats](reference/file_formats.md) (every file AMAC reads or writes),
[gate methodology](reference/gate_methodology.md) (how two engine states are compared) and
[project status](results/project_status.md) (recorded measurements with their conditions).

Commit identifiers quoted with a measurement (for example `0cfec0d`) name engine states in the
development history from which this release was prepared. That history is not part of this
repository, so those identifiers do not resolve here; they identify the engine a number was
measured on.

Run every command from the repository root after `source activate.sh`.

## 1. What AMAC does

A metric assigns a desired spacing and direction at each point. AMAC (anisotropic mesh
adaptation code) reads an existing tetrahedral mesh and a metric sampled at its nodes, then
repeatedly splits long edges, collapses short edges, reconnects local tetrahedra (swaps) and
smooths node positions until edges have metric length near 1.

AMAC stores a symmetric positive-definite tensor with six components per node. An isotropic
metric requests the same spacing in every direction; an anisotropic metric can ask for fine
resolution across a feature and larger cells along it. An edge *conforms* when its metric
length lies in [1/√2, √2]. Boundary and quality constraints can leave some edges outside
that band.

AMAC needs an initial mesh; the bundled cases supply one (`cube1241.vol`, 1,241 nodes and
6,144 tetrahedra of the unit cube). Boundary nodes stay on their geometry: analytically on the
planes and spheres of a `.geo` file, or, with the optional ESP/EGADS support, exactly on the
faces and edges of a STEP model. Other curved boundaries use a discrete PN-triangle fallback.

AMAC runs in one process. Its hot loops are Numba kernels, and four of them run on Numba's
TBB threads; results do not depend on the thread count.

## 2. Install and activate

Requirements: Linux x86-64 and CPython 3.14 (tested with 3.14.4). The exact package pins are
the `[dependency-groups]` of `pyproject.toml`:

| Group | Pins |
|---|---|
| `engine` | NumPy 2.4.6, Numba 0.66.0, llvmlite 0.48.0, `tbb` 2023.1.0 |
| `analysis` | Matplotlib 3.11.1 and its dependencies (for `tools/mesh_report.py`) |
| `dev` | SciPy 1.18.0 (reference of a log/exp equivalence test) and Ruff 0.17.6 (format and lint) |

```bash
git clone https://github.com/Vivk06/amac-3d.git
cd amac-3d
bash setup.sh                    # create .venv/, install every group, check the install
source activate.sh               # in every new shell
bash verify.sh                   # format, lint, layers, unit tests, case check
```

### 2.1 `setup.sh`

| Option | Effect |
|---|---|
| `--python PATH` | base interpreter for a new `.venv/` (default `python3.14`, then `python3`); must be CPython 3.14.x; ignored when an existing `.venv/` is reused |
| `--recreate-venv` | delete `.venv/` and build it again |
| `--egads` | also install and verify ESP/EGADS (§2.2) |
| `--force` | with `--egads` only: download the ESP tarball again and re-extract `ESP129/` |

| Step | What it does | On failure |
|---|---|---|
| Interpreter | needs Linux x86-64; with `--egads` also `tar` and `wget` or `curl`; for a new venv, checks the base interpreter is CPython 3.14.x | exit 2 |
| Virtual environment | reuses `.venv/` when it runs CPython 3.14.x, else creates it | an unusable `.venv/`: exit 2, `Re-run with: bash setup.sh --recreate-venv` |
| Pinned packages | `pip install --group engine --group analysis --group dev`; pip output in `.venv/setup_pip.log` | exit 3 with the last 20 log lines |
| Checks | Python 3.14.x; NumPy, Numba, llvmlite, Matplotlib and SciPy import; `.venv/lib/libtbb.so.12` reports TBB interface ≥ 12060; Ruff runs; `pip check` | exit 3 after every check prints |

Exit codes: 0 ok, 1 usage, 2 missing prerequisite, 3 setup failure. Setup writes only
`.venv/`, and with `--egads` also `ESP129/` and `downloads/`; all three are ignored by git.
To remove the environment, delete them: `rm -rf .venv ESP129 downloads`.

### 2.2 Optional ESP/EGADS for STEP geometry

ESP is needed only to project boundary nodes onto a STEP model. EGADS ships inside NASA's ESP
prebuilt (with its own OpenCASCADE and Python bindings) and is not pip-installable.

```bash
bash setup.sh --egads            # the steps above, then download, extract and verify ESP 1.29
bash setup.sh --egads --force    # download again, delete ESP129/, extract again
```

The tarball `ESP129-linux-x86_64.tgz` (about 720 MB) is downloaded into `downloads/` from
`https://acdl.mit.edu/ESP/PreBuilts/`, or from `https://acdl.mit.edu/ESP/archive/` once a
newer release has replaced it there; a valid cached tarball is reused. Setup extracts it into
`ESP129/`, runs ESP's own vendor setup (which also writes launchers to `~/Desktop` and
installs ESP's Python 3.12; AMAC never puts that Python on `PATH`), checks the expected
libraries, and finally imports pyEGADS from `.venv/bin/python`, builds a unit box (6 faces)
and calls `invEvaluate`. Expected end: `All EGADS checks passed.`

`ESP_VERSION` selects the directory `ESP${ESP_VERSION}` (default 129) for both scripts.

### 2.3 `activate.sh`

`source activate.sh` checks before it changes the shell:

| Check | Error | Remedy |
|---|---|---|
| sourced, not executed | `ERROR: activate.sh must be SOURCED, not executed.` | `source activate.sh` |
| `.venv/bin/python` runs | `ERROR: no working venv interpreter at <repo>/.venv/bin/python` | `bash setup.sh` |
| `.venv/lib/libtbb.so.12` has TBB interface ≥ 12060 | `ERROR: numba's TBB threading layer needs TBB interface >= 12060 ...` | `bash setup.sh`, or the printed `pip install tbb==...` |

A failed check prints `The environment has NOT been activated.` When the checks pass it
activates `.venv/` (deactivating any other venv first), sets `PYTHONPATH` to `src/` and the
repository root (plus `pyESP` when ESP is installed) and drops inherited entries, exports the
ESP variables when `ESP129/` is complete and unsets them otherwise, strips ESP's own Python
from `PATH`, puts `.venv/lib` first on `LD_LIBRARY_PATH`, sets `NUMBA_THREADING_LAYER=tbb`,
`PYTHONNOUSERSITE=1`, and unsets `PYTHONHOME`. It prints a summary with the interpreter, the
ESP state, `PYTHONPATH` and the TBB library it selected.

Why TBB: a system `libtbb.so.12` older than interface 12060 (Ubuntu 22.04 ships 12050) makes
Numba silently fall back to OpenMP. `activate.sh` puts the venv's newer library first and
forces `NUMBA_THREADING_LAYER=tbb`, so Numba fails loudly instead. Activated shells are the
supported way to run AMAC; a direct `.venv/bin/python` call from an unactivated shell can lose
TBB on such a machine (fix in §12). Conda, pyenv or another venv in the same shell are
replaced for the session by the activation; start from a plain shell if in doubt.

### 2.4 Check the install

```bash
python -V
python -c "from amac3d.base.kernels import warmup; warmup(); print('jit ok')"
python -c "import numpy as np; from numba import njit, prange, threading_layer; f=njit(parallel=True)(lambda x: sum([x[i] for i in prange(x.size)])); f(np.ones(4)); print(threading_layer())"
python -c 'from pyEGADS import egads; print("ok")'     # only with ESP
bash verify.sh
```

Expected: `Python 3.14.4`, `JIT warm-up: <t>s` then `jit ok`, `tbb`, and with ESP `ok`. Kernels
carry `@njit(cache=True)`: the first run compiles them and caches them beside their modules
under `src/amac3d/`; later runs reuse the cache.

## 3. The bundled cases

A case is one folder, `cases/<case>/`, with its case file `input/configs/<case>.toml`, its own
copies of every geometry, mesh and metric file under `input/{geom,mesh,metric}/`, and local run
outputs under `output/<ID>/` (ignored by git). Every run records the sha256 of its metric file,
and every generated metric also records the generator recipe that reproduces it byte for byte.

| Case file | Run | Inputs | Notes |
|---|---|---|---|
| `cases/cross/input/configs/cross.toml` | `default` | `cube.geo`, `cube1241.vol`, `cross_1241_s0.1.sol` | cross metric at the generator defaults |
| | `hmin0.0125` | same mesh, `cross_1241_hmin0.0125.sol` | cross metric with `h_min = 0.0125`; the bridge-hash gate case |
| | `step` | as `default`, plus `cube.step` | boundary projection onto the STEP model; needs ESP/EGADS |
| `cases/cylinder/input/configs/cylinder.toml` | `july2026` | `cube.geo`, `cube1241.vol`, `testMetricCylinder_1241_0.03.sol` | the July 2026 cylinder metric file; the generator does not reproduce it (§5.3) |
| | `C1`, `C2`, `C3` | same mesh, `cyl_1241_s{0.0239,0.0478,0.1195}.sol` | cylinder metric scaled so its complexity matches the cross metric at scale 0.1, 0.2 and 0.5 |
| `cases/adjoint/input/configs/adjoint.toml` | `default` | `cube.geo`, `netgen_prev.vol`, `adj_metric_reorder.sol` | a sample adjoint-based metric on a Netgen cube mesh; it has no generator recipe |

Every run caps at 20 iterations (`[defaults] iterations = 20`).

### 3.1 Cases of the 0.1.0 release

The four 0.1.0 example folders became runs of the case files above. Their geometry, mesh,
STEP and metric files are byte-identical to the 0.1.0 inputs, and the 0.1.0 `[adapt]` settings
(`iterations = 20`, swap on, `msh` bridges, 30 collapse sweeps, no rejection detail) are the
case defaults and engine defaults.

| 0.1.0 case | 0.2.0 command | Metric sha256 (first 16) |
|---|---|---|
| `cases/cube_cross/case.toml` | `python -m run cases/cross/input/configs/cross.toml default` | `71bff782e7a5b94f` |
| `cases/cube_cross_coarse/case.toml` | `python -m run cases/cross/input/configs/cross.toml hmin0.0125` | `565fc47a635a51c6` |
| `cases/cube_cylinder/case.toml` | `python -m run cases/cylinder/input/configs/cylinder.toml july2026` | `9569670cc05b6a55` |
| `cases/cube_egads/case.toml` | `python -m run cases/cross/input/configs/cross.toml step` | `71bff782e7a5b94f` |

The 0.1.0 runner `python -m run.adapt <case.toml> --output-dir DIR` is replaced by
`python -m run <case-file> <ID> --output DIR`; the 0.1.0 commands in older notes are historical.

## 4. Run a case

```mermaid
flowchart TD
    A["case file + run ID + CLI options"] --> B["load and validate: known keys, types, required inputs"]
    B -->|invalid| R["exit 1, every problem listed"]
    B -->|valid| M{"check or print-config mode?"}
    M -->|print-config| P["print the resolved case and the source of each value"]
    M -->|check| K["read inputs: files exist, metric and mesh node counts, metric sha256, STEP loads"]
    M -->|neither| G{"inputs present and no adaptation_history.json in the output (or --force)?"}
    G -->|no| R
    G -->|yes| W["write run.toml, open the log"]
    W --> L["build the fixed background Grid (mesh + metric) and the working Grid"]
    L --> I["adaptation iterations (section 6)"]
    I --> O["bridges per iteration, adaptation_history.json, adapted_ID.vtk"]
```

Check a run without starting an adaptation:

```bash
python -m run cases/cross/input/configs/cross.toml default --check
python -m run cases/cross/input/configs/cross.toml default --print-config
```

`--check` reports `OK <case-file> <ID>` or one `FAIL` line per problem: the file parses and its
keys are known, every input exists, the metric has as many nodes as the background mesh, the
metric sha256 equals `metric_sha256`, the output policy, and a given STEP model loads (without
pyEGADS it prints `SKIP: STEP not loaded (pyEGADS not importable)` and still passes).
`--print-config` prints the resolved settings as TOML with the source of each value (`cli`,
`case`, `defaults`, `engine` or `runner`).

Run the cross example. An adaptation can take minutes; give it a scratch output directory:

```bash
python -m run cases/cross/input/configs/cross.toml default --threads 4 --output /tmp/amac-runs/cross_default
```

| Argument | Default | Effect |
|---|---|---|
| `case_file` | required | a case file `cases/<case>/input/configs/<case>.toml` |
| `case_id` | required | one `[runs.<ID>]` of that file; an unknown ID exits 1 and lists the valid ones |
| `--threads N` | Numba's launch value | `prange` thread count, capped at `NUMBA_NUM_THREADS`; never stored in a case file |
| `--iterations N` | the run's `iterations` (20) | iteration cap; the convergence test can stop earlier |
| `--output DIR` | `cases/<case>/output/<ID>/` | output directory |
| `--force` | off | without it, a run refuses an output directory that holds `adaptation_history.json`; with it, files are overwritten in place and higher-numbered bridges of an earlier, longer run stay |
| `--check`, `--print-config` | off | read-only modes above |

The console shows a `RUN CONFIGURATION` block, `JIT warm-up`, then per iteration
`=== Iteration i/20 ===`, each phase's counts, `[QC] Flatness check`,
`Bridge file written: .../bridge_<i-1>.msh` and a summary with edge-length and quality
histograms. A converged run prints `✓ Converged: edge-length extremes stable (<1% change) for
2 consecutive iterations — terminating at iteration k/20`. The run ends with the final
diagnostic report and `Adaptation finished.`

Threads: `adapt` prints `Parallel: numba threads=T, threading layer=tbb` at the start. Set the
upper limit at launch with `NUMBA_NUM_THREADS` and the per-run count with `--threads`. Pin and
record the count when you time runs; the mesh does not depend on it.

For a quick look while you develop a metric, lower `--iterations`, or set
`enable_swap = false` in a run of your own case file.

### 4.1 The STEP-backed example

With ESP installed (§2.2):

```bash
python -m run cases/cross/input/configs/cross.toml step --check
python -m run cases/cross/input/configs/cross.toml step --threads 4 --output /tmp/amac-runs/cross_step
```

The run pairs `cube.step` with the Netgen mesh `cube1241.vol` and the `.geo` description. The
STEP model supplies exact boundary projection where pyEGADS maps a mesh surface or curve to a
CAD face or edge; the mesh still supplies the starting tetrahedra and the boundary tags. A
STEP file alone is not an initial volume mesh. The adapter accepts exactly one CAD body; a
surface whose triangles map to their nearest face for fewer than 95 % of them is warned about
but still used, and a failed inverse evaluation falls back to the analytic or discrete
projection for that node without a counted total. Check the boundary of a curved model with
the fidelity tool (§7.3).

### 4.2 Recording a run

A run writes `run.toml` before adaptation starts: every resolved setting, the sha256 of the
case file and of every input, the git commit and a `dirty` flag (uncommitted changes under
`src run tools cases`), a hash of the engine and runner sources, the thread count, the
threading layer, the Python, NumPy and Numba versions, the host and the start time. Keep it
with any number you report. To also record wall time and peak memory, wrap the run in GNU
`time`:

```bash
mkdir -p /tmp/amac-runs/cross_hmin && /usr/bin/time -v -o /tmp/amac-runs/cross_hmin/resources.txt \
  python -m run cases/cross/input/configs/cross.toml hmin0.0125 --threads 4 --output /tmp/amac-runs/cross_hmin
```

## 5. Metric fields

### 5.1 Generate an analytic metric

`tools/analytic_metric.py` samples a registered analytic field (`cross`, `cylinder`,
`uniform`) at every node of a Netgen `.vol` mesh and writes a Medit `.sol` file:

```bash
mkdir -p /tmp/amac-metrics
python -m tools.analytic_metric list
python -m tools.analytic_metric generate --mesh cases/cross/input/mesh/cube1241.vol --metric cross \
  -p scale=0.2 --output /tmp/amac-metrics/cross_1241_s0.2.sol
python -m tools.analytic_metric complexity --metric cylinder -p scale=0.0239
```

`list` prints each field with its default parameters, `generate` writes one six-component
tensor per node (`-p KEY=VALUE` repeats), and `complexity` integrates a field over the unit
cube. Formulas and defaults: [algorithm §9](algorithm.md#9-analytic-metric-fields). Expected
output of `generate`: `Generated <file>: 1241 nodes, metric='cross'`.

### 5.2 Check a metric before using it

```bash
python -m tools.analytic_metric validate --mesh cases/cross/input/mesh/cube1241.vol --metric cross \
  --reference cases/cross/input/metric/cross_1241_s0.1.sol
python -m tools.analytic_metric validate --mesh cases/cross/input/mesh/cube1241.vol --metric cross \
  -p h_min=0.0125 --reference cases/cross/input/metric/cross_1241_hmin0.0125.sol --tolerance 1e-12
sha256sum cases/*/input/metric/*.sol
```

`validate` compares the analytic field with a reference file at the same nodes and reports the
maximum relative error and the count of exact components; `--verbose` lists the worst nodes and
`--tolerance` makes a larger error exit 1. Pass the same `-p` assignments as the generation
command. For both cross files the expected result is `Max relative error: 0.000000e+00` and
`Exact matches: 7446/7446 (100.0%)`. The unit tests regenerate every recipe in the case files
and compare byte for byte, and `--check` compares each metric with its recorded sha256.

A mismatch comes from different field parameters, a different node order, or another
component order. AMAC's order is the upper triangle `M11, M12, M13, M22, M23, M33`; an external
Medit writer may use another. Rebuild one anisotropic 3×3 matrix and check its eigenvalues
before you load a foreign field; an isotropic test field `M = h⁻² I` checks spacing and units.

### 5.3 The cylinder metric file of July 2026

The generator does not reproduce `testMetricCylinder_1241_0.03.sol` (run `july2026`): `M13`,
`M23` and `M33` agree; `M11` and `M22` of the file are larger (maximum relative error 17.75),
consistent with an unrecorded term such as a size floor; and `M12` differs (1.0) because the
generator's polar angle was corrected after the file was written. The file is kept as the record of that run; the runs
`C1`–`C3` use generator output with recorded recipes. Details:
[algorithm §9.2](algorithm.md#92-cylinder-cylinder).

### 5.4 Supply your own metric

Every tensor must be symmetric positive definite; clip eigenvalues to a positive floor before
writing. AMAC does not compute metrics from flow solutions (no Hessian recovery): produce the
tensors in your solver's post-processing, sampled at the nodes of the background mesh, and write
them with the generator's writer:

```python
from tools.analytic_metric import write_sol
write_sol("/tmp/amac-metrics/my_metric.sol", tensors)   # one 6-list per node, in .vol node order
```

Or pass a function `f(x, y, z) -> [M11, M12, M13, M22, M23, M33]` in library use (§9). A new
registered field is a function `f(x, y, z, **params)` in `tools/analytic_metric.py` decorated
with `@register_metric(name, description, {param: default})`.

### 5.5 Background field and working mesh

`background_mesh` and its `metric` define a fixed sampled field. `start_mesh` supplies the
elements the operators change; the bundled runs use the same file for both. Each node the
working grid creates or moves samples the background field at its new position by
Log-Euclidean interpolation inside the containing background tet. AMAC interpolates matrix
logarithms to preserve positive definiteness; averaging tensor entries would change the target
edge lengths. The background mesh must cover every position the working mesh queries.

## 6. Inside one adaptation iteration

```mermaid
flowchart TD
    S(["iteration i"]) --> P0["anneal the quality floor and the edge band; refresh the active edges"]
    P0 --> A["A, coarsen: swap, collapse until quiescent, swap"]
    A --> B["B, smooth: smooth, swap"]
    B --> P1["re-anneal; refresh the active edges"]
    P1 --> C["C, refine: split, collapse until quiescent, swap"]
    C --> D["D, smooth: smooth, swap"]
    D --> Q["flat-tet check and guarded repair; write bridge_i and the history record"]
    Q --> T{"edge-length extremes stable, or iteration cap reached?"}
    T -->|continue| S
    T -->|stop| E(["final report; the runner exports adapted_ID.vtk"])
```

Each local change passes its boundary, signed-volume, quality and collision checks before it is
committed. The iteration cap is a maximum: the loop stops earlier once the minimum and maximum
metric edge lengths change by less than 1 % for two consecutive iterations after at least five
iterations, unless some node has been stuck for 50 smoothing passes while the band is still
unhealthy. Record both the cap and the completed iteration count when you compare runs. The
equations, gates and constants: [algorithm §5–§7](algorithm.md#7-the-adaptation-loop).

## 7. Outputs and diagnostics

### 7.1 Output files

| File | Content |
|---|---|
| `run.toml` | resolved settings, input hashes, git state, thread count and versions (§4.2) |
| `<ID>.log` | every console line, time-stamped |
| `bridge_<i>.msh` | the mesh after iteration `i+1` (Gmsh 2.2 ASCII; `bridge_format = "vol"` writes `.vol`, `"both"` both) |
| `adaptation_history.json` | one record per iteration: node and tet counts, operator counts, edge-length and quality statistics, complexity, wall time |
| `adapted_<ID>.vtk` | the final mesh for visualisation |

In a fresh output directory the highest-numbered bridge is the final mesh. Every file and field:
[file formats §7–§8](reference/file_formats.md#7-output-directory-tree).

### 7.2 Read the numbers

The edge-length summary measures the mesh in its target metric. The conforming percentage
counts edges with metric length in [1/√2, √2]; it is a fraction, not a proof that every element
is valid. Compare the minimum and maximum lengths to see whether extreme edges remain;
constrained boundary edges can stay outside the band.

The Knupp quality Q describes tetrahedron shape in the metric: a regular tet scores 1, a flat
tet 0. Mean Q describes the whole mesh; the minimum and the fraction below 0.001 expose poor
cells. Q gives an inverted tet the score of its mirror image, so AMAC checks signed volume
before it accepts an operation. A mesh with zero flat tets can still contain isolated poor
cells; inspect the final mesh if your solver is sensitive to them.

Complexity, ∫√det M, estimates the node budget the metric implies; the history also records
nodes divided by complexity. AMAC reports the ratio and does not use it to throttle splits.
Compare complexity only for the same domain and metric definition.

### 7.3 Inspect a mesh

AMAC reads `.vol` meshes, so convert a bridge first (§8). Histograms of the metric- and
physical-space dihedral angles and the metric edge length:

```bash
last=$(ls /tmp/amac-runs/cross_default/bridge_*.msh | sort -V | tail -n 1)   # the final mesh
python -m tools.convert_mesh "$last" /tmp/amac-runs/cross_default/adapted.vol \
  --geo cases/cross/input/geom/cube.geo --with-edges
python -m tools.mesh_report --geo cases/cross/input/geom/cube.geo --mesh /tmp/amac-runs/cross_default/adapted.vol \
  --bg-mesh cases/cross/input/mesh/cube1241.vol --metric cases/cross/input/metric/cross_1241_s0.1.sol \
  --title "cross default" --output /tmp/amac-runs/cross_default/report.png
```

With `--bg-mesh`, every node of `--mesh` gets its
metric by Log-Euclidean interpolation in the background mesh, as in the run itself; without it
the `.sol` must match the mesh's node count and order, which an adapted mesh does not. The
tool writes `<base>_hist.png` and `<base>_pct.png` and prints node and tet counts, conforming
fraction, mean edge length, mean, minimum and maximum Q and the flat-tet count.

The figure below plots the metric edge lengths of the bundled input mesh `cube1241.vol` with
the cross metric `cross_1241_s0.1.sol`, counting each unique edge once; the dashed lines mark
the conforming band. It describes the starting mesh, not an adaptation result.

![Metric edge lengths on the bundled cube input](figures/metric_edges.svg)

Boundary fidelity of a mesh against a STEP model (needs pyEGADS): the distance of each boundary
node to its EGADS face or edge (maximum, mean, RMS and projection coverage), printed to the
console:

```bash
python -m tools.boundary_fidelity --geo cases/cross/input/geom/cube.geo \
  --mesh cases/cross/input/mesh/cube1241.vol --step cases/cross/input/geom/cube.step
```

![Schematic of boundary-node distance to a CAD face](figures/cad_distance_definition.svg)

The drawing shows only the measured quantity; its distances do not come from a case.

Surface tags of a `.vol` against its geometry:

```bash
python -m tools.audit_surface_tags cases/cross/input/mesh/cube1241.vol cases/cross/input/geom/cube.geo
```

Quality, classification and complexity of a grid in Python (expected values for the unadapted
cross input are in [project status](results/project_status.md#reference-values-of-the-bundled-input)):

```python
from amac3d.mesh.grid import Grid
from amac3d.records.diagnostics import (compute_complexity, compute_edge_lengths,
                                        compute_element_qualities, count_flat_tets,
                                        count_node_classifications)

geo, vol = "cases/cross/input/geom/cube.geo", "cases/cross/input/mesh/cube1241.vol"
grid = Grid.from_mesh(geo, vol, metric_path="cases/cross/input/metric/cross_1241_s0.1.sol")
el, eq = compute_edge_lengths(grid), compute_element_qualities(grid)
print(f"conforming {el['fraction_conforming']:.1%}, metric edge range [{el['min']:.3f}, {el['max']:.3f}]")
print(f"mean Q {eq['mean']:.4f}, min Q {eq['min']:.4f}, flat tets {count_flat_tets(grid)}")
print(count_node_classifications(grid), f"complexity {compute_complexity(grid):.1f}")
```

## 8. Mesh conversion

```bash
last=$(ls /tmp/amac-runs/cross_default/bridge_*.msh | sort -V | tail -n 1)   # the final mesh
python -m tools.convert_mesh "$last" /tmp/amac-runs/cross_default/adapted.vol \
  --geo cases/cross/input/geom/cube.geo --with-edges
python -c "from amac3d.mesh.mesh_io import validate_vol_file; print(validate_vol_file('/tmp/amac-runs/cross_default/adapted.vol'))"
```

`--geo` reclassifies surface faces against the `.geo` planes and spheres; `--with-edges` writes
the `edgesegmentsgi2` ridge segments. Without them, a `.vol` loses ridge and corner
classification when read back. The output path defaults to the input name with `.vol`; give an
explicit path outside `cases/*/input/`. The in-library converter
`amac3d.mesh.mesh_io.convert_msh_to_vol(msh, vol)` writes neither ridge segments nor
reclassified tags. `validate_vol_file` on `cube1241.vol` gives `{'valid': True, 'n_points': 1241,
'n_surface_elements': 768, 'n_volume_elements': 6144, 'has_edge_segments': True, 'errors': []}`.

| Target | Supported | Verified in this repository |
|---|---|---|
| Netgen / NGSolve | `.vol` with `points`, `surfaceelements`, `volumeelements` and (with `--with-edges`) `edgesegmentsgi2` | the sections; loading in NGSolve is not tested |
| SU2, Fluent, Gmsh 2.2 tools | `.msh` bridges with `$PhysicalNames` `surface_<id>` and `volume_1`; surface tags are the `.geo` surface IDs | the file header; reading in those programs is not tested |

## 9. Library use

```python
from amac3d.drivers.adapt import adapt
from amac3d.mesh.grid import Grid
from amac3d.mesh.mesh_io import convert_msh_to_vol, export_mesh

geo, vol = "cases/cross/input/geom/cube.geo", "cases/cross/input/mesh/cube1241.vol"
bg = Grid.from_mesh(geo, vol, metric_path="cases/cross/input/metric/cross_1241_s0.1.sol")
grid = Grid.from_mesh(geo, vol, metric_function=bg.metric)   # nodes sample the background field
adapt(grid, 20, output_dir="/tmp/amac-runs/library", enable_swap=True)
export_mesh(grid, "/tmp/amac-runs/library/final", "msh")     # path without extension
convert_msh_to_vol("/tmp/amac-runs/library/final.msh", "/tmp/amac-runs/library/final.vol")
```

`Grid.from_mesh(..., egads_path="cases/cross/input/geom/cube.step")` adds STEP projection.
Single operators (`split_pass`, `collapse_pass`, `local_reconnection`, `smooth_pass`) can be
called on a grid; call `grid.cleanDeadElements()` after any pass that removes nodes or tets and
before reading boundary maps. Signatures: [API reference](reference/api_reference.md).

## 10. Verification and tests

`bash verify.sh` activates the environment and runs every step even when one fails, printing
one `PASS` or `FAIL` line per step and the temporary log directory where it writes each step's
log. It starts no case run; a few unit tests run one-iteration adaptations in temporary
directories.

| Step | Checks |
|---|---|
| `env` | `python` is `.venv/bin/python` and `NUMBA_THREADING_LAYER` is `tbb` |
| `format`, `lint` | `ruff format --check .` and `ruff check .` |
| `layers` | `tools/check_layers.py`: every package import respects the layer order ([architecture](architecture.md#layer-model)) |
| `tests` | `python -m unittest discover -s tests -t . -p 'test_*.py' -v`; the PASS line gives the run and skip counts and lists every skip |
| `cases` | the `--check` of every run of every case file |

Single modules and named groups:

```bash
python -m unittest tests.numerics.test_metric -v
python tests/runner.py --suite all -v
python tests/runner.py --mesh my/mesh.vol --geo my/geometry.geo --metric my/metric.sol --suite all
```

The `--mesh`, `--geo` and `--metric` overrides reach the tests that load their grid through
`tests.fixtures.load_test_mesh`; tests with fixed inputs keep them.

Expected skips on a fresh checkout:

| Reason | Tests | What removes the skip |
|---|---|---|
| pyEGADS not importable | `test_egads_topo`, `test_egads_projection`, `test_egads_adaptation` | `bash setup.sh --egads`, then `source activate.sh` |
| example run outputs missing | `test_diagnostics` and `test_surface_tags` read stored runs under `cases/*/output/` | the runs below |
| opt-in acceptance runs | `test_acceptance_runs`: the coarse-cross quality bands, 1-vs-4-thread bridge equality and the STEP boundary distance | `AMAC_ACCEPTANCE=1` (below) |
| slow acceptance adaptation | two four-iteration acceptance runs in `test_end_to_end` (hours), unconditionally skipped | remove the decorator for an acceptance run |

The stored-run tests read the default case output directories, so they are populated only by
runs without `--output`:

```bash
python -m run cases/adjoint/input/configs/adjoint.toml default --threads 4
python -m run cases/cylinder/input/configs/cylinder.toml july2026 --threads 4
python -m tools.convert_mesh cases/adjoint/output/default/bridge_3.msh
```

These write `cases/<case>/output/<ID>/` (ignored by git). The opt-in acceptance runs start
four adaptations (one of 12 iterations, three of 3 iterations; the 12-iteration run took about
33 s with 4 threads on the release check machine) and write to a scratch directory, which must
be empty or absent:

```bash
AMAC_ACCEPTANCE=1 AMAC_ACCEPTANCE_DIR=/tmp/amac-runs/acceptance \
  python -m unittest tests.integration.test_acceptance_runs -v
``` Engine-change comparisons
(bridge hashes, bands, benchmarks) follow the [gate methodology](reference/gate_methodology.md).

## 11. Recorded results and limits

The [project status](results/project_status.md) holds every recorded measurement with its
engine commit, date, case, iterations and threads. Apart from the first row, the numbers
were measured on the development engine before this release; compare a new run only with a row whose case, metric,
iteration cap, engine state and date are recorded.

| Run (metric) | Engine and date | Iterations | Tets | Conforming | Mean Q | Flat |
|---|---|---:|---:|---:|---:|---:|
| cross `hmin0.0125`, measured on this release | 0.2.0 tree, 2026-12-17, one process, 4 threads | 12 | 2,696 | 89.44 % | 0.5400 | 0 |
| cross `hmin0.0125` (the 0.1.0 `cube_cross_coarse` metric) | `0cfec0d`, 2026-12-08, one process, 4 threads | 12 | 2,696 | 89.44 % | 0.5400 | 0 |
| cross `hmin0.0125` | `4da7d28`, 2026-11-05, one process, 4 threads | 12 | 2,696 | 89.44 % | 0.5400 | 0 |
| cross with `h_max = 0.125` (`tests/data/cross_1241_hmax0.125.sol`, not a shipped run) | `4da7d28`, 2026-11-05, one process, 4 threads | 20 | 6,896 | 76.47 % | 0.2778 | 0 |

The `h_max = 0.125` run had minimum Q 2.690e-03, below the 0.01 poor-element threshold, with no
flat or inverted tet, and mean Q below the 0.3 target of the study it came from. The
`hmin0.0125` capture of 2026-12-08 is the stored bridge-hash baseline, and
the first row is the gate run made on this release against it: all 12 bridge hashes and
per-iteration records equal the baseline
([project status](results/project_status.md#measurement-on-this-release)).

Limits:

- AMAC needs an initial volume mesh and does not compute metrics from solutions.
- One connected mesh and one CAD body. CAD face mapping confidence is advisory, and a failed
  inverse evaluation falls back silently; no curved-geometry adaptation gate has been run.
- The analytic `.geo` reader recognises planes and spheres only; other boundaries use the
  discrete fallback, which can have larger geometric error.
- Packed face keys are exact for node indices below 2^20 (1,048,576 nodes).
- Wall time grew about as tets^1.3 over the sensitivity study meshes of 2026-11-04; the
  target of 2 h for a 20-iteration adaptation at 100k tets was met by one measured case only
  ([project status](results/project_status.md#accepted-limits)).

## 12. Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| `ERROR: numba's TBB threading layer needs TBB interface >= 12060 ...` | the venv's `tbb` wheel is missing or too old | `bash setup.sh`, then `source activate.sh` |
| `NumbaWarning: ... The TBB threading layer is disabled`, a Numba error about `tbb`, or a hang | the process loaded a system `libtbb.so.12` older than 12060, usually from an unactivated `.venv/bin/python` call | `source activate.sh`; for direct calls install the shim below |
| `ModuleNotFoundError: No module named 'pyEGADS'` | ESP missing, or the shell is not activated | `bash setup.sh --egads`, then `source activate.sh` |
| `activate.sh` warns `pyEGADS is not importable` | partial or moved ESP install | `bash setup.sh --egads --force` |
| `python` is not `.venv/bin/python` | the shell was not activated | `source activate.sh` |
| `ERROR: .../adaptation_history.json already exists. Use --force to overwrite.` | the output directory holds a result | choose another `--output`, or keep a copy and add `--force` |
| `ERROR: unknown case '<ID>'; valid IDs: ...` | the run ID is not in that case file | use one of the listed IDs |
| a `--check` `FAIL` | a missing input, a node-count mismatch between metric and background mesh, or a metric sha256 mismatch | fix the named input; relative paths resolve against `cases/<case>/` |
| wrong edge lengths, then `IndexError` in `compute_element_qualities` (library use) | the `.sol` node count differs from the mesh; `Grid.from_mesh` does not compare them | run `--check`, or compare `sed -n 4p metric.sol` with the count after `points` in the `.vol` |
| kernels misbehave after a Numba or NumPy change | stale JIT cache | `find src/amac3d -name __pycache__ -type d -exec rm -rf {} +` |
| `IndexError` or `KeyError` during adaptation | possibly a boundary that is not a closed 2-manifold | check the mesh with `validate_vol_file` or regenerate it |

TBB shim for direct `.venv/bin/python` calls from unactivated shells (needed only where the
system `libtbb.so.12` is older than interface 12060). It preloads the venv's TBB at interpreter
start and replaces any existing `sitecustomize.py` in the venv:

```bash
.venv/bin/python - <<'SHIM'
import pathlib, sysconfig
pathlib.Path(sysconfig.get_paths()["purelib"], "sitecustomize.py").write_text(
    '''try:
    import ctypes, os, sys
    _lib = os.path.join(sys.prefix, "lib", "libtbb.so.12")
    if os.path.exists(_lib):
        ctypes.CDLL(_lib, mode=ctypes.RTLD_GLOBAL)
except Exception:
    pass
''')
SHIM
```

## 13. References

- Loseille & Alauzet (2011): continuous mesh framework and metric complexity; the cross and
  cylinder analytic metric forms follow Loseille & Alauzet and Marcum & Alauzet (2020).
- Loseille & Löhner (2010): local cavity adaptation and the quality gate.
- Knupp (2001): algebraic tetrahedron quality.
- Michal & Krakos (2012): metric edge length and edge primitive operations.
- Alauzet (2010): Log-Euclidean metric interpolation.
- Vlachos et al. (2001): PN triangles for the discrete curved-boundary fallback.
- Balan, Park & Anderson, and NASA refine: the adaptation cycle, annealed gates and pliant
  smoothing.

The full bibliography with section references is in [algorithm §12](algorithm.md#12-references).

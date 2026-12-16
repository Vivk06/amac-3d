# Gate methodology

Scope: how two engine states are compared: the serial gate ladder (operator benchmark, bridge-hash check, full-run check, study-scale check), the tools that capture and compare baselines, the schema of `tools/baseline/accel_baseline.json`, the construction of `f` and `study_scale_ref`, and the quality bands between engine states. Status: current. Source of truth: `tools/baseline/accel_baseline.json`, `tools/mesh_hash.py`, `tools/bench.py`, `tools/populate_baseline.py`. This file holds the method and the bands; measured values are in [project status](../results/project_status.md).

The bands and the baselines were set and captured on the development engine before this release. Commit identifiers quoted here name engine states in that development history, which is not part of this repository; they identify the engine a baseline or band was measured on. Run IDs H4 and S1 are the names dated records use for the cross runs `hmin0.0125` and `default`; X3 is the cross metric with `h_max = 0.125` (`tests/data/cross_1241_hmax0.125.sol`), and S2–S4, H1, H3, X1 and X2 were other cross metrics of a sensitivity study whose files are not in this repository.

Every run command below starts an adaptation; give it a scratch output directory, so that stored runs under `cases/*/output/` stay untouched. `tools.mesh_hash` and `tools.bridge_hash_check` are read-only. `tools.bench` writes the file given with `--output`, and `tools.populate_baseline` rewrites `tools/baseline/accel_baseline.json`.

The gate runs are runs `hmin0.0125` and `default` of the cross case, `cases/cross/input/configs/cross.toml`. Dated records name them H4 and S1; the metric bytes are the same (`cross_1241_hmin0.0125.sol` and `cross_1241_s0.1.sol`), and these are also the metric files of the 0.1.0 examples `cube_cross_coarse` and `cube_cross`. The bridge hashes depend on mesh content, not on paths, so `accel_baseline.json` holds across the move to case folders (2026-12-16).

## Principles

1. **Serial.** Every gate is measured in one process; the study driver has no worker option since 2026-10-18 (earlier gate runs passed `--workers 1`). The mesh depends on neither the worker count nor the thread count; serial stays the gate configuration because it isolates algorithmic gains and keeps comparability with the stored records. Records made under Jacobi smoothing in workers depend on the worker count, so bit-identity comparisons with them run at one worker.
2. **Exact changes are gated on equality, outcome-changing changes on bands.** A change that keeps the arithmetic exact must reproduce the stored bridge hashes. A change that can alter accept/reject decisions is gated on conforming fraction, mean Q, flat tets and complexity. A regression is bisected over the outcome-changing changes only.
3. **One interpreter.** A baseline holds only for the interpreter that produced it. Compare runs from `.venv` only, and record the `environment` block; changing a pin in `pyproject.toml` changes the engine state.
4. **Pin threads for timings.** Serial means one process; `prange` kernels still use threads. Set `NUMBA_NUM_THREADS` or pass `--threads N` to the case runner (`python -m run`), and record it.
5. **Archive before overwrite.** `--force` re-runs write in place; copy a baseline case first.

## The ladder

The operator benchmark checks performance changes; the bridge-hash check checks exact
changes against a baseline captured on the same cycle; the full-run and study-scale checks
measure outcomes at checkpoints. All gate runs use one process.

| Check | What it measures | Case and input | Workers | Cost (reference engine) | Run after |
| --- | --- | --- | ---: | --- | --- |
| Operator benchmark | Six timings: `collapse_pass` once, `split_pass` once (`q_r=inf`), `smooth_pass(3)`, `compute_element_qualities`, `compute_edge_lengths`, and the intersection aggregate (timed as one `collapse_pass`; intersection is 82 % of its cost) | `cases/cross/input/mesh/cube1241.vol` with `tests/data/cross_1241_hmax0.125.sol` (the X3 metric) and `cases/cross/input/geom/cube.geo`; 6144 tets, 7768 edges as stored | 1 | about 3 min | performance changes |
| Bridge-hash check | `mesh_hash_msh` of the bridge meshes `bridge_0.msh` to `bridge_11.msh` of a 12-iteration run against `bridge_hashes.all_bridge_hashes`; `bridge_1` and `bridge_2` are the stored gate pair | `hmin0.0125`, 12 iterations | 1 | about 20 min at the reference engine (estimate); 241.58 s at `5ac083d`; 68.48 s after the ridge-edge cache (2026-10-09); 31.18 s at `0cfec0d` (2026-12-08, `--threads 4`) | exact changes against a same-cycle baseline |
| Full-run check | Wall time and quality of a complete run: per-iteration node and tet counts, edge-length and quality statistics, final conforming fraction, mean and minimum Q, flat tets | `hmin0.0125`, 12 iterations | 1 | 2 to 3 h at the reference engine (estimate); 339.11 s at the whole-loop JIT engine | checkpoints |
| Study-scale check | Quality and wall time at study scale | `default` (then the archived X3), 12 iterations | 1 for the serial gate; a separate parallel gate | 30 to 40 h serial at the reference engine (estimate) | checkpoints |

The study-scale check has no stored baseline by design: a serial `default` run at the reference engine's speed is the 30 to 40 h run the acceleration work exists to avoid. Its reference is constructed from `f` (below).

The reference-engine costs are estimates; no timed serial run of the reference engine exists (the nominally serial H4 run of 4867.62 s may have used up to 15 workers).

The bridge-hash and full-run checks use the same 12-iteration `hmin0.0125` run (since 2026-10-09): the first compares its bridge hashes, the second its wall time and quality. The stored hashes describe the corrected cycle (captured at `0cfec0d` on 2026-12-08, [project status](../results/project_status.md#current-serial-bridge-hash-baseline)) and gate exact changes to it. An outcome-changing change is accepted by the numerical quality bands below, without hash equality to the stored bridges; a new `hmin0.0125` baseline may be captured after acceptance for later exact-change checks. The case runner takes `--iterations N` (the case file's cap is 20 for both gate runs), so a capture or comparison run that must match the ladder states `--iterations 12`. The loop may stop earlier on its convergence test.

Gate semantics by change kind:

- Exact changes (metric and diagnostic exactness, intersection early-out and geometry caching, array migration, `prange` scans, JIT array compaction, snapshot CSR rebuild): bridge hashes equal a baseline from the same cycle; the operator benchmark and full-run check are speed-only. The stored hashes were replaced on 2026-10-08 by a serial run at `5ac083d`, again on 2026-10-09 by a serial run after the split mesh-version fix, and on 2026-12-08 by a serial run of the corrected cycle at `0cfec0d` ([project status](../results/project_status.md#current-serial-bridge-hash-baseline)).
- Outcome-changing changes (collapse restructure, ABCD cycle order, swap taper): hashes are expected to differ and the gates are the quality bands below.
- X3 veto: during development, any change that dropped X3 below 71 % conforming or 0.25 mean Q was rejected.
- Bridges of the historical tapered engine depend on the iteration cap from the taper point onward; compare those bridges only between runs with the same cap.

## Gate bands by change

Bands are the acceptance criteria the changes were gated on.

| Change | Gate |
| --- | --- |
| Metric and diagnostic exactness | Bridge hashes equal; batched log bitwise equal to per-call on every node metric of `cube1241.vol` with `cross_1241_hmax0.125.sol` plus 500 synthetic tensors; `compute_element_qualities` statistics (min, max, mean, std, Marcum-Alauzet max and mean) within 1e-13 relative; operator benchmark `compute_element_qualities` at least 20×; full run at most 0.90× the reference wall time |
| Intersection early-out and geometry caching | Bridge hashes equal; operator benchmark collapse pass at least 2.0×, `project_to_curve` mean at most 20 ms (from 184 ms); full run at least 1.8×; at most 2 real evaluations of `compute_element_qualities` and of `compute_edge_lengths` per iteration (a call-count gate, so a missed `_mesh_version` bump fails loudly) |
| Collapse restructure | Duplicate-cell test agrees with the link condition on at least 5,000 harvested cavities (zero disagreements; harvested on the 1,241-node starting mesh, so it did not reach the face-sharing case of the live-face collapse rule, which is checked by `tests/operators/test_collapse_duplicate_face.py` and by a clean converter report on every final mesh); full run (`hmin0.0125`): conforming at least 86.0 %, mean Q at least 0.52, flat tets 0, Q below 0.001 none; study scale (`default`, serial): conforming at least 80.0 %, mean Q at least 0.39, flat 0, none below 0.001; X3 veto run (3 iterations, serial): no flat or negative-volume tets, node count within ±10 % of the archived value at the matching iteration; collapse sweeps per phase at most 6 (from 10 to 18); full run at least 6× |
| Array migration | Bridge hashes exactly equal to the previous engine (a representation change cannot move a float); full run not slower; peak RSS recorded (an increase signals a per-call conversion); `cleanDeadElements` rebuilds `ball_ptr`, `ball_idx`, `dead_mask` and every node-keyed array |
| Whole-loop JIT kernels | Each kernel against its scalar oracle on at least 10,000 random plus harvested inputs (booleans exact, floats within 1e-12 relative); `grep -rnE "fastmath *=" src/amac3d/` returns nothing; no `NumbaWarning` about object mode; operator benchmark intersection at least 10×; full run at least 12×; study scale (`default`, 12 iterations, `--workers 1`) at most 4 h |
| Parallel rebalance | Serial operator benchmark, bridge-hash check and full-run check hold; meshes at one worker and at the chosen worker count meet the same quality gates; no worker mutates a snapshot; study scale (`default`, 12 iterations) at most 2 h at the chosen worker count; smooth phase at least 3×; the best worker count at least 1.6× faster than 5 workers; peak RSS at most 10 GB on `default` |
| Swap taper (20 iterations, 3 workers) | `hmin0.0125`: conforming at least 87.5 %, mean Q at least 0.53, flat 0, mean Q range over iterations 13 to 20 below 0.015; `default`: conforming at least 81.5 %, mean Q at least 0.40, flat 0; wall time not above the untapered engine |
| `prange` candidate scans | Candidate sets identical to the serial scans on 5 meshes (`hmin0.0125` iterations 1 to 5), not just the same count; operator benchmark candidate scan at least 1.4× |
| JIT array compaction | `cleanDeadElements` output (coordinates, tets, all boundary dictionaries, CSR ball) bitwise identical on the `hmin0.0125`, `default` and archived S2 post-collapse meshes; `cleanDeadElements` phase at least 1.5× |
| Active-edge restriction (`hmin0.0125`, 20 iterations, serial) | Conforming within ±0.5 pp and mean Q within ±0.005 of the unrestricted run; flat 0; candidate scan touches at most 60 % of edges in iterations 10 to 20; after the iteration-start reset the active set contains every edge `compute_edge_lengths` marks non-conforming; parallel run waived because the serial run validates quality neutrality and parallel equivalence is covered by the exact-parallel-read tests |
| Aggregate (`hmin0.0125` and `default`, 20 iterations) | `hmin0.0125` serial: conforming at least 87.5 %, mean Q at least 0.53, flat 0, wall time at most 0.75× the earlier engine; `default`: conforming at least 81.5 %, mean Q at least 0.40, flat 0, wall time at most 0.65×; 100k-tet projection at most 10 h for 20 iterations; per-iteration cost at `default` scale at most 200 s (about 6 re-mesh calls per hour in a solver loop) |

Parallel equivalence (independent of the ladder): read-only parallel functions return the serial result exactly ( `tests/records/test_parallel_diagnostics.py`, `tests/drivers/test_parallel_scans.py`). Coloured interior smoothing is gated on quality against the serial pass: conforming fraction within 2 pp, mean Q at least serial mean Q − 0.05, zero flat tets (`tests/operators/test_parallel_smooth.py::TestColouredSmooth::test_colour_smooth_quality`).

## Quality comparison between engine states

Used by the engine re-validation (final engine against the archived reference-engine runs, all on `input/cube1241.vol`, 12 iterations), per case:

| Criterion | Band |
| --- | --- |
| Conforming edges | within ±3 percentage points |
| Mean Q | not lower by more than 0.05 |
| Flat tets | 0 in all five cases |
| Complexity | within ±10 % |
| X3 | must not get worse on conforming fraction, mean Q or the fraction of elements with Q below 0.001 |
| Aggregate wall time | at most 6 h for the five cases (reference 124.3 h) |

The comparison is made from the archived logs, not from summary tables. Inputs are checked for parity first: same `cube.geo`, same `cube1241.vol` as both previous and initial mesh, the per-case metric, the same iteration count. The convergence report's "Start" row is the end of iteration 1. When a gate fails, do not proceed to the study. Re-run `hmin0.0125` on the final engine (a pass shows the regression is case-dependent), run X3 next, and bisect only afterwards. The bisect set is the outcome-changing changes: removal of the `tet_colour` independent-set restriction, the single-pass collapse, the "no-worse" length clause, and the ABCD cycle order (the cycle reorder lies outside the first three). The exact changes cannot change quality.

For the engine re-validation, these six numerical rows were the acceptance gate on one committed engine state. The corrected cycle at `83f486b` passed them on 2026-11-03. Bridge hash equality with `bridge_hashes.all_bridge_hashes` is not an acceptance criterion for this outcome-changing cycle correction. Keep the old hashes as provenance; capture a new serial `hmin0.0125` baseline if a subsequent exact change needs a hash reference.

A final mesh is measured on its realised anisotropy (conforming fraction, short and long shares, realised complexity) and must have no flat tet; quality is recorded but is not a criterion (since 2026-11-30, [project status](../results/project_status.md#study-measures)). The X3 veto band above is a re-validation gate on engine changes and is unaffected.

## Tools

All tools run from the repository root after `source activate.sh` (which puts `.venv/bin/python` first as `python`).

### `tools/mesh_hash.py`

| Function | Input | Output |
| --- | --- | --- |
| `mesh_hash(grid)` | a live `Grid` | SHA-256 hex digest |
| `mesh_hash_msh(path)` | a Gmsh 2.2 ASCII `.msh` (the `$Nodes` and `$Elements` sections; only tet elements, type 4) | SHA-256 hex digest |

The digest covers the sorted tets (each tet's node indices sorted) and the node coordinates rounded to 12 significant digits, printed as `%.15e`. It ignores tet order, but node numbering enters the digest: `mesh_hash(grid)` skips dead nodes through `grid.dead_mask` without renumbering, so an uncompacted grid and the same grid after `cleanDeadElements` give different digests, and `mesh_hash(grid)` (0-based indices) never agrees with `mesh_hash_msh` (1-based file ids) for the same mesh. Compare digests from the same entry point and the same compaction state.

```bash
python -m tools.mesh_hash "cases/cross/output/hmin0.0125/bridge_11.msh"
```

Prints the digest to standard output.

### `tools/bridge_hash_check.py`

Hashes `bridge_0.msh` to `bridge_11.msh` of a run directory with `mesh_hash_msh` and compares them with `bridge_hashes.all_bridge_hashes`. It prints one line per bridge (`match`, `DIFFER` or `missing`, with the first 12 hex digits of both digests), any `bridge_<i>.msh` beyond the stored range as `extra`, and a summary that says whether the gate pair (`bridge_1`, `bridge_2`) matches. It writes nothing. Exit status: 0 when every stored bridge matches and there is no extra, 1 otherwise, 2 when the run directory or baseline file is missing. Options: `--run-dir` (default `cases/cross/output/hmin0.0125`) and `--baseline` (default `tools/baseline/accel_baseline.json`).

A bridge-hash check is a 12-iteration serial `hmin0.0125` run followed by the checker. The run
writes to its own directory, so the stored 20-iteration run
stays untouched:

```bash
export NUMBA_NUM_THREADS=4
python -m run cases/cross/input/configs/cross.toml hmin0.0125 --iterations 12 --threads 4 --output /tmp/amac-runs/hmin0.0125_bridge_check
python -m tools.bridge_hash_check --run-dir /tmp/amac-runs/hmin0.0125_bridge_check
```

To gate a working tree without touching its `cases/*/output/`, run the same check in a scratch
copy of the tree:

```bash
G=/tmp/amac_gate
rm -rf $G && mkdir -p $G && touch $G/stamp && rsync -a --exclude=/.venv/ --exclude=/output/ --exclude='/cases/*/output/' --exclude=/ESP129/ --exclude=/downloads/ --exclude=/.git/ --exclude=__pycache__/ ./ $G/cand/
(cd $G/cand && PYTHONPATH=$G/cand/src:$G/cand python -c "import amac3d, sys; sys.exit(not amac3d.__file__.startswith('$G/cand/src'))" && NUMBA_NUM_THREADS=4 PYTHONPATH=$G/cand/src:$G/cand python -m run cases/cross/input/configs/cross.toml hmin0.0125 --iterations 12 --threads 4 --output $G/hmin0.0125 > $G/hmin0.0125.log 2>&1)
python -m tools.bridge_hash_check --run-dir $G/hmin0.0125
test -z "$(find cases -path '*/output/*' -newer $G/stamp -print -quit)"
```

Pass: `bridge_hash_check` prints `12 match, 0 differ, 0 missing, 0 extra` and exits 0,
and nothing under the real `cases/*/output/` is newer than the stamp. The capture run of
2026-12-08 gives 12 of 12 matches. A 20-iteration H4 run of the development history (`edb5f1c`,
bridge-identical to `4e48843`) matches on `bridge_0` to `bridge_11` and lists
`bridge_12` to `bridge_19` as extra (exit 1): on the corrected cycle the
iteration cap changes no earlier bridge (checked 2026-12-08). The result of this check on the
0.2.0 release tree is in [project status](../results/project_status.md#measurement-on-this-release).

### `default` run check against a reference history

For a change that must not alter results at study scale, run `default` (20 iterations,
`--threads 4`) in the scratch copy above and compare its `adaptation_history.json`
with a reference `adaptation_history.json` of that run, every per-iteration record without
`wall_time_s`. The repository ships no `default` reference history; the development reference
was a run on engine `4e48843`. The thread count
does not change results (Principle 1), so the tracked run is an exact reference
while the engine matches `4e48843`.

```bash
(cd $G/cand && NUMBA_NUM_THREADS=4 PYTHONPATH=$G/cand/src:$G/cand python -m run cases/cross/input/configs/cross.toml default --threads 4 --output $G/default > $G/default.log 2>&1)
python -c "import json,sys;L=lambda p:[{k:v for k,v in r.items() if k!='wall_time_s'} for r in json.load(open(p))];sys.exit(L(sys.argv[1])!=L(sys.argv[2]))" "<reference-run>/adaptation_history.json" "$G/default/adaptation_history.json"
```

Pass: the records are equal (exit 0). If they differ, repeat `default` in a scratch
archive of the reference engine (`git archive <commit> | tar -x -C $G/ref`)
before concluding anything.

### `tools/bench.py` (operator benchmark)

Loads the grid, runs the six timings serially (one process) once each (the four mutating timings on deep copies, the two diagnostics on the loaded grid) and prints one line per timing.

```bash
mkdir -p /tmp/amac-runs
python -m tools.bench --output tools/baseline/operator_timings.json
python -m tools.bench --baseline tools/baseline/operator_timings.json --output /tmp/amac-runs/operator_timings_current.json
```

`--output`/`-o` writes `{"operator_timings": [ {name, time_s, workers, ...}, ... ]}`; `--baseline`/`-b` prints a table of baseline time, current time and ratio (baseline divided by current) per timing name. The baseline must hold `operator_timings` as a list of those records, as `tools/baseline/operator_timings.json` does; `accel_baseline.json` holds the string `PENDING` there and cannot be passed. Run it with `NUMBA_NUM_THREADS` pinned.

### `tools/populate_baseline.py` (bridge hashes, full run, `f`, `study_scale_ref`)

Reads a finished serial `hmin0.0125` run and rewrites the `bridge_hashes`, `full_run`, `f` and `study_scale_ref` fields of `accel_baseline.json`. It does not touch `engine_version`, `git_sha`, `environment`, `archived_reference` or `operator_timings`; after a capture, set the first three to the capture run's engine commit, date and interpreter by hand.

```bash
export NUMBA_NUM_THREADS=4
python -m run cases/cross/input/configs/cross.toml hmin0.0125 --iterations 12 --threads 4 --output /tmp/amac-runs/hmin0.0125_capture
python -m tools.populate_baseline --run-dir /tmp/amac-runs/hmin0.0125_capture
```

The 2026-12-08 capture was made this way in a scratch copy ([project status](../results/project_status.md#current-serial-bridge-hash-baseline)). The run writes only `bridge_0` to `bridge_11` into its own directory, so the stored 20-iteration run stays untouched. Inputs from `--run-dir` (default `cases/cross/output/hmin0.0125`): `bridge_1.msh`, `bridge_2.msh` (required), `bridge_0.msh` to `bridge_11.msh` (those that exist), `adaptation_history.json` (required; one entry per iteration) and `hmin0.0125.log` (the runner's `<ID>.log`; H4 runs of the development history keep `CrossScale_H4.log` and need the value entered by hand), from which it parses the line `Total adaptation loop wall time: <s> s` (it prompts for the value if the line is absent). It exits with status 1 when a required file is missing. Constants in the script: the archived H4 (`hmin0.0125`) wall time `4844.26` s and the archived S1 (`default`) wall time `19.56` h.

## Baseline files and their capture conditions

| File | Used by | Captured |
| --- | --- | --- |
| `tools/baseline/accel_baseline.json` | `tools/bridge_hash_check.py` (default `--baseline`), `tools/populate_baseline.py` (rewrites it) | 2026-12-08 on engine `0cfec0d`: `cases/cross` run `hmin0.0125`, 12 iterations, one process, `--threads 4` with `NUMBA_NUM_THREADS=4`, numba TBB layer; Python 3.14.4 (build of Aug 20 2026, GCC 15.2.0), numpy 2.4.6, scipy 1.18.0, numba 0.66.0, llvmlite 0.48.0; loop wall time 31.18 s |
| `tools/baseline/operator_timings.json` | `tools/bench.py --baseline` | six serial timings on `cube1241.vol` with `cross_1241_hmax0.125.sol`; last changed in development commit `fbd7e40` (2026-07-30); the file records no engine commit or environment, so its timings are unattributed and serve as a ratio reference only |

## `tools/baseline/accel_baseline.json`

The file is the authoritative serial baseline (since 2026-10-08). Its current values, their capture conditions and the superseded captures are in [project status](../results/project_status.md#current-serial-bridge-hash-baseline); this section gives the fields and how they are computed.

| Field | Meaning |
| --- | --- |
| `engine_version` | the engine commit and date of the capture run |
| `git_sha` | the full commit of the capture run |
| `environment` | interpreter and pins of the capturing environment |
| `archived_reference.run` | the archived reference run of `hmin0.0125` (as H4, 12 iterations, engine `9265255`): `wall_time_s`, `wall_time_h`, `workers`, `iterations`, `n_nodes`, `n_tets`, `conforming_pct`, `mean_Q`, `min_Q`, `Q_below_0001`, `flat_tets`. The `workers` value retains the logged count (5); the effective setting differs. Added in `fbd7e40`; `populate_baseline.py` does not write it |
| `archived_reference.bridge_hashes` | `mesh_hash_msh` of `bridge_0` to `bridge_11` of that archived run, at its logged worker count. These hashes are for reference only |
| `operator_timings` | `"PENDING"` followed by the capture command. The operator benchmark baseline is the separate file `tools/baseline/operator_timings.json` (added in commit `fbd7e40`, 2026-07-30; it holds unattributed timings, with no environment or engine fields). The field stays PENDING until an operator benchmark baseline is captured with its environment and engine state |
| `bridge_hashes` | `status` (`"captured"`), `case` (`cross/hmin0.0125`), `workers` (1), `bridge_1_hash`, `bridge_2_hash` (the gate pair), `all_bridge_hashes` (`bridge_0` to `bridge_11`) |
| `full_run` | `status`, `case` (`cross/hmin0.0125`), `workers` (1), `iterations` (12), `wall_time_s`, `wall_time_h`, `final_n_nodes`, `final_n_tets`, `final_conforming_pct`, `final_mean_Q`, `final_min_Q`, `final_flat_tets`, and `per_iteration` |
| `full_run.per_iteration[]` | One record per iteration: `iteration`, `n_nodes`, `n_tets`, `n_flat_tets`, `edge_length_stats` and `quality_stats` |
| `...edge_length_stats` | `count`, `min`, `max`, `mean`, `std`, `histogram` (10 bins from `[0.000, 0.250)` to `[5.000, inf)`), `fraction_short`, `fraction_conforming`, `fraction_long` |
| `...quality_stats` | `count`, `min`, `max`, `mean`, `std`, `histogram` (11 bins from `[0.00, 0.01)` to `[0.90, 1.00]`), `fraction_below_0001`, `fraction_above_05`, `marcum_alauzet_max`, `marcum_alauzet_mean` |
| `f` | serial `hmin0.0125` wall time divided by the archived reference wall time |
| `f_note` | the ratio written out |
| `study_scale_ref_h` | the constructed serial `default`-run reference for the study-scale check, in hours |
| `study_scale_ref_note` | the product written out |

How `f` and `study_scale_ref` are computed (`populate_baseline.py`): `f = full_run.wall_time_s / 4844.26` (stored rounded to four decimals); `study_scale_ref_h = 19.56 × f`, where 19.56 h is the archived S1 wall time. The idea is that `default` would scale from its archived time by the same factor as `hmin0.0125`, which gives a serial `default` gate reference without running it at the reference engine's speed.

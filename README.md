# amac-3d

amac-3d adapts 3D tetrahedral meshes to an anisotropic metric field. It splits, collapses,
swaps and smooths edges until edges have metric length near 1, and keeps boundary nodes on
their geometry: the planes and spheres of a `.geo` file or, with optional ESP/EGADS support, a
STEP model. Numba kernels compile the hot loops. The import package is `amac3d`.

## Install

On Linux x86-64 with CPython 3.14, from the repository root:

```bash
git clone https://github.com/Vivk06/amac-3d.git
cd amac-3d
bash setup.sh                 # .venv/ with the pinned dependency groups of pyproject.toml
bash setup.sh --egads         # optional: also ESP 1.29 (pyEGADS) for STEP geometry
source activate.sh            # in every new shell
bash verify.sh                # format, lint, layers, unit tests, case check
```

`source activate.sh` checks the venv interpreter and the TBB library that Numba's threading
layer needs, and changes nothing if a check fails.

## Quick start

```bash
python -m run cases/cross/input/configs/cross.toml default --check
python -m run cases/cross/input/configs/cross.toml default --threads 4 --output /tmp/amac-runs/cross_default
python -m run cases/cross/input/configs/cross.toml step --check    # STEP-backed run; adapting it needs --egads
```

A run writes `run.toml` (settings and provenance), its log, one bridge mesh per iteration,
`adaptation_history.json` and `adapted_<ID>.vtk`. The bundled cases are `cases/cross`
(`default`, `hmin0.0125`, `step`), `cases/cylinder` (`july2026`, `C1`–`C3`) and
`cases/adjoint` (`default`); the 0.1.0 examples map to runs of these
([guide §3.1](docs/amac_3d_guide.md#31-cases-of-the-010-release)).

## Documentation

| Document | Content |
| --- | --- |
| [Guide](docs/amac_3d_guide.md) | installation, examples, metrics, configuration, output, diagnostics, conversion, results, troubleshooting |
| [Architecture](docs/architecture.md) | modules, the `Grid` structure, kernels, tests |
| [Algorithm](docs/algorithm.md) | equations, operator gates, the adaptation cycle, analytic metrics, references |
| [API reference](docs/reference/api_reference.md) | signatures and CLI flags |
| [File formats](docs/reference/file_formats.md) | every input and output file, case files |
| [Gate methodology](docs/reference/gate_methodology.md) | comparing engine states, baselines |
| [Project status](docs/results/project_status.md) | recorded measurements and limits |

## Repository layout

| Path | Holds |
| --- | --- |
| `src/amac3d/` | the engine package, in layers: `base`, `numerics`, `topology`, `geometry`, `mesh`, `records`, `operators`, `drivers` |
| `run/` | the case runner, `python -m run <case-file> <ID>` |
| `cases/<case>/` | one case per folder: `input/configs/<case>.toml` and its geometry, mesh and metric files; run outputs go to `output/<ID>/` (not tracked) |
| `tools/` | metric generation, mesh conversion and reports, CAD fidelity, hashing, benchmarks and gate baselines |
| `tests/` | unit and integration tests by layer, fixtures and test-only inputs |

## Third-party material

Dependencies install as separate packages under their own licenses; optional ESP comes from
the ESP distribution and is not bundled. The bundled Netgen meshes are generated inputs. The
code follows published algorithms, including NASA refine and work by Loseille and Alauzet,
Loseille and Löhner, Knupp, Michal and Krakos, Marcum and Alauzet, and Vlachos et al. These
are references for the methods; no refine source code is bundled.

## License

LGPL-2.1-only. See [LICENSE](LICENSE).

"""
case.py — Loads, validates, resolves and records the cases of a TOML case file.

A case file holds a [case] table, an optional [defaults] table and one [runs.<ID>] table
per run. Paths inside a case file resolve against the case folder cases/<case>/, which holds
input/configs/<case>.toml; the default output is cases/<case>/output/<ID>/. ``resolve`` returns
the configuration dict that ``run.__main__.execute`` takes, plus the source of every
value. ``preflight`` holds the guards a run needs (inputs exist, no overwrite without force).
``check`` reads the inputs and starts no adaptation. ``record`` builds the content of
the run.toml file that a run writes before adaptation starts.
"""

from __future__ import annotations

import datetime
import functools
import hashlib
import inspect
import json
import math
import os
import platform
import re
import socket
import subprocess
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

ENGINE_KEYS = (
    "enable_swap",
    "bridge_format",
    "collapse_sweeps",
    "show_collapse_rejections",
    "show_split_rejections",
)
PATH_KEYS = ("geometry", "background_mesh", "start_mesh", "metric", "step")
SHARED_KEYS = (*PATH_KEYS, "iterations", *ENGINE_KEYS)
CASE_KEYS = (*SHARED_KEYS, "description", "metric_sha256", "recipe")
REQUIRED_KEYS = ("geometry", "background_mesh", "start_mesh", "metric", "iterations")
# Paths whose uncommitted changes set the run.toml `dirty` flag.
PROVENANCE_PATHS = ("src", "run", "tools", "cases")
# Python sources hashed into the run.toml `src_run_sha256`.
HASHED_SOURCES = ("src/amac3d", "run")

_SHA_RE = re.compile(r"[0-9a-f]{64}")
_BARE_KEY_RE = re.compile(r"[A-Za-z0-9_-]+")


class CaseError(Exception):
    """One or more problems in a case file; ``errors`` lists them."""

    def __init__(self, errors):
        self.errors = list(errors)
        super().__init__("\n".join(self.errors))


# ──────────────── Load and validate ───────────────────────────────


@functools.lru_cache(maxsize=1)
def _engine_defaults() -> dict:
    from amac3d.drivers.adapt import adapt

    params = inspect.signature(adapt).parameters
    return {k: params[k].default for k in ENGINE_KEYS}


def _is_int(v) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _check_shared(table: dict, where: str, errors: list, types: dict) -> None:
    for key in PATH_KEYS:
        if key in table and not (isinstance(table[key], str) and table[key]):
            errors.append(f"{where}.{key}: expected a non-empty string")
    if "iterations" in table and not (_is_int(table["iterations"]) and table["iterations"] >= 1):
        errors.append(f"{where}.iterations: expected an integer >= 1")
    for key in ENGINE_KEYS:
        if key in table:
            want = types[key]
            ok = _is_int(table[key]) if want is int else type(table[key]) is want
            if not ok:
                errors.append(f"{where}.{key}: expected {want.__name__}")


def _check_recipe(recipe, where: str, errors: list) -> None:
    if not isinstance(recipe, dict):
        errors.append(f"{where}: expected a table")
        return
    for key in recipe:
        if key not in ("family", "params"):
            errors.append(f"{where}.{key}: unknown key")
    if not (isinstance(recipe.get("family"), str) and recipe["family"]):
        errors.append(f"{where}.family: required, expected a non-empty string")
    params = recipe.get("params", {})
    if not isinstance(params, dict):
        errors.append(f"{where}.params: expected a table")
        return
    for key, value in params.items():
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            errors.append(f"{where}.params.{key}: expected an int or float")


def _validate(doc: dict, name: str) -> list:
    errors: list = []
    types = {k: type(v) for k, v in _engine_defaults().items()}
    for key in doc:
        if key not in ("case", "defaults", "runs"):
            errors.append(f"{name}: unknown top-level key '{key}'")

    case_tbl = doc.get("case")
    if not isinstance(case_tbl, dict):
        errors.append(f"{name}: [case] table is required")
    else:
        for key in case_tbl:
            if key not in ("name", "log_prefix", "description"):
                errors.append(f"{name} [case].{key}: unknown key")
        for key in ("name", "log_prefix"):
            if not (isinstance(case_tbl.get(key), str) and case_tbl[key]):
                errors.append(f"{name} [case].{key}: required, expected a non-empty string")
        if "description" in case_tbl and not isinstance(case_tbl["description"], str):
            errors.append(f"{name} [case].description: expected a string")

    defaults = doc.get("defaults", {})
    if not isinstance(defaults, dict):
        errors.append(f"{name}: [defaults] must be a table")
        defaults = {}
        doc = {**doc, "defaults": {}}
    else:
        for key in defaults:
            if key not in SHARED_KEYS:
                errors.append(f"{name} [defaults].{key}: unknown key")
        _check_shared(defaults, f"{name} [defaults]", errors, types)

    runs = doc.get("runs")
    if not isinstance(runs, dict) or not runs:
        errors.append(f"{name}: [runs.<ID>] tables are required")
        return errors

    for cid, run in runs.items():
        where = f"{name} [runs.{cid}]"
        if not isinstance(run, dict):
            errors.append(f"{where}: expected a table")
            continue
        for key in run:
            if key not in CASE_KEYS:
                errors.append(f"{where}.{key}: unknown key")
        _check_shared(run, where, errors, types)
        if not (isinstance(run.get("description"), str) and run["description"]):
            errors.append(f"{where}.description: required, expected a non-empty string")
        if "metric_sha256" in run and not (
            isinstance(run["metric_sha256"], str) and _SHA_RE.fullmatch(run["metric_sha256"])
        ):
            errors.append(f"{where}.metric_sha256: expected 64 lowercase hex characters")
        if "recipe" in run:
            _check_recipe(run["recipe"], f"{where}.recipe", errors)
        merged = {**defaults, **run}
        for key in REQUIRED_KEYS:
            if key not in merged:
                errors.append(f"{where}.{key}: required (set it in the run or in [defaults])")
    return errors


def load(case_file) -> dict:
    """Parse and validate the whole case file; return the parsed document."""
    path = Path(case_file)
    try:
        with open(path, "rb") as f:
            doc = tomllib.load(f)
    except FileNotFoundError:
        raise CaseError([f"{path}: case file not found"]) from None
    except (tomllib.TOMLDecodeError, OSError, UnicodeDecodeError) as exc:
        raise CaseError([f"{path}: cannot read case file: {exc}"]) from None
    errors = _validate(doc, str(path))
    if errors:
        raise CaseError(errors)
    return doc


# ──────────────── Resolve ─────────────────────────────────────────


def _abs(case_dir: Path, path: str) -> str:
    return str(case_dir / path)


def resolve(case_file, case_id, *, iterations=None, output=None, threads=None):
    """Return ``(cfg, sources)`` for one case; see the module docstring for the key meanings."""
    doc = load(case_file)
    case_path = Path(case_file).resolve()
    case_dir = case_path.parents[2]
    runs = doc["runs"]
    if case_id not in runs:
        raise CaseError(
            [f"{case_file}: unknown case '{case_id}'; valid IDs: {', '.join(sorted(runs))}"]
        )
    if iterations is not None and not (_is_int(iterations) and iterations >= 1):
        raise CaseError([f"--iterations: expected an integer >= 1, got {iterations!r}"])

    case_tbl, defaults, case = doc["case"], doc.get("defaults", {}), runs[case_id]
    engine_defaults = _engine_defaults()
    cfg: dict = {}
    sources: dict = {}

    def pick(key, default=None, default_source="runner"):
        if key in case:
            return case[key], "case"
        if key in defaults:
            return defaults[key], "defaults"
        return default, default_source

    cfg["case_id"], sources["case_id"] = case_id, "case"
    cfg["description"], sources["description"] = case["description"], "case"
    cfg["case_name"], sources["case_name"] = case_tbl["name"], "case"
    cfg["log_prefix"], sources["log_prefix"] = case_tbl["log_prefix"], "case"
    cfg["case_file"], sources["case_file"] = str(case_path), "cli"

    if output is not None:
        cfg["output_dir"], sources["output_dir"] = os.path.abspath(output), "cli"
    else:
        cfg["output_dir"] = str(case_dir / "output" / case_id)
        sources["output_dir"] = "runner"

    for key in PATH_KEYS:
        value, src = pick(key)
        cfg[key] = None if value is None else _abs(case_dir, value)
        sources[key] = src

    if iterations is not None:
        cfg["iterations"], sources["iterations"] = iterations, "cli"
    else:
        cfg["iterations"], sources["iterations"] = pick("iterations")

    cfg["threads"] = threads
    sources["threads"] = "cli" if threads is not None else "runner"

    cfg["engine"] = {}
    for key in ENGINE_KEYS:
        cfg["engine"][key], sources[f"engine.{key}"] = pick(key, engine_defaults[key], "engine")

    cfg["export_name"], sources["export_name"] = f"adapted_{case_id}", "runner"
    cfg["export_format"], sources["export_format"] = "vtk", "runner"
    for key in ("metric_sha256", "recipe"):
        cfg[key] = case.get(key)
        sources[key] = "case" if key in case else "runner"
    return cfg, sources


# ──────────────── Check ───────────────────────────────────────────


def _sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


@functools.lru_cache(maxsize=None)
def _mesh_nodes(path: str) -> int:
    from amac3d.mesh.mesh_io import import_mesh

    return len(import_mesh(path)["points"]) // 3


@functools.lru_cache(maxsize=None)
def _metric_nodes(path: str) -> int:
    from amac3d.mesh.mesh_io import import_metric

    return len(import_metric(path)) // 6


def preflight(cfg, force=False) -> list:
    """Return the messages that block a run: missing input files, and an existing output
    history without ``force``. An empty list means a run may start."""
    errors = [
        f"{key}: file not found: {cfg[key]}"
        for key in PATH_KEYS
        if cfg.get(key) is not None and not os.path.isfile(cfg[key])
    ]
    history = os.path.join(cfg["output_dir"], "adaptation_history.json")
    if os.path.exists(history) and not force:
        errors.append(f"{history} already exists. Use --force to overwrite.")
    return errors


def check(cfg, force=False):
    """Read-only check of one resolved case; returns ``(ok, lines)``."""
    lines: list = []
    ok = True

    def fail(msg):
        nonlocal ok
        ok = False
        lines.append(f"FAIL {msg}")

    for msg in preflight(cfg, force=True):
        fail(msg)
    present = {
        key: True for key in PATH_KEYS if cfg.get(key) is not None and os.path.isfile(cfg[key])
    }

    if present.get("background_mesh") and present.get("metric"):
        try:
            n_mesh, n_metric = _mesh_nodes(cfg["background_mesh"]), _metric_nodes(cfg["metric"])
            if n_mesh != n_metric:
                fail(f"metric has {n_metric} nodes, background mesh has {n_mesh}")
        except Exception as exc:
            fail(f"cannot read mesh or metric: {exc}")

    if present.get("metric") and cfg.get("metric_sha256"):
        got = _sha256(cfg["metric"])
        if got != cfg["metric_sha256"]:
            fail(f"metric sha256 {got} differs from the recorded {cfg['metric_sha256']}")

    history = os.path.join(cfg["output_dir"], "adaptation_history.json")
    if os.path.exists(history):
        tail = "--force will overwrite it" if force else "a run needs --force"
        lines.append(f"INFO output {cfg['output_dir']} holds adaptation_history.json; {tail}")
    else:
        lines.append(f"INFO output {cfg['output_dir']} has no adaptation_history.json")

    if present.get("step"):
        try:
            import pyEGADS  # noqa: F401
        except ImportError:
            lines.append("SKIP: STEP not loaded (pyEGADS not importable)")
        else:
            try:
                from amac3d.geometry.egads_adapter import EgadsModel

                EgadsModel(cfg["step"])
            except Exception as exc:
                fail(f"step: cannot load {cfg['step']}: {exc}")

    lines.append(f"{'OK' if ok else 'FAIL'} {cfg['case_file']} {cfg['case_id']}")
    return ok, lines


# ──────────────── TOML writer ─────────────────────────────────────


def _key(k: str) -> str:
    return k if _BARE_KEY_RE.fullmatch(k) else json.dumps(k, ensure_ascii=False)


def _scalar(v) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, int):
        return str(v)
    if isinstance(v, float):
        if math.isnan(v):
            return "nan"
        if math.isinf(v):
            return "inf" if v > 0 else "-inf"
        return repr(v)
    if isinstance(v, str):
        return json.dumps(v, ensure_ascii=False)
    if isinstance(v, (list, tuple)):
        return "[" + ", ".join(_scalar(x) for x in v) + "]"
    raise TypeError(f"cannot write {type(v).__name__} as TOML")


def dumps_toml(d: dict) -> str:
    """Minimal TOML writer for scalars, lists of scalars and nested tables; None is omitted."""
    out: list = []

    def emit(table: dict, path: tuple) -> None:
        items = [(k, v) for k, v in table.items() if v is not None]
        if path:
            out.append(f"[{'.'.join(_key(p) for p in path)}]")
        for k, v in items:
            if not isinstance(v, dict):
                out.append(f"{_key(k)} = {_scalar(v)}")
        for k, v in items:
            if isinstance(v, dict):
                if out:
                    out.append("")
                emit(v, (*path, k))

    emit(d, ())
    return "\n".join(out) + "\n"


# ──────────────── Record ──────────────────────────────────────────


def case_table(cfg: dict) -> dict:
    """The ``case`` content of run.toml: cfg without the thread count; None values are dropped."""
    return {k: v for k, v in cfg.items() if k != "threads" and v is not None}


def _run_text(cmd: list, **kw):
    try:
        res = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, check=True, **kw)
    except OSError, subprocess.SubprocessError:
        return None
    return res.stdout


def record(cfg, sources, argv) -> dict:
    """Content of run.toml: the resolved case, its sources, input hashes and run provenance."""
    import numba
    import numpy

    inputs = {"case_file": _sha256(cfg["case_file"])}
    for key in PATH_KEYS:
        if cfg.get(key) is not None:
            inputs[key] = _sha256(cfg[key])

    head = _run_text(["git", "rev-parse", "HEAD"])
    status = _run_text(["git", "status", "--porcelain", "--", *PROVENANCE_PATHS])
    digest = _run_text(
        [
            "bash",
            "-c",
            "find "
            + " ".join(HASHED_SOURCES)
            + " -name '*.py' | sort | xargs sha256sum | sha256sum",
        ]
    )
    return {
        "case": case_table(cfg),
        "sources": dict(sources),
        "inputs": inputs,
        "run": {
            "argv": [str(a) for a in argv],
            "git_head": head.strip() if head and head.strip() else "unknown",
            "dirty": True if status is None else bool(status.strip()),
            "src_run_sha256": digest.split()[0] if digest and digest.split() else "unknown",
            "threads": numba.get_num_threads(),
            "threading_layer": str(numba.config.THREADING_LAYER),
            "python": platform.python_version(),
            "numpy": numpy.__version__,
            "numba": numba.__version__,
            "host": socket.gethostname(),
            "start_utc": datetime.datetime.now(datetime.timezone.utc).strftime(
                "%Y-%m-%dT%H:%M:%SZ"
            ),
        },
    }


def write_run_toml(path, rec: dict) -> None:
    with open(path, "w", encoding="utf-8") as f:
        f.write(dumps_toml(rec))

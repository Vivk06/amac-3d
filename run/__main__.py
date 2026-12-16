"""
__main__.py — Runs one case from a TOML case file.

Usage: python -m run <case-file> <ID> [--threads N] [--iterations N] [--output DIR] [--force]
                                      [--check | --print-config]
"""

from __future__ import annotations

import argparse
import logging
import os
import sys

from run.case import (
    CaseError,
    case_table,
    check,
    dumps_toml,
    preflight,
    record,
    resolve,
    write_run_toml,
)


def parse_args(argv=None):
    p = argparse.ArgumentParser(prog="python -m run", description="Run one case of a case file.")
    p.add_argument(
        "case_file", help="TOML case file, for example cases/cross/input/configs/cross.toml"
    )
    p.add_argument("case_id", help="run ID inside the file, for example hmin0.0125")
    p.add_argument("--threads", type=int, default=None, help="Numba threads for prange kernels")
    p.add_argument("--iterations", type=int, default=None, help="Iteration cap")
    p.add_argument(
        "--output", default=None, help="Output directory (default: cases/<case>/output/<ID>)"
    )
    p.add_argument("--force", action="store_true", help="Overwrite existing results")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="Check the inputs; start no adaptation")
    mode.add_argument(
        "--print-config", action="store_true", help="Print the resolved case; start no adaptation"
    )
    return p.parse_args(argv)


# ──────────────── Execute ─────────────────────────────────────────


def execute(cfg: dict, force: bool = False, on_start=None) -> int:
    """Run one resolved case: guards, logging, mesh loading, adaptation, export.

    Keys of ``cfg`` (all required, paths absolute): case_id, description, log_prefix,
    output_dir, geometry, background_mesh, start_mesh, metric, step (path or None),
    iterations, threads (int or None), engine (keyword arguments of ``adapt``),
    export_name (file stem inside output_dir), export_format. Returns the exit code.
    """
    errors = preflight(cfg, force)
    if errors:
        for msg in errors:
            print(f"ERROR: {msg}", file=sys.stderr)
        return 1

    output_dir = cfg["output_dir"]
    os.makedirs(output_dir, exist_ok=True)

    case_id = cfg["case_id"]
    logger = logging.getLogger(f"{cfg['log_prefix']}_{case_id}")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    fmt = logging.Formatter("%(asctime)s %(message)s")
    fh = logging.FileHandler(os.path.join(output_dir, f"{case_id}.log"), mode="w")
    fh.setFormatter(fmt)
    logger.addHandler(fh)
    ch = logging.StreamHandler()
    ch.setFormatter(fmt)
    logger.addHandler(ch)
    logger.propagate = False

    class _Redirect:
        def __init__(self, logger_):
            self._logger = logger_

        def write(self, msg):
            if msg.strip():
                self._logger.info(msg.strip())

        def flush(self):
            pass

    sys.stdout = _Redirect(logger)
    sys.stderr = _Redirect(logger)

    import numba

    from amac3d.drivers.adapt import adapt
    from amac3d.mesh.grid import Grid
    from amac3d.mesh.mesh_io import export_mesh

    step = cfg["step"]
    threads = cfg["threads"]
    output_path = os.path.join(output_dir, cfg["export_name"])

    if threads is not None:
        numba.set_num_threads(min(threads, numba.config.NUMBA_NUM_THREADS))

    if on_start is not None:
        on_start()

    logger.info(f"────── RUN CONFIGURATION ({cfg['case_id']}: {cfg['description']}) ──────")
    logger.info(f"  Geometry:     {cfg['geometry']}")
    logger.info(f"  Prev Mesh:    {cfg['background_mesh']}")
    logger.info(f"  Init Mesh:    {cfg['start_mesh']}")
    logger.info(f"  Metric:       {cfg['metric']}")
    if step is not None:
        logger.info(f"  STEP:         {step}")
    logger.info(f"  Iterations:   {cfg['iterations']}")
    logger.info(f"  Swap:         {'ON' if cfg['engine']['enable_swap'] else 'OFF'}")
    logger.info(f"  Threads:      {numba.get_num_threads()}")
    logger.info(f"  Output:       {output_dir}")
    logger.info("────────────────────────────────────────")

    logger.info("Loading background mesh...")
    bg_mesh = Grid.from_mesh(
        cfg["geometry"], cfg["background_mesh"], metric_path=cfg["metric"], egads_path=step
    )
    logger.info("Background mesh loaded.")

    logger.info("Loading starting mesh...")
    start_mesh = Grid.from_mesh(
        cfg["geometry"], cfg["start_mesh"], metric_function=bg_mesh.metric, egads_path=step
    )
    logger.info("Starting mesh loaded.")

    logger.info("Running adaptation...")
    adapt(start_mesh, cfg["iterations"], output_dir=output_dir, **cfg["engine"])

    logger.info("Exporting final mesh...")
    export_mesh(start_mesh, output_path, cfg["export_format"])
    logger.info("Adaptation finished.")
    return 0


# ──────────────── Main ────────────────────────────────────────────


def main(argv=None) -> int:
    args = parse_args(argv)
    try:
        cfg, sources = resolve(
            args.case_file,
            args.case_id,
            iterations=args.iterations,
            output=args.output,
            threads=args.threads,
        )
    except CaseError as exc:
        for message in exc.errors:
            print(f"ERROR: {message}", file=sys.stderr)
        return 1

    if args.print_config:
        print(dumps_toml({"case": case_table(cfg), "sources": sources}), end="")
        return 0
    if args.check:
        ok, lines = check(cfg, force=args.force)
        print("\n".join(lines))
        return 0 if ok else 1

    return execute(
        cfg,
        force=args.force,
        on_start=lambda: write_run_toml(
            os.path.join(cfg["output_dir"], "run.toml"), record(cfg, sources, sys.argv)
        ),
    )


if __name__ == "__main__":
    sys.exit(main())

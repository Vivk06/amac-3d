# tests/fixtures.py
import os

from amac3d.mesh.grid import Grid

# This module owns every test input and stored-run path.
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CROSS_INPUT = os.path.join(ROOT, "cases", "cross", "input")
ADJOINT_INPUT = os.path.join(ROOT, "cases", "adjoint", "input")
CYLINDER_INPUT = os.path.join(ROOT, "cases", "cylinder", "input")
TEST_DATA = os.path.join(ROOT, "tests", "data")

GEO_PATH = os.path.join(CROSS_INPUT, "geom", "cube.geo")
CUBE_STEP = os.path.join(CROSS_INPUT, "geom", "cube.step")
CUBE_PATH = os.path.join(CROSS_INPUT, "mesh", "cube1241.vol")
NETGEN_PATH = os.path.join(ADJOINT_INPUT, "mesh", "netgen_prev.vol")
METRIC_PATH = os.path.join(ADJOINT_INPUT, "metric", "adj_metric_reorder.sol")
CROSS_METRIC = os.path.join(CROSS_INPUT, "metric", "cross_1241_s0.1.sol")
CYLINDER_METRIC = os.path.join(CYLINDER_INPUT, "metric", "testMetricCylinder_1241_0.03.sol")
CYL_S0239_METRIC = os.path.join(CYLINDER_INPUT, "metric", "cyl_1241_s0.0239.sol")
CYL_S0478_METRIC = os.path.join(CYLINDER_INPUT, "metric", "cyl_1241_s0.0478.sol")
CROSS_S02_METRIC = os.path.join(TEST_DATA, "cross_1241_s0.2.sol")
CROSS_HMAX0125_METRIC = os.path.join(TEST_DATA, "cross_1241_hmax0.125.sol")
CYLINDER_STEP = os.path.join(TEST_DATA, "cylinder.step")
SPHERE_STEP = os.path.join(TEST_DATA, "sphere.step")

ADJOINT_RUN = os.path.join(ROOT, "cases", "adjoint", "output", "default")
CYLINDER_RUN = os.path.join(ROOT, "cases", "cylinder", "output", "july2026")
CROSS_RUN = os.path.join(ROOT, "cases", "cross", "output", "default")

# Mutable, resolved at CALL time. tests/runner.py overrides these
# entries to point the whole suite at a different mesh. Do NOT use the
# module constants above as function defaults — Python binds defaults at
# definition time, so later overrides would silently have no effect.
ACTIVE_PATHS = {
    "mesh": CUBE_PATH,
    "geo": GEO_PATH,
    "metric": METRIC_PATH,
}


def set_active_paths(mesh=None, geo=None, metric=None, vol=None):
    """Point the whole suite at different input files. Called by tests/runner.py
    BEFORE any test module is loaded. Only non-None values override."""
    if mesh:
        ACTIVE_PATHS["mesh"] = mesh
    if geo:
        ACTIVE_PATHS["geo"] = geo
    if metric:
        ACTIVE_PATHS["metric"] = metric
    if vol:
        ACTIVE_PATHS["vol"] = vol  # optional; consumed by I/O tests


def load_test_mesh(mesh_path=None, geo_path=None, metric_path=None, vol_path=None) -> Grid:
    """Central fixture for all test modules. vol_path is optional; stored on grid for I/O tests.

    Arguments default to None and fall back to ACTIVE_PATHS at call time,
    so runner-supplied overrides are honoured even though test modules
    import this function long before the override happens.
    """
    mesh_path = mesh_path or ACTIVE_PATHS["mesh"]
    geo_path = geo_path or ACTIVE_PATHS["geo"]
    metric_path = metric_path or ACTIVE_PATHS["metric"]
    grid = Grid.from_mesh(geo_path, mesh_path, metric_path)
    grid._test_vol_path = vol_path or ACTIVE_PATHS.get("vol")  # annotation; not used by amac3d/
    return grid


# Suite names → dotted unittest names, resolved by unittest.TestLoader.loadTestsFromName
# (each entry names a band module or a class in one). The inline
# note on each key says what that group of tests actually verifies.
SUITE_MAP = {
    # Every test module in the suite — equivalent to `unittest discover tests`.
    "all": [
        "topology.test_active_edges",
        "base.test_adj",
        "numerics.test_annealed_gating",
        "operators.test_boundary_label_and_reprojection",
        "mesh.test_classification",
        "topology.test_cleaner",
        "operators.test_collapse_duplicate_face",
        "operators.test_collapse_rejections",
        "mesh.test_data_structures",
        "records.test_diagnostics",
        "operators.test_duplicate_cell_condition",
        "integration.test_egads_adaptation",
        "geometry.test_egads_projection",
        "geometry.test_egads_topo",
        "operators.test_element_validity",
        "integration.test_end_to_end",
        "operators.test_hanging_nodes",
        "geometry.test_intersection",
        "integration.test_io_pipeline",
        "numerics.test_kernels_equivalence",
        "records.test_mesh_diagnostics",
        "numerics.test_metric",
        "integration.test_metric_generator",
        "numerics.test_metric_logexp_equivalence",
        "records.test_parallel_diagnostics",
        "drivers.test_parallel_scans",
        "operators.test_parallel_smooth",
        "integration.test_ported_core",
        "numerics.test_quality",
        "numerics.test_quality_calibration",
        "operators.test_quality_enforcement",
        "operators.test_smooth_coloured",
        "integration.test_cases",
        "numerics.test_supplementary_quality",
        "integration.test_surface_tags",
        "integration.test_release_workflows",
        "integration.test_acceptance_runs",
        "operators.test_swap_volume",
    ],
    # Knupp element quality, signed volume, and Riemannian metric operations.
    "quality": [
        "numerics.test_quality",
        "operators.test_quality_enforcement",
        "numerics.test_metric",
    ],
    # Log-Euclidean interpolation, edge length, tet quality (metric.py only).
    "metric": ["numerics.test_metric"],
    # Packed-face O(1) adjacency construction (adjacency.py).
    "adj": ["base.test_adj"],
    # Flat/degenerate + inverted tet diagnostics (migrated from run/diagnose_flat.py).
    "flat_tets": ["records.test_diagnostics.TestFlatTetDiagnostic"],
    # Out-of-bounds boundary-node protrusions (migrated from run/diagnose_protrusions.py).
    "protrusions": ["records.test_diagnostics.TestProtrusionDiagnostic"],
    # Collapse/split element validity + link-condition + multi-sweep behaviour.
    "element": ["operators.test_element_validity"],
    # Twelve collapse-behaviour tests: 3 rejection-counter tests in
    # records.test_mesh_diagnostics and 9 collapse/split-loop tests in operators.test_element_validity.
    # These keys make them runnable as a targeted subset (the fast gate for any
    # future collapse-pass change).
    "mesh_diagnostics": ["records.test_mesh_diagnostics"],
    "collapse": [
        "operators.test_element_validity",
        "records.test_mesh_diagnostics",
        "operators.test_duplicate_cell_condition",
    ],
    # 6-level node classification + reclassify_node promote/demote (classification.py).
    "classification": ["mesh.test_classification"],
    # Full-pipeline acceptance on the already-adapted config meshes (end_to_end.py).
    "end_to_end": ["integration.test_end_to_end"],
    # .msh/.vtk/.vol round-trip, tag preservation, converter validation (mesh_io.py).
    "io": ["integration.test_io_pipeline"],
    # Zero hanging-node (T-junction) freedom after split + swap (split.py).
    "hanging": ["operators.test_hanging_nodes"],
    # Cavity-volume-conserving swap guard (swap.py).
    "swap": ["operators.test_swap_volume"],
    # Segment-triangle / point-in-tet / local self-intersection checks (intersection.py).
    "intersection": ["geometry.test_intersection"],
    # Multi-pass hygiene: duplicates, degenerates, non-manifold overlaps (cleanup.py).
    "cleaner": ["topology.test_cleaner"],
    # PN-Triangle Bézier projection + pliant-spring smoothing (projection.py, smooth.py).
    "ported": ["integration.test_ported_core"],
    # Both diagnostic classes together (flat tets + protrusions).
    "diagnostics": ["records.test_diagnostics"],
    # Grid field sizes, winding normalisation, dead-element cleanup (grid.py).
    "structures": ["mesh.test_data_structures"],
    # Parallel scans, parallel smoothing, coloured interior smoothing, and the diagnostics equivalence
    # tests.
    "parallel": [
        "records.test_parallel_diagnostics",
        "drivers.test_parallel_scans",
        "operators.test_parallel_smooth",
        "operators.test_smooth_coloured",
    ],
    # EGADS B-rep adapter: topology map, projection, adaptation (egads_adapter.py).
    "egads": [
        "geometry.test_egads_topo",
        "geometry.test_egads_projection",
        "integration.test_egads_adaptation",
    ],
    # Numba kernel and Log-Euclidean log/exp equivalence vs reference (kernels.py, metric.py).
    "kernels": ["numerics.test_kernels_equivalence", "numerics.test_metric_logexp_equivalence"],
    # Active-edge restriction cache (grid.py update_active_edges).
    "active_edges": ["topology.test_active_edges"],
}

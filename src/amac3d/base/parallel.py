"""Coloured-smoothing size threshold.

No operator dispatches to worker processes: split, collapse and the
diagnostics run serially, and ``smooth_pass`` runs its serial or coloured
thread path (``smooth.py``).  This module holds only:

* ``SMALL_MESH_NODES`` -- the interior-node count at or above which
  ``smooth_pass`` takes the coloured path; below it the serial pass runs.
  ``smooth_pass`` and the report diagnostics read it at call time, so
  assignments to the module attribute take effect.
"""

SMALL_MESH_NODES = 2000

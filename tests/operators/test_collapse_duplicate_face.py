"""Duplicate-face rejection in the collapse validity gate.

``duplicate_cell_jit`` rejects a collapse (pc -> po) when substituting po for
pc in a surviving tet of ball(pc) recreates a face of a live tet of ball(po)
outside the shell, even though no whole tet is duplicated.

Run:
    python -m unittest tests.operators.test_collapse_duplicate_face -v
"""

import unittest

import numpy as np

from amac3d.base.kernels import duplicate_cell_jit


def _gate(extra_po_tet, pc_tet=(0, 5, 2, 6)):
    """Shell tets 0..2 on edge (0, 1); tet 3 in ball(0); tet 4 in ball(1)."""
    tets = np.array(
        [
            (0, 1, 2, 3),
            (0, 1, 3, 4),
            (0, 1, 4, 2),
            pc_tet,
            extra_po_tet,
        ],
        dtype=np.int32,
    ).reshape(-1)
    ball_po = np.array([0, 1, 2, 4], dtype=np.int64)
    ball_pc = np.array([0, 1, 2, 3], dtype=np.int64)
    shell = np.array([0, 1, 2], dtype=np.int64)
    return duplicate_cell_jit(tets, ball_po, ball_pc, shell, 0, 1)


class TestDuplicateFace(unittest.TestCase):
    def test_duplicate_face_rejected(self):
        # Tet 3 becomes (1,5,2,6); its face {1,2,5} already lies in tet 4.
        # No whole tet is duplicated, so a cell-only test would admit it.
        self.assertFalse(_gate((1, 5, 2, 7)))

    def test_no_shared_face_admitted(self):
        self.assertTrue(_gate((1, 5, 8, 7)))

    def test_face_on_shell_tet_admitted(self):
        # Tet 3 = (0,2,3,6) shares face {0,2,3} with shell tet 0 = (0,1,2,3);
        # the outside tet (1,2,3,9) is that shell tet's neighbour across
        # {1,2,3}, so the face is shared by two tets after the collapse.
        self.assertTrue(_gate((1, 2, 3, 9), pc_tet=(0, 2, 3, 6)))


if __name__ == "__main__":
    unittest.main()

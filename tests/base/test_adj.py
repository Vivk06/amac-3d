"""
test_adj.py — Unit tests for face adjacency.

Tests:
    1. Bi-directionality: if adj[t1*4+f1] == t2 then some adj[t2*4+f2] == t1
    2. pack_face uniqueness for known face sets
    3. Boundary faces have adjacency -1
"""

from __future__ import annotations

import random
import unittest

from amac3d.base.adjacency import build_adjacency, pack_face, unpack_face


class TestPackFace(unittest.TestCase):
    """Test bitwise face packing."""

    def test_sorted_order(self):
        """pack_face should produce the same key regardless of input order."""
        k1 = pack_face(3, 7, 12)
        k2 = pack_face(12, 3, 7)
        k3 = pack_face(7, 12, 3)
        self.assertEqual(k1, k2)
        self.assertEqual(k2, k3)

    def test_uniqueness(self):
        """Distinct sorted triples should produce distinct keys."""
        faces = [(0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3), (10, 20, 30), (100, 200, 300)]
        keys = [pack_face(*f) for f in faces]
        self.assertEqual(
            len(keys), len(set(keys)), msg="pack_face produced duplicate keys for distinct faces"
        )

    def test_large_indices(self):
        """Indices up to 2^20 - 1 should pack correctly."""
        u, v, w = 0, 524287, 1048575  # 0, 2^19-1, 2^20-1
        key = pack_face(u, v, w)
        self.assertIsInstance(key, int)
        self.assertGreater(key, 0)

    def test_unpack_inverts_pack(self):
        """unpack_face(pack_face(a,b,c)) == tuple(sorted((a,b,c))) for random triples."""
        rng = random.Random(0)
        for _ in range(1000):
            a = rng.randint(0, 1048575)
            b = rng.randint(0, 1048575)
            c = rng.randint(0, 1048575)
            self.assertEqual(unpack_face(pack_face(a, b, c)), tuple(sorted((a, b, c))))


class TestBuildAdjacency(unittest.TestCase):
    """Test adjacency construction on known meshes."""

    def _two_tet_mesh(self):
        """
        Two tets sharing one face:
            tet0 = (0, 1, 2, 3)
            tet1 = (0, 1, 2, 4)
        Shared face: (0, 1, 2)
        """
        return [0, 1, 2, 3, 0, 1, 2, 4]

    def test_bidirectionality(self):
        """If adj[t1*4+f1] == t2, then some adj[t2*4+f2] == t1."""
        tets = self._two_tet_mesh()
        adj = build_adjacency(tets, 5)

        n_tets = len(tets) // 4
        for t1 in range(n_tets):
            for f1 in range(4):
                t2 = adj[t1 * 4 + f1]
                if t2 == -1:
                    continue
                # t2 must point back to t1 on some face
                found_back = False
                for f2 in range(4):
                    if adj[t2 * 4 + f2] == t1:
                        found_back = True
                        break
                self.assertTrue(
                    found_back,
                    msg=f"Adj not bidirectional: tet {t1} face {f1} → tet {t2}, "
                    f"but tet {t2} does not point back",
                )

    def test_boundary_faces(self):
        """Non-shared faces should have adjacency -1."""
        tets = self._two_tet_mesh()
        adj = build_adjacency(tets, 5)

        # Count boundary faces (adj == -1)
        boundary_count = sum(1 for a in adj if a == -1)
        # Two tets have 8 total face slots; 1 shared face → 2 internal slots
        # So 8 - 2 = 6 boundary face slots
        self.assertEqual(
            boundary_count, 6, msg=f"Expected 6 boundary face slots, got {boundary_count}"
        )

    def test_shared_face_detected(self):
        """The shared face (0,1,2) should be linked between tet0 and tet1."""
        tets = self._two_tet_mesh()
        adj = build_adjacency(tets, 5)

        # Face (0,1,2) is face 3 of tet0 (opposite vertex 3)
        # and face 3 of tet1 (opposite vertex 4)
        self.assertEqual(adj[0 * 4 + 3], 1, msg="tet0 face 3 should be adjacent to tet1")
        self.assertEqual(adj[1 * 4 + 3], 0, msg="tet1 face 3 should be adjacent to tet0")

    def test_single_tet(self):
        """A single tet has all boundary faces."""
        tets = [0, 1, 2, 3]
        adj = build_adjacency(tets, 4)
        self.assertEqual(adj, [-1, -1, -1, -1])


class TestAdjacencyLarger(unittest.TestCase):
    """Test adjacency on a slightly larger mesh."""

    def test_three_tet_chain(self):
        """Three tets sharing faces in a chain."""
        # tet0 = (0,1,2,3), tet1 = (0,1,2,4), tet2 = (0,1,4,5)
        tets = [0, 1, 2, 3, 0, 1, 2, 4, 0, 1, 4, 5]
        adj = build_adjacency(tets, 6)

        # Check bidirectionality for all
        n_tets = len(tets) // 4
        for t1 in range(n_tets):
            for f1 in range(4):
                t2 = adj[t1 * 4 + f1]
                if t2 == -1:
                    continue
                found = any(adj[t2 * 4 + f2] == t1 for f2 in range(4))
                self.assertTrue(found, msg=f"Bidirectionality violated: {t1}→{t2}")


if __name__ == "__main__":
    unittest.main()

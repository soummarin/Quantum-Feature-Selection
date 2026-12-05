import sys, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from src.qubo_model import (build_feature_selection_qubo, energy_direct, to_ising, ising_energy, x_to_z,
                            bits_from_index, index_from_bits, bitstring_label, parse_bitstring,
                            sufficient_lambda, min_lambda_scan, selected_features)


def random_problem(n=6, seed=0):
    rng = np.random.default_rng(seed)
    r = rng.random(n)
    A = rng.random((n, n))
    C = (A + A.T) / 2
    np.fill_diagonal(C, 0)
    return r, C


class TestQUBO(unittest.TestCase):
    def setUp(self):
        self.r, self.C = random_problem()
        self.k, self.a, self.b, self.lam = 3, 1.0, 0.5, 2.0
        self.q = build_feature_selection_qubo(self.r, self.C, self.k, self.a, self.b, self.lam)

    def test_matrix_symmetric_and_valid(self):
        self.assertTrue(self.q.is_valid())
        self.assertEqual(self.q.Q.shape, (6, 6))

    def test_matrix_entries(self):
        i, j = 1, 4
        self.assertAlmostEqual(self.q.Q[i, j], (self.b * self.C[i, j] + 2 * self.lam) / 2)
        self.assertAlmostEqual(self.q.Q[i, i], -self.a * self.r[i] + self.lam * (1 - 2 * self.k))
        self.assertAlmostEqual(self.q.offset, self.lam * self.k ** 2)

    def test_objective_matches_independent_evaluator_for_all_bitstrings(self):
        X = self.q.all_bitstrings()
        for s in range(2 ** 6):
            self.assertAlmostEqual(self.q.energy(X[s]),
                                   energy_direct(X[s], self.r, self.C, self.k, self.a, self.b, self.lam), places=10)

    def test_all_energies_vectorised_matches_energy(self):
        E = self.q.all_energies()
        X = self.q.all_bitstrings()
        for s in (0, 5, 33, 63):
            self.assertAlmostEqual(E[s], self.q.energy(X[s]), places=10)

    def test_bitstring_roundtrip_and_endianness(self):
        for idx in range(64):
            x = bits_from_index(idx, 6)
            self.assertEqual(index_from_bits(x), idx)
            self.assertTrue(np.array_equal(parse_bitstring(bitstring_label(x)), x))
        # index 1 -> qubit 0 set -> label '000001' (qubit 0 is rightmost)
        self.assertEqual(bitstring_label(bits_from_index(1, 6)), "000001")

    def test_decoding_to_feature_names(self):
        names = list("abcdef")
        self.assertEqual(selected_features(parse_bitstring("000101"), names), ["a", "c"])

    def test_ising_equivalence_all_bitstrings(self):
        h, J, c = to_ising(self.q)
        X = self.q.all_bitstrings()
        for s in range(64):
            self.assertAlmostEqual(self.q.energy(X[s]), ising_energy(h, J, c, x_to_z(X[s])), places=10)

    def test_brute_force_is_global_minimum(self):
        bf = self.q.brute_force()
        self.assertAlmostEqual(bf["energy"], bf["energies"].min())
        self.assertAlmostEqual(self.q.energy(bf["x"]), bf["energy"])

    def test_sufficient_lambda_enforces_cardinality(self):
        for seed in range(15):
            r, C = random_problem(7, seed)
            lam = 1.001 * sufficient_lambda(r, C, 1.0, 0.5)
            for k in (2, 3, 5):
                q = build_feature_selection_qubo(r, C, k, 1.0, 0.5, lam)
                self.assertEqual(int(q.brute_force()["x"].sum()), k)

    def test_zero_penalty_does_not_enforce_cardinality(self):
        self.assertTrue(min_lambda_scan(self.r, self.C, self.k, self.a, self.b) is not None)
        q0 = build_feature_selection_qubo(self.r, self.C, self.k, self.a, 0.0, 0.0)
        self.assertEqual(int(q0.brute_force()["x"].sum()), 6)  # all relevances > 0 -> select all


if __name__ == "__main__":
    unittest.main()

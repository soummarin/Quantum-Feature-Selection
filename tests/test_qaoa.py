import sys, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from src.qubo_model import build_feature_selection_qubo, to_ising
from src.qaoa_optimizer import (build_qaoa_gates, run_gates, qaoa_probs, diagonal_qaoa_probs, ising_scale,
                                noisy_qaoa_probs, depolarize, apply_readout_error, run_qaoa, run_qaoa_multistart)
from src.qiskit_backend import qiskit_available, qiskit_probs
from tests.test_qubo import random_problem


def setup_problem(n=6, k=3, seed=0):
    r, C = random_problem(n, seed)
    q = build_feature_selection_qubo(r, C, k, 1.0, 0.5, 1.5)
    h, J, _ = to_ising(q)
    s = ising_scale(h, J)
    return q, h / s, {a: b / s for a, b in J.items()}


class TestCircuit(unittest.TestCase):
    def test_gate_list_structure(self):
        q, h, J = setup_problem()
        p = 2
        g = build_qaoa_gates(q.n, h, J, [0.3, 0.4], [0.1, 0.2])
        names = [x[0] for x in g]
        self.assertEqual(names[:q.n], ["H"] * q.n)                    # uniform superposition first
        self.assertEqual(names.count("RZZ"), p * q.n * (q.n - 1) // 2)  # one RZZ per pair per layer
        self.assertEqual(names.count("RX"), p * q.n)                    # mixer on every qubit per layer
        self.assertEqual(names.count("H"), q.n)

    def test_state_normalised(self):
        q, h, J = setup_problem()
        st = run_gates(build_qaoa_gates(q.n, h, J, [0.7, 0.2], [0.3, 0.5]), q.n)
        self.assertAlmostEqual(float(np.vdot(st, st).real), 1.0, places=12)

    def test_zero_angles_give_uniform_distribution(self):
        q, h, J = setup_problem()
        pr = qaoa_probs(np.zeros(4), q.n, h, J, 2)
        np.testing.assert_allclose(pr, np.full(2 ** q.n, 1 / 2 ** q.n), atol=1e-12)

    def test_gate_level_equals_diagonal_operator(self):
        q, h, J = setup_problem()
        pr = np.random.default_rng(3).uniform(0, 1.5, 6)
        np.testing.assert_allclose(qaoa_probs(pr, q.n, h, J, 3), diagonal_qaoa_probs(pr, q.n, h, J, 3), atol=1e-12)

    def test_known_p1_single_qubit_case(self):
        # n=1, H_C = z (h=1), p=1: |+> -> RZ phases only, then RX(2b): P(1) = (1 - cos(2g)... ) check numerically
        h, J = np.array([1.0]), {}
        g, b = 0.4, 0.3
        pr = qaoa_probs(np.array([g, b]), 1, h, J, 1)
        # analytic: <Z> after mixer rotation exp(-i b X): state (|+> with phase) -> P(1)=1/2 - 1/2 * sin(2g)*sin(2b)... derived below
        psi = np.array([1, 1]) / np.sqrt(2) * np.exp(-1j * g * np.array([1, -1]))
        Rx = np.cos(b) * np.eye(2) - 1j * np.sin(b) * np.array([[0, 1], [1, 0]])
        ref = np.abs(Rx @ psi) ** 2
        np.testing.assert_allclose(pr, ref, atol=1e-12)

    def test_qaoa_run_reports_consistent_quantities(self):
        q, _, _ = setup_problem()
        res = run_qaoa(q, p=2, optimizer="COBYLA", seed=1, maxiter=120)
        self.assertAlmostEqual(res["probs"].sum(), 1.0, places=9)
        self.assertGreaterEqual(res["expectation"], res["exact_energy"] - 1e-9)
        self.assertTrue(0 <= res["approx_ratio"] <= 1)
        self.assertEqual(int(res["counts"].sum()), 1024)
        self.assertAlmostEqual(q.energy(res["best_x"]), res["best_energy"])
        # optimisation must actually improve over the uniform superposition
        self.assertLess(res["expectation"], res["history_exact"][0] + 1e-9)

    def test_qaoa_beats_uniform_random_guessing(self):
        q, _, _ = setup_problem()
        E = q.all_energies()
        res = run_qaoa_multistart(q, n_restarts=3, p=3, optimizer="COBYLA", seed=0, maxiter=200)
        self.assertLess(res["expectation"], E.mean())

    def test_seed_reproducibility(self):
        q, _, _ = setup_problem()
        a = run_qaoa(q, p=1, seed=7, maxiter=60)
        b = run_qaoa(q, p=1, seed=7, maxiter=60)
        np.testing.assert_allclose(a["params"], b["params"])
        self.assertEqual(a["best_index"], b["best_index"])

    def test_all_optimizers_run(self):
        q, _, _ = setup_problem(n=5, k=2)
        for opt in ("COBYLA", "Nelder-Mead", "Powell", "SPSA"):
            r = run_qaoa(q, p=1, optimizer=opt, seed=0, maxiter=40)
            self.assertTrue(np.isfinite(r["expectation"]))

    def test_shot_based_objective(self):
        q, _, _ = setup_problem()
        r = run_qaoa(q, p=1, shots=128, seed=0, maxiter=40)
        self.assertEqual(r["shots"], 128)
        self.assertTrue(np.isfinite(r["final_objective"]))


class TestNoise(unittest.TestCase):
    def test_zero_noise_equals_ideal(self):
        q, h, J = setup_problem(n=4, k=2)
        pr = np.array([0.4, 0.2, 0.3, 0.1])
        np.testing.assert_allclose(noisy_qaoa_probs(pr, 4, h, J, 2, noise=0.0), qaoa_probs(pr, 4, h, J, 2), atol=1e-12)

    def test_noise_preserves_normalisation_and_flattens(self):
        q, h, J = setup_problem(n=4, k=2)
        pr = np.array([0.4, 0.2, 0.3, 0.1])
        ideal = qaoa_probs(pr, 4, h, J, 2)
        noisy = noisy_qaoa_probs(pr, 4, h, J, 2, noise=0.05)
        self.assertAlmostEqual(noisy.sum(), 1.0, places=9)
        self.assertLess(np.abs(noisy - 1 / 16).sum(), np.abs(ideal - 1 / 16).sum())  # closer to uniform

    def test_depolarize_matches_explicit_pauli_kraus(self):
        I2, X = np.eye(2), np.array([[0, 1], [1, 0]])
        Y, Z = np.array([[0, -1j], [1j, 0]]), np.diag([1.0, -1.0])

        def op(P, q, n=3):  # little-endian: qubit q is bit q
            mats = [I2] * n
            mats[n - 1 - q] = P
            M = mats[0]
            for m in mats[1:]:
                M = np.kron(M, m)
            return M
        rng = np.random.default_rng(0)
        A = rng.normal(size=(8, 8)) + 1j * rng.normal(size=(8, 8))
        rho = A @ A.conj().T
        rho /= np.trace(rho)
        for p in (0.05, 0.3, 0.75):
            ref = (1 - p) * rho + p / 3 * sum(op(P, 1) @ rho @ op(P, 1).conj().T for P in (X, Y, Z))
            np.testing.assert_allclose(depolarize(rho, 1, 3, p), ref, atol=1e-12)

    def test_full_depolarization_makes_qubit_maximally_mixed(self):
        rho = np.zeros((8, 8), dtype=complex)
        rho[0, 0] = 1
        out = depolarize(rho, 1, 3, 0.75)
        self.assertAlmostEqual(np.trace(out).real, 1.0)
        self.assertAlmostEqual(out[0, 0].real, 0.5)   # |000>
        self.assertAlmostEqual(out[2, 2].real, 0.5)   # |010> (qubit 1 flipped)

    def test_readout_error_preserves_probability(self):
        p = np.random.default_rng(0).dirichlet(np.ones(16))
        self.assertAlmostEqual(apply_readout_error(p, 4, 0.1).sum(), 1.0)


@unittest.skipUnless(qiskit_available(), "Qiskit not installed - cross-check skipped (NOT validated)")
class TestQiskitCrossCheck(unittest.TestCase):
    def test_qiskit_crosscheck(self):
        q, h, J = setup_problem()
        gam, bet = [0.3, 0.5], [0.2, 0.4]
        ref = qaoa_probs(np.array(gam + bet), q.n, h, J, 2)
        np.testing.assert_allclose(qiskit_probs(q.n, h, J, gam, bet), ref, atol=1e-9)


if __name__ == "__main__":
    unittest.main()

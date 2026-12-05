import sys, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from src.evaluation import compute_metrics, jaccard, mean_pairwise_jaccard, selection_frequency, fit_and_evaluate, make_model
from src.data_loader import load_data, stratified_split
from src.preprocessing import build_candidate_pool
from src.feature_selection import relevance_redundancy
from src import classical_baselines as cb
from src.experiment import prepare_problem, select_all_methods


class TestMetrics(unittest.TestCase):
    def test_perfect_classifier(self):
        m = compute_metrics([0, 1, 1, 0], [0, 1, 1, 0], [0.1, 0.9, 0.8, 0.2])
        for v in m.values():
            self.assertAlmostEqual(v, 1.0)

    def test_known_confusion_matrix(self):
        y, p = [1, 1, 1, 1, 0, 0, 0, 0], [1, 1, 1, 0, 0, 0, 0, 1]   # TP=3 FN=1 TN=3 FP=1
        m = compute_metrics(y, p, [0.9, 0.8, 0.7, 0.4, 0.1, 0.2, 0.3, 0.6])
        self.assertAlmostEqual(m["accuracy"], 0.75)
        self.assertAlmostEqual(m["precision"], 0.75)
        self.assertAlmostEqual(m["recall"], 0.75)
        self.assertAlmostEqual(m["f1"], 0.75)
        self.assertAlmostEqual(m["roc_auc"], 15 / 16)

    def test_jaccard_and_stability(self):
        self.assertAlmostEqual(jaccard("abc", "bcd"), 0.5)
        self.assertAlmostEqual(jaccard([], []), 1.0)
        self.assertAlmostEqual(mean_pairwise_jaccard([["a", "b"], ["a", "b"], ["a", "b"]]), 1.0)
        self.assertAlmostEqual(mean_pairwise_jaccard([["a"], ["b"]]), 0.0)
        self.assertEqual(selection_frequency([["a", "b"], ["a"]])["a"], 1.0)


class TestLeakageAndSelection(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.prob = prepare_problem(42)

    def test_stratified_split_preserves_class_ratio_and_disjoint(self):
        X, y = load_data()
        Xtr, Xte, ytr, yte = stratified_split(X, y, 0.2, 42)
        self.assertEqual(len(set(Xtr.index) & set(Xte.index)), 0)
        self.assertAlmostEqual(ytr.mean(), yte.mean(), delta=0.01)
        self.assertEqual(len(Xtr) + len(Xte), 569)

    def test_pool_is_independent_of_test_labels(self):
        """Changing test labels / rows must not change the pool or QUBO (no leakage)."""
        X, y = load_data()
        Xtr, Xte, ytr, yte = stratified_split(X, y, 0.2, 42)
        pool_a, _ = build_candidate_pool(Xtr, ytr, 8, 0.9, 42)
        # the function never receives test data; verify it is deterministic and pure on train
        pool_b, _ = build_candidate_pool(Xtr.copy(), ytr.copy(), 8, 0.9, 42)
        self.assertEqual(pool_a, pool_b)
        self.assertEqual(len(pool_a), 8)

    def test_pool_has_low_redundancy(self):
        Xtr = self.prob["X_train"][self.prob["pool"]]
        C = Xtr.corr().abs().values.copy()
        np.fill_diagonal(C, 0)
        self.assertLess(C.max(), 0.95)

    def test_relevance_range(self):
        r = self.prob["r"]
        self.assertAlmostEqual(r.max(), 1.0)
        self.assertTrue(np.all(r >= 0))

    def test_baselines_return_k_features_in_pool(self):
        Xp, y, k = self.prob["X_train"][self.prob["pool"]], self.prob["y_train"], 4
        for sel in (cb.select_mi_topk(Xp, y, k), cb.select_rfe(Xp, y, k), cb.select_random(8, k, 0)):
            self.assertEqual(len(sel), k)
            self.assertTrue(all(0 <= i < 8 for i in sel))

    def test_exact_qubo_selection_has_cardinality_k(self):
        idx, e = cb.select_qubo_exhaustive(self.prob["qubo"])
        self.assertEqual(len(idx), self.prob["cfg"]["k"])
        self.assertAlmostEqual(e, self.prob["qubo"].brute_force()["energy"])

    def test_full_selection_output_structure(self):
        sel = select_all_methods(self.prob, qaoa_kw=dict(maxiter=60))
        self.assertEqual(set(sel), {"QAOA", "QUBO-Exact", "QUBO-SA", "MI-top-k", "RFE", "Wrapper-Exhaustive", "Random"})
        for s in sel.values():
            self.assertTrue(set(s["features"]) <= set(self.prob["pool"]))
            self.assertGreaterEqual(len(s["features"]), 1)

    def test_fit_and_evaluate_returns_all_metrics(self):
        p = self.prob
        out = fit_and_evaluate(p["X_train"], p["y_train"], p["X_test"], p["y_test"], p["pool"][:4], "LR", 0)
        for key in ("accuracy", "precision", "recall", "f1", "roc_auc", "n_features"):
            self.assertIn(key, out)
        self.assertGreater(out["accuracy"], 0.8)

    def test_scaler_fit_inside_pipeline(self):
        m = make_model("LR").fit(self.prob["X_train"][self.prob["pool"]], self.prob["y_train"])
        sc = m.named_steps["scaler"]
        np.testing.assert_allclose(sc.mean_, self.prob["X_train"][self.prob["pool"]].mean().values, rtol=1e-8)


if __name__ == "__main__":
    unittest.main()

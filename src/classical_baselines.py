"""Classical feature-selection baselines, all operating on the SAME candidate pool.

All functions return pool-local column indices (sorted tuple) and use training data only.
"""
import itertools
import time
import numpy as np
from sklearn.feature_selection import RFE, mutual_info_classif
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from .evaluation import cv_auc


def select_mi_topk(Xp, y, k, seed=0):
    Xs = StandardScaler().fit_transform(Xp.values)
    mi = mutual_info_classif(Xs, y.values, n_neighbors=3, random_state=seed)
    return tuple(sorted(np.argsort(-mi)[:k].tolist()))


def select_rfe(Xp, y, k, seed=0):
    Xs = StandardScaler().fit_transform(Xp.values)
    sel = RFE(LogisticRegression(max_iter=2000, random_state=seed), n_features_to_select=k).fit(Xs, y.values)
    return tuple(int(i) for i in np.flatnonzero(sel.support_))


def select_wrapper_exhaustive(Xp, y, k, seed=0, model="LR"):
    """Exhaustive wrapper search: best C(n,k) subset by 5-fold CV ROC-AUC (training data)."""
    cols = list(Xp.columns)
    best, best_s, n_eval = None, -np.inf, 0
    for combo in itertools.combinations(range(len(cols)), k):
        s = cv_auc(Xp, y, [cols[i] for i in combo], model, seed)
        n_eval += 1
        if s > best_s + 1e-12:
            best, best_s = combo, s
    return tuple(best), best_s, n_eval


def select_qubo_exhaustive(qubo):
    bf = qubo.brute_force()
    return tuple(int(i) for i in np.flatnonzero(bf["x"])), bf["energy"]


def select_qubo_sa(qubo, seed=0, n_steps=8000, t0=3.0, t1=0.1):
    """Single-bit-flip simulated annealing on the QUBO energy (classical heuristic).

    Schedule (8000 steps, T 3.0 -> 0.1, geometric) was tuned on training-side QUBO energies of
    splits 0-4 only (20/20 exact-optimum hits); a colder schedule gets trapped because a
    single flip leaves the cardinality-k manifold at a cost of about lam.
    """
    rng = np.random.default_rng(seed)
    n = qubo.n
    x = rng.integers(0, 2, n)
    e = qubo.energy(x)
    best_x, best_e = x.copy(), e
    for t in range(n_steps):
        T = t0 * (t1 / t0) ** (t / max(1, n_steps - 1))
        i = rng.integers(n)
        y = x.copy()
        y[i] ^= 1
        ey = qubo.energy(y)
        if ey <= e or rng.random() < np.exp(-(ey - e) / T):
            x, e = y, ey
            if e < best_e and x.sum() >= 1:
                best_x, best_e = x.copy(), e
    return tuple(int(i) for i in np.flatnonzero(best_x)), best_e


def select_random(n, k, seed=0):
    rng = np.random.default_rng(seed)
    return tuple(sorted(rng.choice(n, size=k, replace=False).tolist()))


def timed(fn, *a, **kw):
    t = time.perf_counter()
    out = fn(*a, **kw)
    return out, time.perf_counter() - t

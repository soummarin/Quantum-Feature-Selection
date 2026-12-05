"""End-to-end experiment for ONE train/test split. Shared by notebooks 03-05."""
import numpy as np
import pandas as pd
from .data_loader import load_data, stratified_split
from .preprocessing import build_candidate_pool
from .feature_selection import relevance_redundancy
from .qubo_model import build_feature_selection_qubo, sufficient_lambda
from .qaoa_optimizer import run_qaoa_multistart
from . import classical_baselines as cb
from .evaluation import MODEL_NAMES, fit_and_evaluate, cv_auc

DEFAULT_CFG = dict(n_pool=8, k=4, corr_thr=0.9, alpha=1.0, beta=0.5, lam_margin=1.1,
                   p=3, optimizer="COBYLA", shots=1024, maxiter=300, restarts=5,
                   test_size=0.2)


def prepare_problem(seed, cfg=None):
    """Split, build the candidate pool and the QUBO - from TRAINING data only."""
    cfg = {**DEFAULT_CFG, **(cfg or {})}
    X, y = load_data()
    Xtr, Xte, ytr, yte = stratified_split(X, y, cfg["test_size"], seed)
    pool, info = build_candidate_pool(Xtr, ytr, cfg["n_pool"], cfg["corr_thr"], seed)
    r, C, names = relevance_redundancy(Xtr[pool], ytr, seed)
    lam = cfg["lam_margin"] * sufficient_lambda(r, C, cfg["alpha"], cfg["beta"])
    qubo = build_feature_selection_qubo(r, C, cfg["k"], cfg["alpha"], cfg["beta"], lam, names)
    return dict(cfg=cfg, X_train=Xtr, X_test=Xte, y_train=ytr, y_test=yte, pool=pool,
                pool_info=info, r=r, C=C, qubo=qubo, lam=lam, seed=seed)


def select_all_methods(prob, seed=None, qaoa_kw=None):
    """Run every selector on the pool. Returns {method: dict(features, time, ...)}."""
    cfg, seed = prob["cfg"], prob["seed"] if seed is None else seed
    Xp, ytr, k, pool, qubo = prob["X_train"][prob["pool"]], prob["y_train"], prob["cfg"]["k"], prob["pool"], prob["qubo"]
    out = {}

    def rec(name, idx, t, **extra):
        out[name] = dict(features=[pool[i] for i in idx], idx=tuple(idx), time=t,
                         qubo_energy=qubo.energy(np.isin(range(len(pool)), idx).astype(int)), **extra)

    kw = dict(p=cfg["p"], optimizer=cfg["optimizer"], shots=cfg["shots"], maxiter=cfg["maxiter"])
    kw.update(qaoa_kw or {})
    q = run_qaoa_multistart(qubo, n_restarts=cfg["restarts"], seed=seed, **kw)
    rec("QAOA", np.flatnonzero(q["best_x"]), q["total_runtime"], qaoa=q)
    (idx, _), t = cb.timed(cb.select_qubo_exhaustive, qubo)
    rec("QUBO-Exact", idx, t)
    (idx, _), t = cb.timed(cb.select_qubo_sa, qubo, seed)
    rec("QUBO-SA", idx, t)
    idx, t = cb.timed(cb.select_mi_topk, Xp, ytr, k, seed)
    rec("MI-top-k", idx, t)
    idx, t = cb.timed(cb.select_rfe, Xp, ytr, k, seed)
    rec("RFE", idx, t)
    (idx, score, n_eval), t = cb.timed(cb.select_wrapper_exhaustive, Xp, ytr, k, seed)
    rec("Wrapper-Exhaustive", idx, t, cv_auc=score, n_eval=n_eval)
    idx, t = cb.timed(cb.select_random, len(pool), k, seed)
    rec("Random", idx, t)
    return out


def evaluate_methods(prob, selections, models=MODEL_NAMES):
    """Test-set metrics for every selection + reference feature sets (long DataFrame)."""
    Xtr, Xte, ytr, yte, seed = prob["X_train"], prob["X_test"], prob["y_train"], prob["y_test"], prob["seed"]
    sets = {m: s["features"] for m, s in selections.items()}
    sets["All-pool"] = list(prob["pool"])
    sets["All-30"] = list(Xtr.columns)
    rows = []
    for method, cols in sets.items():
        for mdl in models:
            row = fit_and_evaluate(Xtr, ytr, Xte, yte, cols, mdl, seed)
            row.update(method=method, model=mdl, seed=seed,
                       cv_auc_LR=cv_auc(Xtr, ytr, cols, "LR", seed) if mdl == "LR" else np.nan)
            rows.append(row)
    return pd.DataFrame(rows)

"""Relevance / redundancy statistics used to parameterise the QUBO."""
import numpy as np
from .preprocessing import mutual_information


def relevance_redundancy(X_train_pool, y_train, seed=0):
    """Return (r, C, names).

    r_i  : mutual information with the label, divided by the pool maximum -> [0, 1]
    C_ij : |Pearson correlation| between features i and j (diagonal set to 0) -> [0, 1]
    Both are computed on training data only.
    """
    mi = mutual_information(X_train_pool, y_train, seed=seed)
    r = (mi / mi.max()).values.astype(float)
    C = X_train_pool.corr().abs().values.astype(float)
    np.fill_diagonal(C, 0.0)
    return r, C, list(X_train_pool.columns)

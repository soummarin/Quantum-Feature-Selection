"""Leakage-free preprocessing and candidate-pool construction.

Every function here receives TRAINING data only. Scalers are fitted on the
training split; the test split is only ever transformed downstream.
"""
import numpy as np
import pandas as pd
from sklearn.feature_selection import mutual_info_classif
from sklearn.preprocessing import StandardScaler


def standardize(X_train):
    """Fit a StandardScaler on training data; return (scaler, standardized DataFrame)."""
    sc = StandardScaler().fit(X_train)
    return sc, pd.DataFrame(sc.transform(X_train), columns=X_train.columns, index=X_train.index)


def mutual_information(X_train, y_train, seed=0, n_neighbors=3):
    """kNN-based mutual information I(feature; class) on standardized training data."""
    _, Xs = standardize(X_train)
    mi = mutual_info_classif(Xs.values, y_train.values, n_neighbors=n_neighbors, random_state=seed)
    return pd.Series(mi, index=X_train.columns, name="mutual_information")


def build_candidate_pool(X_train, y_train, n_pool=8, corr_threshold=0.9, seed=0):
    """Reduce 30 features to ``n_pool`` candidates (= number of qubits).

    Strategy (training data only):
      1. rank features by mutual information with the label;
      2. greedily walk down the ranking and accept a feature only if its
         |Pearson correlation| with every already-accepted feature is below
         ``corr_threshold`` (removes near-duplicates such as radius/perimeter/area);
      3. if fewer than ``n_pool`` survive, the threshold is relaxed in steps of 0.02.
    Returns (list of feature names, info dict).
    """
    mi = mutual_information(X_train, y_train, seed=seed).sort_values(ascending=False)
    corr = X_train.corr().abs()
    thr = corr_threshold
    while True:
        chosen = []
        for f in mi.index:
            if all(corr.loc[f, c] < thr for c in chosen):
                chosen.append(f)
            if len(chosen) == n_pool:
                break
        if len(chosen) == n_pool or thr >= 1.0:
            break
        thr = round(thr + 0.02, 2)
    return chosen, {"threshold_used": thr, "mi": mi}

"""Downstream classifiers, metrics and subset-stability measures."""
import itertools
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

MODEL_NAMES = ("LR", "RF", "SVM")


def make_model(name, seed=0):
    """Scaler + classifier pipeline. The scaler is fitted inside .fit(), i.e. on the
    training fold only -> no leakage, also inside cross-validation."""
    if name == "LR":
        clf = LogisticRegression(max_iter=2000, random_state=seed)
    elif name == "RF":
        clf = RandomForestClassifier(n_estimators=200, random_state=seed, n_jobs=1)
    elif name == "SVM":
        clf = SVC(kernel="rbf", C=1.0, gamma="scale", random_state=seed)
    else:
        raise ValueError(name)
    return Pipeline([("scaler", StandardScaler()), ("clf", clf)])


def compute_metrics(y_true, y_pred, y_score):
    """Positive class = 1 (malignant)."""
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_true, y_score),
    }


def _score(model, X):
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    return model.decision_function(X)


def fit_and_evaluate(X_train, y_train, X_test, y_test, columns, model_name, seed=0):
    """Fit on the training split restricted to ``columns``; report TEST metrics."""
    m = make_model(model_name, seed).fit(X_train[columns], y_train)
    out = compute_metrics(y_test, m.predict(X_test[columns]), _score(m, X_test[columns]))
    out["n_features"] = len(columns)
    return out


def cv_auc(X_train, y_train, columns, model_name="LR", seed=0, n_splits=5):
    """Stratified CV ROC-AUC on TRAINING data only (used by the wrapper baseline)."""
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return float(cross_val_score(make_model(model_name, seed), X_train[columns], y_train,
                                 cv=cv, scoring="roc_auc").mean())


def jaccard(a, b):
    a, b = set(a), set(b)
    return 1.0 if not (a | b) else len(a & b) / len(a | b)


def mean_pairwise_jaccard(subsets):
    pairs = list(itertools.combinations(subsets, 2))
    return float(np.mean([jaccard(a, b) for a, b in pairs])) if pairs else 1.0


def selection_frequency(subsets):
    from collections import Counter
    c = Counter(f for s in subsets for f in s)
    return {f: v / len(subsets) for f, v in c.most_common()}

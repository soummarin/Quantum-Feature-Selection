from nb_common import SETUP
from nb_tools import md, code


def cells():
    c = []
    c.append(md(r"""
# Notebook 01 — Dataset Analysis and Classical Feature Selection
**Q-Select: Hybrid Quantum-Classical Optimization for Intelligent Feature Selection**

**Goal of this notebook.** Understand the data, build leakage-free preprocessing, rank features with classical
methods (Mutual Information, Recursive Feature Elimination), reduce the 30 original features to a small
*candidate pool* that can be mapped to qubits, and establish classical baselines on the full feature set.

**Dataset decision.** Primary candidate: *Breast Cancer Wisconsin (Diagnostic)* (WDBC; 569 samples, 30 real-valued
features computed from digitised fine-needle-aspirate images: mean / standard error / "worst" of 10 nuclear
measurements). We keep it because it (i) is public and ships with scikit-learn (no download, reproducible),
(ii) has a clear UCI description and a CC BY 4.0 licence, (iii) is binary with moderate class imbalance (37 % malignant),
(iv) has 30 features with *strong, structured redundancy* (radius / perimeter / area are near-collinear) — exactly the situation where a
relevance-vs-redundancy trade-off is meaningful, and (v) is small enough for exact classical verification. Alternatives
(e.g. Wine, 13 features, or Ionosphere, 34 features) were considered; Wine has too few features for a meaningful reduction step, and
Ionosphere has 34 features but weaker documented redundancy structure. We therefore keep WDBC.

**Label convention.** scikit-learn encodes malignant = 0. We flip it so that *malignant = 1 is the positive class*;
recall then measures the fraction of cancers detected.
"""))
    c.append(code(SETUP))
    c.append(code(r"""
from src.data_loader import load_data, stratified_split, DATASET_INFO
X, y = load_data()
for k, v in DATASET_INFO.items():
    print(f"{k:9s}: {v}")
print()
print("shape:", X.shape, "| missing values:", int(X.isna().sum().sum()), "| duplicated rows:", int(X.duplicated().sum()))
print("class counts (1 = malignant):", y.value_counts().to_dict())
"""))
    c.append(md(r"""
## 1. Train / test split (done *before* any analysis that informs decisions)
A single stratified 80/20 split with a fixed seed. **The test set is never used** to rank features, build the candidate pool,
build the QUBO, tune QAOA parameters, or choose hyper-parameters. All exploratory analysis below uses the **training split only**.
Scaling is performed inside scikit-learn `Pipeline`s, so inside every cross-validation fold the scaler sees only the training fold.
"""))
    c.append(code(r"""
Xtr, Xte, ytr, yte = stratified_split(X, y, test_size=0.2, seed=SEED)
print(f"train: {Xtr.shape}, malignant rate {ytr.mean():.3f} | test: {Xte.shape}, malignant rate {yte.mean():.3f}")
Xtr.describe().T[["mean", "std", "min", "max"]].round(3).head(12)
"""))
    c.append(md("## 2. Exploratory data analysis (training split)"))
    c.append(code(r"""
fig, ax = plt.subplots(figsize=(4.6, 3.6))
cnt = ytr.map({0: "benign", 1: "malignant"}).value_counts()
ax.bar(cnt.index, cnt.values, color=["#457b9d", "#e76f51"])
for i, v in enumerate(cnt.values): ax.text(i, v + 3, str(v), ha="center")
ax.set_ylabel("Number of training samples"); ax.set_title("Class distribution (training split)")
viz.save(fig, "01_class_distribution.png"); plt.show()
"""))
    c.append(code(r"""
from src.preprocessing import mutual_information
mi_full = mutual_information(Xtr, ytr, seed=SEED).sort_values(ascending=False)
top6 = list(mi_full.index[:6])
fig, axs = plt.subplots(2, 3, figsize=(11, 6))
for ax, f in zip(axs.ravel(), top6):
    for cls, col, lab in ((0, "#457b9d", "benign"), (1, "#e76f51", "malignant")):
        ax.hist(Xtr.loc[ytr == cls, f], bins=25, alpha=0.65, color=col, label=lab)
    ax.set_title(f, fontsize=10); ax.set_xlabel("feature value (original units)"); ax.set_ylabel("count")
axs[0, 0].legend()
fig.suptitle("Class-conditional distributions of the six most informative features (training split)")
fig.tight_layout(); viz.save(fig, "01_feature_distributions.png"); plt.show()
"""))
    c.append(code(r"""
corr = Xtr.corr()
fig = viz.correlation_heatmap(corr)
viz.save(fig, "01_correlation_heatmap.png"); plt.show()
iu = np.triu_indices(len(corr), 1)
pairs = pd.DataFrame({"feature_a": corr.index[iu[0]], "feature_b": corr.columns[iu[1]], "abs_r": corr.values[iu].__abs__()})
print(f"feature pairs with |r| > 0.90: {(pairs.abs_r > 0.9).sum()} of {len(pairs)}  |  |r| > 0.95: {(pairs.abs_r > 0.95).sum()}")
pairs.sort_values("abs_r", ascending=False).head(8).round(4)
"""))
    c.append(md(r"""
**Observation.** Several blocks of features are almost perfectly correlated (radius ↔ perimeter ↔ area, in their *mean* and *worst* versions).
Selecting several members of such a block adds almost no information but costs model complexity. This is the redundancy that the QUBO's
pairwise term $\beta\sum_{i<j}C_{ij}x_ix_j$ is designed to penalise.

## 3. Classical feature relevance: Mutual Information and RFE
* **Mutual information** $I(F_i;Y)$ (k-nearest-neighbour estimator, `n_neighbors=3`, Kraskov-type) measures *any* statistical dependence between a feature and the class.
* **Recursive Feature Elimination** (RFE) with logistic regression repeatedly fits the model and removes the feature with the smallest standardised coefficient.
"""))
    c.append(code(r"""
from sklearn.feature_selection import RFE
from sklearn.linear_model import LogisticRegression
from src.preprocessing import standardize
_, Xtr_s = standardize(Xtr)
rfe = RFE(LogisticRegression(max_iter=2000, random_state=SEED), n_features_to_select=1, step=1).fit(Xtr_s, ytr)
rank = pd.DataFrame({"MI (nats)": mi_full.round(4), "MI rank": mi_full.rank(ascending=False).astype(int),
                     "RFE rank": pd.Series(rfe.ranking_, index=Xtr.columns)}).sort_values("MI rank")
rank.to_csv(TABLES / "nb01_feature_ranking_full30.csv")
rank.head(12)
"""))
    c.append(md(r"""
## 4. Candidate pool for the quantum optimiser (30 → 8 features)
**Why not 30 qubits?** A state vector of $n$ qubits has $2^n$ complex amplitudes (16 bytes each); a *density matrix* (needed for noise) has $4^n$.
For $n=8$: 256 amplitudes / 1 MiB density matrix, so thousands of circuit evaluations take milliseconds. At $n=30$ a single state vector needs 16 GiB. 
Eight variables with a target of $k=4$ selected features gives $\binom{8}{4}=70$ feasible subsets out of $2^8=256$ bitstrings: small enough for exact verification by
enumeration, large enough that the choice is non-trivial. (Six variables would be almost trivially small; ten would already make the noisy density-matrix runs ~16 MiB per matrix and 16× slower.)

**Reduction strategy (training data only, no test information):**
1. rank features by mutual information with the label (relevance);
2. walk down the ranking, accepting a feature only if its $|r|$ with every already accepted feature is $<0.9$ (drops near-duplicates);
3. stop at 8 features.
This is *not* the final selection — it only shrinks the search space while preserving diversity. The final subset of $k=4$ features is chosen *inside* the pool by every method.
"""))
    c.append(code(r"""
from src.preprocessing import build_candidate_pool
pool, info = build_candidate_pool(Xtr, ytr, n_pool=8, corr_threshold=0.9, seed=SEED)
print("correlation threshold used:", info["threshold_used"])
pool_tbl = rank.loc[pool, ["MI (nats)", "MI rank", "RFE rank"]]
pool_tbl.to_csv(TABLES / "nb01_candidate_pool.csv")
pool_tbl
"""))
    c.append(code(r"""
fig = viz.relevance_ranking(mi_full, pool=pool)
viz.save(fig, "01_feature_relevance_ranking.png"); plt.show()
sub = Xtr[pool].corr().abs().values.copy(); np.fill_diagonal(sub, 0)
print(f"max |r| inside the pool: {sub.max():.3f}   (full 30-feature set: {pairs.abs_r.max():.3f})")
print("Top-8 by MI alone (no redundancy filter):", list(mi_full.index[:8]))
"""))
    c.append(md(r"""
## 5. Baseline model evaluation on the full dataset (reference level)
Three downstream classifiers, chosen to cover different inductive biases:
* **Logistic regression** — linear, convex, interpretable; the natural partner of RFE.
* **Random forest** — non-linear, scale-invariant ensemble; robust to feature interactions.
* **RBF-SVM** — kernel method with a smooth non-linear boundary; sensitive to feature scaling (handled in the pipeline).

Metrics on the held-out test set (positive class = malignant). Selection here is performed on the **full 30 features** to show what classical
selectors do *without* the qubit-driven pool; Notebook 04 compares all methods on the *same* pool.
"""))
    c.append(code(r"""
from src.evaluation import fit_and_evaluate, cv_auc, MODEL_NAMES
from src import classical_baselines as cb
sets = {"All-30": list(Xtr.columns)}
for k in (4, 8):
    sets[f"MI-top-{k} (30)"] = [Xtr.columns[i] for i in cb.select_mi_topk(Xtr, ytr, k, SEED)]
    sets[f"RFE-{k} (30)"] = [Xtr.columns[i] for i in cb.select_rfe(Xtr, ytr, k, SEED)]
sets["Pool-8 (all)"] = pool
rows = []
for name, cols in sets.items():
    for m in MODEL_NAMES:
        r = fit_and_evaluate(Xtr, ytr, Xte, yte, cols, m, SEED); r.update(subset=name, model=m)
        r["train_cv_auc"] = cv_auc(Xtr, ytr, cols, m, SEED)
        rows.append(r)
base = pd.DataFrame(rows)
base.to_csv(TABLES / "nb01_baselines_full30.csv", index=False)
base.pivot(index="subset", columns="model", values="roc_auc").round(4).loc[list(sets)]
"""))
    c.append(code(r"""
print("Test-set metrics (positive class = malignant)")
base[["subset", "model", "n_features", "accuracy", "precision", "recall", "f1", "roc_auc", "train_cv_auc"]].round(4)
"""))
    c.append(code(r"""
for name, cols in sets.items():
    if name.startswith(("MI-top-4", "RFE-4")):
        print(f"{name:14s}: {cols}")
"""))
    c.append(md(r"""
## 6. Summary and hand-over to Notebook 02
* The data are clean (no missing values) and the split is stratified; analysis used training data only.
* Strong redundancy blocks exist (many $|r|>0.9$ pairs), so relevance-only selection (MI) can pick correlated features.
* The 8-feature candidate pool is built from training information only and has lower internal redundancy than the raw top-8 by MI.
* Baselines on the full dataset reach test ROC-AUC ≈ 0.99+ with only 4–8 features, so **differences between reasonable selectors are expected to be small** (a ceiling effect; the test set has only 114 samples, so one sample is ≈0.9 pp of accuracy). The one visible pattern is consistent with the redundancy argument: relevance-only MI-top-4 on the full 30 features picks the near-duplicate block (worst radius / perimeter / area + one more) and is the weakest 4-feature subset in accuracy, while RFE-4 (which sees feature interactions) is better. This is one split — Notebook 04 repeats the comparison over 10 splits before drawing any conclusion.

Next: formulate the selection of $k=4$ features out of the 8-feature pool as a QUBO (Notebook 02).
"""))
    return c

from nb_common import SETUP
from nb_tools import md, code


def cells():
    c = []
    c.append(md(r"""
# Notebook 02 — QUBO Mathematical Formulation
We turn "choose $k$ informative, non-redundant features from a pool of $n=8$" into a **Quadratic Unconstrained Binary Optimization** problem,
validate it three independent ways, convert it to an **Ising Hamiltonian**, and solve it **exactly by enumeration** to obtain the ground truth that QAOA will be judged against.

## 1. Decision variables and objective
Binary variable $x_i\in\{0,1\}$, with $x_i=1$ iff feature $i$ of the pool is selected. Let $r_i\in[0,1]$ be the (max-normalised) mutual information of feature $i$ with the
label (relevance) and $C_{ij}=|\rho_{ij}|\in[0,1]$ the absolute Pearson correlation (redundancy), both from **training data only**. We minimise
$$
H(\mathbf x)\;=\;-\alpha\sum_{i}r_i x_i\;+\;\beta\sum_{i<j}C_{ij}x_ix_j\;+\;\lambda\Big(\sum_i x_i-k\Big)^2 .
$$
* first term: *reward* for relevant features (minus sign, because we minimise);
* second term: *penalty* for selecting correlated pairs;
* third term: soft *cardinality constraint* $\sum_i x_i=k$ (zero iff exactly $k$ features chosen).

Since $x_i^2=x_i$ for binary variables, expanding the square gives $(\sum_i x_i-k)^2=\sum_i(1-2k)x_i+2\sum_{i<j}x_ix_j+k^2$, hence
$$
H(\mathbf x)=\mathbf x^{\!\top}Q\,\mathbf x+\lambda k^2,\qquad
Q_{ii}=-\alpha r_i+\lambda(1-2k),\qquad Q_{ij}=Q_{ji}=\tfrac12\big(\beta C_{ij}+2\lambda\big)\;(i\neq j).
$$
The constant $\lambda k^2$ (the `offset`) does not change the minimiser but is kept so that energies equal $H$ exactly.

## 2. Critical examination of the formulation
| Question | Answer |
|---|---|
| **Bounded?** | The domain $\{0,1\}^n$ is finite, so $H$ is trivially bounded. (The *continuous relaxation* is not necessarily convex — checked below via the eigenvalues of $Q$ — which is one reason QUBO solvers work on the discrete problem.) |
| **Signs consistent?** | relevance enters with $-\alpha$ (reward), redundancy with $+\beta$ (penalty), constraint with $+\lambda$ (non-negative square). All three weights must be $\ge0$. |
| **Constraint enforced?** | Only *softly*. A **sufficient** condition for every global minimiser to have exactly $k$ features: $\lambda>B:=\max\big(\alpha\max_i r_i,\ \beta\max_i\sum_jC_{ij}\big)$. *Proof sketch:* if $\lvert\mathbf x\rvert=m\neq k$, flipping one bit towards $k$ lowers the penalty by $\lambda(2\lvert m-k\rvert-1)\ge\lambda$, while the other two terms can rise by at most $B$; so a minimiser with $m\neq k$ cannot exist when $\lambda>B$. We verify this numerically. |
| **Penalty too large?** | A large $\lambda$ makes the landscape dominated by the constraint and compresses the relevance/redundancy differences relative to the full energy range — unfavourable for variational optimisers. We use the smallest value covered by the *proof*, $\lambda=1.1\,B$. The bound is **conservative**: the numerical scan below finds that a much smaller $\lambda$ already yields cardinality $k$ for *this* instance, but that is not guaranteed in general. We keep the provable value (it gives a guarantee that does not rely on enumeration) and report the consequence for QAOA in Notebook 04. |
| **Symmetric, valid $Q$?** | Checked numerically. |
| **Does it encode the intended problem?** | It is an mRMR-style (max-relevance, min-redundancy; Peng et al. 2005) criterion with a cardinality constraint. Caveat: *relevance and redundancy are univariate / pairwise proxies* — the QUBO optimum need not equal the subset with the best classifier accuracy. We test this explicitly in Notebook 04 (wrapper baseline). |

## 3. Ising form
With $x_i=\tfrac12(1-z_i)$, $z_i\in\{\pm1\}$ (eigenvalue of Pauli $Z_i$; $|0\rangle\leftrightarrow x=0$), using $x_ix_j=\tfrac14(1-z_i-z_j+z_iz_j)$:
$$
H=\text{const}+\sum_i h_i z_i+\sum_{i<j}J_{ij}z_iz_j,\quad
h_i=-\tfrac12Q_{ii}-\tfrac12\sum_{j\ne i}Q_{ij},\quad J_{ij}=\tfrac12Q_{ij},\quad
\text{const}=\lambda k^2+\tfrac12\sum_iQ_{ii}+\tfrac12\sum_{i<j}Q_{ij}.
$$
The quantum **cost Hamiltonian** is the operator $H_C=\sum_ih_iZ_i+\sum_{i<j}J_{ij}Z_iZ_j$ (diagonal in the computational basis; its eigenvalue on $|x\rangle$ equals $H(x)-\text{const}$).
"""))
    c.append(code(SETUP))
    c.append(code(r"""
from src.experiment import prepare_problem
from src.qubo_model import *
prob = prepare_problem(SEED)
qubo, r, C, names, cfg = prob["qubo"], prob["r"], prob["C"], prob["pool"], prob["cfg"]
alpha, beta, lam, k = cfg["alpha"], cfg["beta"], prob["lam"], cfg["k"]
print(f"n = {qubo.n} variables | k = {k} | alpha = {alpha} | beta = {beta} | lambda = {lam:.4f}")
inputs = pd.DataFrame({"feature": names, "relevance r_i": r}).round(4)
inputs.to_csv(TABLES / "nb02_relevance.csv", index=False); inputs
"""))
    c.append(code(r"""
import seaborn as sns
fig, ax = plt.subplots(figsize=(6.5, 5.3))
sns.heatmap(pd.DataFrame(C, index=names, columns=names), annot=True, fmt=".2f", cmap="Reds", vmin=0, vmax=1, ax=ax, annot_kws={"size": 7}, cbar_kws={"label": "|Pearson r|"})
ax.set_title("Redundancy matrix C (training set, candidate pool)"); plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
viz.save(fig, "02_redundancy_matrix.png"); plt.show()
fig = viz.qubo_heatmap(qubo); viz.save(fig, "02_qubo_matrix.png"); plt.show()
"""))
    c.append(md("## 4. Validation of the QUBO (three independent checks)"))
    c.append(code(r"""
X_all, E = qubo.all_bitstrings(), qubo.all_energies()
direct = np.array([energy_direct(x, r, C, k, alpha, beta, lam) for x in X_all])        # (1) definition, explicit loops
h, J, const = to_ising(qubo)
ising = np.array([ising_energy(h, J, const, x_to_z(x)) for x in X_all])                  # (2) Ising form
print("Q valid (square, finite, symmetric):", qubo.is_valid())
print(f"(1) max |x'Qx + offset  -  direct definition|  over all 2^{qubo.n} bitstrings = {np.abs(E - direct).max():.2e}")
print(f"(2) max |QUBO energy  -  Ising energy|          over all 2^{qubo.n} bitstrings = {np.abs(E - ising).max():.2e}")
ev = np.linalg.eigvalsh(qubo.Q)
print(f"(3) eigenvalues of Q: min = {ev.min():.3f}, max = {ev.max():.3f}  -> continuous relaxation is {'convex' if ev.min() >= 0 else 'NON-convex'}")
print(f"energy range over the finite domain: [{E.min():.4f}, {E.max():.4f}]  (bounded, as expected)")
"""))
    c.append(md("## 5. Penalty weight $\\lambda$: theory vs experiment"))
    c.append(code(r"""
B = sufficient_lambda(r, C, alpha, beta)
lam_min = min_lambda_scan(r, C, k, alpha, beta, grid=np.linspace(0, 4, 401))
rows = []
for l in np.linspace(0, 6, 121):
    q = build_feature_selection_qubo(r, C, k, alpha, beta, l); bf = q.brute_force()
    rows.append(dict(lam=l, cardinality=int(bf["x"].sum()), energy=bf["energy"]))
scan = pd.DataFrame(rows); scan.to_csv(TABLES / "nb02_lambda_scan.csv", index=False)
print(f"sufficient bound B = {B:.4f} | empirical smallest lambda giving cardinality k: {lam_min:.3f} | chosen lambda = 1.1 B = {lam:.4f}")
print("cardinality of the exact optimum is k for every lambda >= B:", bool((scan[scan.lam > B].cardinality == k).all()))
fig, ax = plt.subplots(figsize=(7, 3.8))
ax.step(scan.lam, scan.cardinality, where="post", color="#7b3fe4", lw=2)
ax.axhline(k, color="k", ls=":", label=f"target k = {k}"); ax.axvline(B, color="#e76f51", ls="--", label=f"sufficient bound B = {B:.2f}")
ax.axvline(lam, color="#2a9d8f", ls="-", label=f"chosen lambda = {lam:.2f}")
ax.set_xlabel("penalty weight lambda"); ax.set_ylabel("# features in exact optimum"); ax.set_title("Cardinality constraint vs penalty weight")
ax.legend(fontsize=8); viz.save(fig, "02_lambda_scan.png"); plt.show()
"""))
    c.append(md(r"""
## 6. Sensitivity to the redundancy weight $\beta$
$\beta$ (and implicitly $\alpha$) is a modelling choice, not a derived quantity. The table shows how the **exact** optimum changes with $\beta$ ($\lambda=1.1B(\beta)$ each time).
We fix $\beta=0.5$ a priori (relevance sum and redundancy sum of a typical 4-subset have comparable magnitude) and **do not tune it on test data**.
"""))
    c.append(code(r"""
rows = []
for b in (0.0, 0.25, 0.5, 1.0, 2.0):
    lb = 1.1 * sufficient_lambda(r, C, alpha, b)
    q = build_feature_selection_qubo(r, C, k, alpha, b, lb, names); bf = q.brute_force()
    rows.append(dict(beta=b, lam=round(lb, 3), cardinality=int(bf["x"].sum()), energy=round(bf["energy"], 4),
                     features=", ".join(selected_features(bf["x"], names))))
sens = pd.DataFrame(rows); sens.to_csv(TABLES / "nb02_beta_sensitivity.csv", index=False); sens
"""))
    c.append(md("## 7. Exact classical solution by enumeration ($2^8=256$ evaluations)"))
    c.append(code(r"""
bf = qubo.brute_force()
card = X_all.sum(1); order = np.argsort(E)
top = pd.DataFrame({"rank": range(1, 11), "bitstring (q7..q0)": [bitstring_label(X_all[i]) for i in order[:10]],
                    "cardinality": card[order[:10]], "energy": E[order[:10]].round(4),
                    "features": [", ".join(selected_features(X_all[i], names)) for i in order[:10]]})
top.to_csv(TABLES / "nb02_top10_exact.csv", index=False)
print(f"exact optimum: energy {bf['energy']:.6f}, bitstring {bitstring_label(bf['x'])}, unique minimiser: {len(bf['minimizers']) == 1}")
print(f"feasible bitstrings (cardinality {k}): {(card == k).sum()} of {len(E)} | gap between best and 2nd-best: {np.sort(E)[1] - np.sort(E)[0]:.4f}")
print(f"energy spread (max - min): {E.max() - E.min():.3f} | mean energy of uniform sampling: {E.mean():.3f}")
top
"""))
    c.append(code(r"""
fig, ax = plt.subplots(figsize=(8, 4))
bins = np.linspace(E.min(), E.max(), 40)
ax.hist(E[card == k], bins=bins, alpha=0.9, color="#2a9d8f", label=f"cardinality = {k} (feasible)")
ax.hist(E[card != k], bins=bins, alpha=0.6, color="#9e9e9e", label="cardinality != k (penalised)")
ax.axvline(bf["energy"], color="k", ls="--", label="exact optimum"); ax.set_yscale("log")
ax.set_xlabel("QUBO energy"); ax.set_ylabel("number of bitstrings (log)"); ax.set_title("Exact energy spectrum of the 8-variable QUBO")
ax.legend(); viz.save(fig, "02_energy_spectrum.png"); plt.show()
"""))
    c.append(code(r"""
x = bf["x"]; sel = np.flatnonzero(x)
relevance_term = -alpha * r[sel].sum()
redundancy_term = beta * sum(C[i, j] for a, i in enumerate(sel) for j in sel[a + 1:])
penalty_term = lam * (x.sum() - k) ** 2
print("Selected:", selected_features(x, names))
print(f"relevance term {relevance_term:.4f} + redundancy term {redundancy_term:.4f} + penalty {penalty_term:.4f} = {relevance_term + redundancy_term + penalty_term:.4f}  (QUBO energy {bf['energy']:.4f})")
mi_top = tuple(sorted(np.argsort(-r)[:k])); print("pure top-k by relevance:", [names[i] for i in mi_top], "-> QUBO energy", round(qubo.energy(np.isin(range(8), mi_top).astype(int)), 4))
ising_tbl = pd.DataFrame({"feature": names, "h_i": h}).round(4); ising_tbl.to_csv(TABLES / "nb02_ising_h.csv", index=False)
print(f"Ising constant = {const:.4f}; {len(J)} couplings J_ij, range [{min(J.values()):.3f}, {max(J.values()):.3f}]")
ising_tbl
"""))
    c.append(md(r"""
## 8. Interpretation and hand-over
* The QUBO matrix is symmetric, reproduces the independent evaluator and the Ising form to machine precision, and (with $\lambda>B$) its optimum has exactly $k$ features.
* The exact optimum is obtained from 256 evaluations — **this is the ground truth for Notebook 03**, and it also shows the honest scale of the problem: classical enumeration is trivial here.
* The *gap* between the best and second-best energy (≈0.05) is tiny compared with the full energy range (≈45, dominated by infeasible bitstrings that the penalty pushes up). A variational algorithm must therefore resolve very small energy differences inside a landscape whose scale is set by the penalty — expect the optimum to be only weakly enriched by QAOA. The smaller empirical $\lambda$ (see scan) would compress the range, at the price of losing the provable constraint guarantee; we leave that ablation to future work.
* Because the cost Hamiltonian is a fully connected Ising model (all pairs coupled through the cardinality penalty), the QAOA circuit needs $\binom{8}{2}=28$ two-qubit gates per layer.

Next: build and run the QAOA circuit that targets $H_C$ (Notebook 03).
"""))
    return c

from nb_common import SETUP
from nb_tools import md, code


def cells():
    c = []
    c.append(md(r"""
# Notebook 05 — Final Results and Research Discussion
This notebook **does not run new experiments**: it consolidates the tables written by Notebooks 01–04 (`results/tables/`) into final summaries and figures, and records the scientific interpretation.
Every number printed below is read from those files — nothing is typed in by hand. (Run Notebook 04 first; it creates the inputs.)

**Research question.** *Can QAOA-based combinatorial optimisation identify compact and informative feature subsets while maintaining competitive classification performance compared with classical feature selection methods?*
"""))
    c.append(code(SETUP))
    c.append(code(r"""
T = viz.TABLE_DIR
dfm = pd.read_csv(T / "nb04_multisplit_metrics.csv"); opt = pd.read_csv(T / "nb04_qubo_optimality.csv", index_col=0)
rt = pd.read_csv(T / "nb04_runtime_by_method.csv", index_col=0); stab = pd.read_csv(T / "nb04_stability.csv", index_col=0)
depth = pd.read_csv(T / "nb04_depth_sweep.csv"); opts = pd.read_csv(T / "nb04_optimizer_sweep.csv"); shots = pd.read_csv(T / "nb04_shots_sweep.csv")
noise = pd.read_csv(T / "nb04_noise_sweep.csv"); budget = pd.read_csv(T / "nb04_shot_budget.csv"); paired = pd.read_csv(T / "nb04_paired_comparison.csv")
scal = pd.read_csv(T / "nb04_simulation_scaling.csv"); qual = pd.read_csv(T / "nb04_multisplit_qaoa_quality.csv")
order = ["QAOA", "QUBO-Exact", "QUBO-SA", "MI-top-k", "RFE", "Wrapper-Exhaustive", "Random", "All-pool", "All-30"]
print("loaded", len(dfm), "metric rows from", dfm.seed.nunique(), "splits,", dfm.method.nunique(), "methods,", dfm.model.nunique(), "models")
"""))
    c.append(md("## 1. Consolidated results table (mean over 10 splits and 3 classifiers)"))
    c.append(code(r"""
per_split = dfm.groupby(["method", "seed"])[["accuracy", "precision", "recall", "f1", "roc_auc", "n_features"]].mean()
final = per_split.groupby("method").mean().reindex(order)
final["roc_auc_std_over_splits"] = per_split.groupby("method").roc_auc.std().reindex(order)
final["QUBO_optimal_rate"] = opt.optimal_for_QUBO_rate; final["selection_runtime_s"] = rt["mean"]
final["Jaccard_across_splits"] = stab["Jaccard across 10 data splits"]
final = final.round(4); final.to_csv(T / "final_summary.csv"); final
"""))
    c.append(code(r"""
fig, axs = plt.subplots(2, 3, figsize=(16, 9))
a = final.roc_auc; e = final.roc_auc_std_over_splits
axs[0, 0].bar(order, a, yerr=e, color=[viz.PALETTE[m] for m in order], capsize=2); axs[0, 0].set_ylim(0.95, 1.0); axs[0, 0].set_title("(a) Test ROC-AUC (mean of LR/RF/SVM; ± std over splits)")
axs[0, 1].bar(order[:7], final.QUBO_optimal_rate[:7], color=[viz.PALETTE[m] for m in order[:7]]); axs[0, 1].set_title("(b) Fraction of splits where the subset is the exact QUBO optimum"); axs[0, 1].set_ylim(0, 1.05)
axs[0, 2].bar(order[:7], final.selection_runtime_s[:7], color=[viz.PALETTE[m] for m in order[:7]]); axs[0, 2].set_yscale("log"); axs[0, 2].set_title("(c) Selection runtime (s, log); QAOA = simulator")
for ax in (axs[0, 0], axs[0, 1], axs[0, 2]): plt.setp(ax.get_xticklabels(), rotation=35, ha="right")
axs[1, 0].plot(budget.shots, budget.qaoa_mean, "o-", color="#7b3fe4", label="QAOA p=3"); axs[1, 0].plot(budget.shots, budget.uniform_random, "k:o", label="uniform bitstrings"); axs[1, 0].plot(budget.shots, budget.uniform_feasible_only, "--o", color="#2a9d8f", label="uniform feasible subsets")
axs[1, 0].set_xscale("log"); axs[1, 0].set_xlabel("shots / samples"); axs[1, 0].set_ylabel("P(exact optimum found)"); axs[1, 0].set_title("(d) Shots-to-solution vs trivial samplers"); axs[1, 0].legend(fontsize=8)
dg = depth.groupby("p").gap_closed.agg(["mean", "std"]); axs[1, 1].errorbar(dg.index, dg["mean"], dg["std"], marker="o", color="#7b3fe4", capsize=3, label="ideal, exact objective")
sg = shots.groupby("shots", sort=False).gap_closed.mean(); axs[1, 1].set_xlabel("QAOA depth p"); axs[1, 1].set_ylabel("gap closed (0 = uniform, 1 = optimum)"); axs[1, 1].set_title("(e) Energy gap closed vs depth"); axs[1, 1].set_xticks(dg.index); axs[1, 1].legend(fontsize=8)
ng = noise.groupby("noise").gap_closed.agg(["mean", "std"]); axs[1, 2].errorbar(range(len(ng)), ng["mean"], ng["std"], marker="o", color="#e76f51", capsize=3); axs[1, 2].set_xticks(range(len(ng))); axs[1, 2].set_xticklabels([f"{v:g}" for v in ng.index])
axs[1, 2].set_xlabel("two-qubit depolarizing error per gate"); axs[1, 2].set_ylabel("gap closed"); axs[1, 2].set_title("(f) Degradation under gate + readout noise (p=3)")
fig.suptitle("Q-Select — consolidated results (all values from executed experiments)", fontsize=13); fig.tight_layout(); viz.save(fig, "05_summary_overview.png"); plt.show()
"""))
    c.append(md("## 2. Key quantities, computed from the saved tables"))
    c.append(code(r"""
g3 = depth[depth.p == 3]; p_opt = g3.p_optimum.mean(); b = budget.set_index("shots")
q = final.loc
print("OPTIMISATION QUALITY (QAOA vs the exact QUBO optimum)")
print(f"  - splits where QAOA's selected subset is the exact optimum: {int(qual.found_optimum.sum())}/{len(qual)}  (final 1024 shots, best sampled bitstring)")
print(f"  - P(one measurement = exact optimum), p=3: {p_opt:.4f}   vs uniform bitstrings {1/256:.4f} (x{p_opt*256:.2f})   vs uniform feasible subsets {1/70:.4f} (x{p_opt*70:.2f})")
print(f"  - P(optimum found within 1024 samples): QAOA {b.loc[1024, 'qaoa_mean']:.4f} | uniform bitstrings {b.loc[1024, 'uniform_random']:.4f} | uniform feasible {b.loc[1024, 'uniform_feasible_only']:.4f}")
print(f"  - P(optimum found within 64 samples):   QAOA {b.loc[64, 'qaoa_mean']:.3f} | uniform bitstrings {b.loc[64, 'uniform_random']:.3f} | uniform feasible {b.loc[64, 'uniform_feasible_only']:.3f}")
print(f"  - energy gap closed, p=3: {g3.gap_closed.mean():.3f}; best depth tested (p=5): {depth[depth.p == 5].gap_closed.mean():.3f}")
print("DOWNSTREAM CLASSIFICATION (test ROC-AUC, mean over splits and classifiers)")
for m in ("QAOA", "MI-top-k", "RFE", "Wrapper-Exhaustive", "Random", "All-pool", "All-30"):
    print(f"  - {m:19s} {q[m, 'roc_auc']:.4f}  F1 {q[m, 'f1']:.4f}  recall {q[m, 'recall']:.4f}  features {q[m, 'n_features']:.0f}")
print(f"  - QAOA and QUBO-Exact metrics identical in all splits: {bool(np.allclose(dfm[dfm.method == 'QAOA'][['accuracy','roc_auc']].values, dfm[dfm.method == 'QUBO-Exact'][['accuracy','roc_auc']].values))}")
print("SIMULATION COST")
print(f"  - QAOA selection (5 restarts, simulator) {rt.loc['QAOA', 'mean']:.3f}s vs exact enumeration {rt.loc['QUBO-Exact', 'mean']:.5f}s  (x{rt.loc['QAOA', 'mean'] / rt.loc['QUBO-Exact', 'mean']:.0f} slower); wrapper search {rt.loc['Wrapper-Exhaustive', 'mean']:.2f}s")
print(f"  - one p=3 circuit evaluation: n=8: {scal.set_index('n_qubits').sim_eval_s[8] * 1e3:.2f} ms; n=14: {scal.set_index('n_qubits').sim_eval_s[14] * 1e3:.1f} ms  (x{scal.set_index('n_qubits').sim_eval_s[14] / scal.set_index('n_qubits').sim_eval_s[8]:.0f} for 6 more qubits; 2^6 = 64)")
print("OPTIMISER SENSITIVITY (gap closed, p=3):", opts.groupby('optimizer').gap_closed.mean().round(3).to_dict())
"""))
    c.append(md(r"""
## 3. Main findings
1. **QAOA solves this small QUBO, but the evidence for *algorithmic merit* is weak.** In all 10 splits the best bitstring sampled from the optimised $p=3$ circuit equals the exact QUBO optimum. However, (i) with 256 basis states and 1 024 shots uniform random sampling would also almost always contain the optimum; (ii) QAOA's per-shot probability of the optimum is enriched ≈2.3× over uniform random bitstrings, but is **lower than that of trivially sampling random cardinality-$k$ subsets**; (iii) the optimised state closes only about 70–75 % of the energy gap between the uniform state and the optimum and increasing depth to $p=5$ improved this only marginally under a 300-evaluation budget; (iv) simulated annealing and exact enumeration reach the same optimum in a tiny fraction of the time. QAOA therefore works as a *valid* solver here, not as a *better* one.
2. **Downstream, the QAOA subsets are competitive — because the QUBO optimum is.** QAOA's subsets coincide with the exact optimum in every split, so their classification metrics are identical to those of exact/annealing QUBO solvers. Compared with MI top-$k$, RFE and an exhaustive CV-wrapper on the same 8-feature pool, differences in test ROC-AUC are of order $10^{-3}$, mixed in sign, and mostly not distinguishable from split-to-split noise; the only consistent advantages are over random 4-subsets and (for logistic regression) over MI top-$k$ — and these p-values are uncorrected and based on 10 non-independent splits.
3. **Compactness has a (small) price.** Four-feature subsets trail the full 8-feature pool and the full 30-feature model by roughly 0.4–0.7 pp ROC-AUC and 1–3 pp F1 (see table); in return the model uses 13 % (4/30) of the features.
4. **The quality of the *formulation* matters more than the solver.** The QUBO optimum is a *proxy* (mutual-information relevance minus pairwise-correlation redundancy). It differs from the wrapper's CV-optimal subset in about half of the splits yet performs equally well downstream; MI top-$k$ (relevance only) is never the QUBO optimum. Choosing $\alpha,\beta,\lambda$ changes the optimum (Notebook 02), which would swamp any difference between solvers.
5. **Stability.** Across QAOA seeds on a fixed split the selected subset never changed (Jaccard = 1) — but that is a consequence of 1 024 shots almost surely including the optimum, not of a sharply peaked quantum state. Across *data splits* the subsets vary (mean Jaccard ≈ 0.6, identical for QAOA and the exact solver); that variability comes from the data, not from the optimiser.
6. **Robustness.** Shot noise in the optimisation loop (32–2048 shots) reduces the energy gap closed; a toy depolarizing/readout noise model degrades the optimised circuit steadily (dense connectivity ⇒ 140 gates at $p=3$): the energy gap closed falls from ≈0.71 (noiseless) to roughly half of that at 2 % error per two-qubit gate. The (untuned) SPSA implementation performed *worse than uniform* in this setting — a tuning failure, not a statement about SPSA in general. COBYLA, Nelder–Mead and Powell reached similar quality (gap closed 0.72–0.78; Nelder–Mead/Powell used more evaluations).

## 4. Answer to the research question
*Yes, in a narrow sense:* QAOA (simulated, ideal, $n=8$, $p=3$) identified the exact optimum of the feature-selection QUBO in every experiment, and the resulting 4-feature subsets achieved test ROC-AUC ≈ 0.98–0.99 — competitive with classical selectors on the same pool and within about 1 pp of using all features.
*But* the experiments give **no evidence that QAOA is better than, or even as efficient as, classical optimisation** for this task, and the control experiments show that the success criterion "found the optimum" is easily met at this size by trivial sampling. **No quantum advantage is claimed or demonstrated.**

## 5. Computational complexity discussion
* **Problem.** Unconstrained binary quadratic optimisation is NP-hard in general (it contains Max-Cut). Exhaustive search costs $O(n^22^n)$ (or $O(2^n)$ with Gray-code updates); here $2^8=256$ evaluations ≈ 0.1 ms.
* **QAOA circuit.** Depth-$p$ QAOA on a dense Ising model uses $O(pn^2)$ two-qubit gates and $2p$ parameters; each *objective evaluation* needs many shots to estimate $\langle H\rangle$ on hardware, and the classical outer loop needs hundreds of evaluations (300 here), plus restarts.
* **Classical simulation (what we actually ran).** A state vector needs $2^n$ complex amplitudes and $O(pn^22^n)$ time per evaluation; the density matrix used for noise needs $4^n$ entries. Measured (see the printed numbers above; wall-clock varies between runs): about a millisecond per $p=3$ evaluation at $n=8$, growing by roughly two orders of magnitude to tens of milliseconds at $n=14$ (state vector 0.25 MiB; the 14-qubit density matrix would need 4 GiB). In our implementation a single simulated evaluation costs more than brute-force enumeration of all $2^n$ energies (roughly an order of magnitude at $n=8$; see `nb04_simulation_scaling.csv`), and exact state-vector simulation inherently touches all $2^n$ amplitudes — so a classical simulator cannot show a speed-up over enumeration, and the wall-clock comparisons here measure the *cost of simulating*, not the behaviour of quantum hardware.
* **Hardware (not tested).** Real devices would add shot noise, gate/readout errors, limited connectivity (SWAP overhead for the fully connected $H_C$) and queue/latency costs. Whether QAOA can beat classical heuristics for any practically relevant problem remains an open research question; at fixed small $p$ it has no known general guarantee.

## 6. Limitations
* **Simulator, not hardware, and not Qiskit.** All results come from an ideal (or toy-noise) NumPy simulation. The Qiskit adapter in `src/qiskit_backend.py` was not executed in the generating environment.
* **Tiny problem.** $n=8$, $k=4$; random sampling alone is almost sufficient. Conclusions may not extrapolate to $n\gtrsim 30$–100, where exhaustive enumeration fails but so does exact state-vector simulation.
* **Proxy objective.** Mutual information + pairwise correlation capture neither feature interactions nor classifier specifics; $\alpha,\beta$ were fixed a priori, not tuned. The provable $\lambda$ makes the energy range (≈45) vastly larger than the best–second-best gap (≈0.05), which handicaps a variational solver; a smaller empirical $\lambda$ was not explored.
* **Pool construction.** The 30→8 reduction is a heuristic (MI + correlation filter); the pool already removes much redundancy, which shrinks differences between selectors.
* **Statistics.** One dataset, 10 resamplings with overlapping training sets, 114-sample test sets; differences of 0.1–0.5 pp are within noise; no multiplicity correction. SA/SPSA/QAOA hyper-parameters received limited or no tuning (SA tuned on training-side QUBO energy of splits 0–4 only).
* **Noise model.** Uniform depolarizing + symmetric readout error — not calibrated to any device; noise-aware training/mitigation not studied.
* **Ceiling effect.** The dataset is easy (ROC-AUC ≈ 0.99 with 4 features), leaving little room to show differences between feature sets.

## 7. Future research directions
1. Re-run the identical pipeline with **Qiskit/Aer** (and the provided cross-check test) and on real hardware or a hardware-realistic noise model.
2. Scale to larger pools ($n=20$–$30$) using tensor-network or sparse simulators, with datasets where enumeration is infeasible but classical heuristics remain strong baselines (e.g. gene-expression data).
3. **Constraint-preserving ansätze** (XY / Dicke-state mixers) that remain inside the cardinality-$k$ subspace, avoiding the penalty term (Hadfield et al. 2019).
4. Better parameter initialisation / transfer, warm-starting, and CVaR-type objectives; systematic tuning of SPSA-type optimisers.
5. Richer QUBO objectives (conditional mutual information, interaction terms, classifier-aware relevance) and a **penalty-weight ablation**.
6. Nested cross-validation with proper significance testing across many datasets.

## 8. Final research conclusion
Q-Select shows that feature selection can be cast as a QUBO and solved with an *actual* QAOA circuit, with results verified against exact enumeration and compared fairly with classical selectors on identical data, splits and models. In this small, ideal-simulator setting QAOA recovers the exact optimum and yields competitive classifiers, but **offers no measurable advantage over classical solvers or even trivial sampling**, and the dominant factor in subset quality is the QUBO formulation rather than the optimiser. The project's value is the rigorous, reproducible pipeline and the honest controls; demonstrating a genuine quantum benefit would require much larger instances and real hardware.
"""))
    return c

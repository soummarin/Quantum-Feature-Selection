from nb_common import SETUP
from nb_tools import md, code


def cells():
    c = []
    c.append(md(r"""
# Notebook 04 — Experimental Comparison and Robustness
This notebook answers the central research question *experimentally*:

> Can QAOA-based combinatorial optimisation identify compact and informative feature subsets while maintaining competitive classification performance compared with classical feature selection methods?

It separates **two different questions**:
1. **Optimisation quality** — does QAOA solve the QUBO (compared with exact enumeration, simulated annealing, and *random-sampling controls*)?
2. **Downstream value** — are the selected subsets competitive for classification (compared with MI, RFE and an exhaustive wrapper search on the *same candidate pool*)?

**Protocol.** All selectors see only the training split and the same 8-feature pool; $k=4$ for every selector. Test data are used only for the final metrics. Robustness: depth $p$, optimiser, shots, initialisation, noise, and **10 different stratified splits** (seeds 0–9). Everything executed below is real; nothing is copied from elsewhere. *Quantum caveat:* all "QAOA" numbers come from a classical **simulator** (ideal unless stated), so runtimes are simulation costs, not hardware times, and no quantum advantage can be inferred.
"""))
    c.append(code(SETUP))
    c.append(code(r"""
import time, json
from src.experiment import prepare_problem, select_all_methods, evaluate_methods, DEFAULT_CFG
from src.qaoa_optimizer import run_qaoa, ising_scale
from src.qubo_model import *
from src.sweeps import *
from src.evaluation import jaccard, mean_pairwise_jaccard, selection_frequency, MODEL_NAMES
T0 = time.perf_counter()
prob = prepare_problem(SEED); qubo, names, k, cfg = prob["qubo"], prob["pool"], prob["cfg"]["k"], prob["cfg"]
E = qubo.all_energies(); bf = qubo.brute_force(); n = qubo.n
print("configuration:", {kk: vv for kk, vv in cfg.items()})
print("candidate pool:", names)
"""))
    c.append(md("## A. Main split (seed 42): every selector on the same pool"))
    c.append(code(r"""
sel = select_all_methods(prob)
sumA = pd.DataFrame([{"method": m, "features": ", ".join(s["features"]), "n_features": len(s["features"]), "QUBO energy": round(s["qubo_energy"], 4),
                      "optimal for QUBO": bool(abs(s["qubo_energy"] - bf["energy"]) < 1e-9), "runtime_s": round(s["time"], 4)} for m, s in sel.items()])
sumA.to_csv(TABLES / "nb04_main_split_selections.csv", index=False); sumA
"""))
    c.append(code(r"""
dfA = evaluate_methods(prob, sel); dfA.to_csv(TABLES / "nb04_main_split_metrics.csv", index=False)
order_methods = ["QAOA", "QUBO-Exact", "QUBO-SA", "MI-top-k", "RFE", "Wrapper-Exhaustive", "Random", "All-pool", "All-30"]
print("Test-set ROC-AUC / F1 (main split; 114 test samples, so differences of ~1 sample are noise)")
pd.concat({"ROC-AUC": dfA.pivot(index="method", columns="model", values="roc_auc"), "F1": dfA.pivot(index="method", columns="model", values="f1")}, axis=1).loc[order_methods].round(4)
"""))
    c.append(md(r"""
## B. Effect of QAOA depth $p$ (COBYLA, 10 random initialisations each, ideal simulator, exact-expectation objective)
Metrics (all computed from the final parameters of one run):
* **gap closed** $=(\langle E\rangle_{\text{uniform}}-\langle E\rangle_{\text{QAOA}})/(\langle E\rangle_{\text{uniform}}-E_{\min})$: 0 = no better than uniform superposition, 1 = ground state. (The classical "approximation ratio" is also saved but is inflated here, see Notebook 03.)
* $P(\text{opt})$: probability that one measurement returns the exact optimum; the uniform value is $1/2^n$.
* $P(\text{feasible})$: probability of a bitstring with exactly $k$ ones.
"""))
    c.append(code(r"""
dfd = depth_sweep(qubo, depths=(1, 2, 3, 4, 5), seeds=range(10)); dfd.to_csv(TABLES / "nb04_depth_sweep.csv", index=False)
p_unif = uniform_hit_probability(qubo); p_unif_feas = feasible_uniform_hit_probability(qubo, k)
g = dfd.groupby("p").agg(gap_closed=("gap_closed", "mean"), gap_std=("gap_closed", "std"), p_opt=("p_optimum", "mean"), p_opt_std=("p_optimum", "std"),
                         p_feasible=("p_feasible", "mean"), approx_ratio=("approx_ratio", "mean"), evals=("n_evals", "mean"), runtime_s=("runtime", "mean")).round(4)
print(f"controls: uniform random P(opt) = {p_unif:.4f}; uniform over feasible (|x|=k) subsets P(opt) = {p_unif_feas:.4f}; uniform P(feasible) = {(qubo.all_bitstrings().sum(1) == k).mean():.4f}")
g
"""))
    c.append(code(r"""
fig, axs = plt.subplots(1, 3, figsize=(14, 4))
axs[0].errorbar(g.index, g.gap_closed, g.gap_std, marker="o", capsize=3, color="#7b3fe4"); axs[0].set_ylabel("gap closed (0 = uniform, 1 = optimum)"); axs[0].set_title("Energy gap closed vs depth")
axs[1].errorbar(g.index, g.p_opt, g.p_opt_std, marker="o", capsize=3, color="#7b3fe4", label="QAOA")
axs[1].axhline(p_unif, color="k", ls=":", label="uniform random (1/2^n)"); axs[1].axhline(p_unif_feas, color="#2a9d8f", ls="--", label="uniform over feasible subsets (1/70)")
axs[1].set_ylabel("P(measure exact optimum)"); axs[1].set_title("Optimum probability vs depth"); axs[1].legend(fontsize=8)
axs[2].plot(g.index, g.p_feasible, marker="o", color="#7b3fe4", label="QAOA"); axs[2].axhline((qubo.all_bitstrings().sum(1) == k).mean(), color="k", ls=":", label="uniform random")
axs[2].set_ylabel("P(cardinality = k)"); axs[2].set_title("Constraint satisfaction vs depth"); axs[2].legend(fontsize=8)
for a in axs: a.set_xlabel("QAOA depth p"); a.set_xticks(g.index)
fig.tight_layout(); viz.save(fig, "04_depth_sweep.png"); plt.show()
"""))
    c.append(md("## C. Classical optimiser comparison ($p=3$, 10 seeds, ≤300 objective evaluations each)"))
    c.append(code(r"""
dfo = optimizer_sweep(qubo, p=3, seeds=range(10)); dfo.to_csv(TABLES / "nb04_optimizer_sweep.csv", index=False)
go = dfo.groupby("optimizer").agg(gap_closed=("gap_closed", "mean"), gap_std=("gap_closed", "std"), p_opt=("p_optimum", "mean"), p_feasible=("p_feasible", "mean"),
                                  evals=("n_evals", "mean"), runtime_s=("runtime", "mean")).round(4)
fig, axs = plt.subplots(1, 3, figsize=(13, 3.8))
axs[0].bar(go.index, go.gap_closed, yerr=go.gap_std, capsize=3, color="#7b3fe4"); axs[0].set_ylabel("gap closed"); axs[0].set_title("Solution quality")
axs[1].bar(go.index, go.evals, color="#457b9d"); axs[1].set_ylabel("circuit evaluations"); axs[1].set_title("Evaluations used")
axs[2].bar(go.index, go.runtime_s, color="#e76f51"); axs[2].set_ylabel("simulation time (s)"); axs[2].set_title("Wall-clock (simulator)")
for a in axs: plt.setp(a.get_xticklabels(), rotation=20)
fig.tight_layout(); viz.save(fig, "04_optimizer_comparison.png"); plt.show(); go
"""))
    c.append(md("## D. Initialisation: random vs deterministic linear-ramp (Trotterised-annealing-style) start"))
    c.append(code(r"""
dfr = depth_sweep(qubo, depths=(1, 2, 3, 4, 5), seeds=[0], init="linear_ramp")
cmp_init = pd.DataFrame({"random (mean of 10)": dfd.groupby("p").gap_closed.mean(), "random (best of 10)": dfd.groupby("p").gap_closed.max(),
                         "random (worst of 10)": dfd.groupby("p").gap_closed.min(), "linear ramp": dfr.set_index("p").gap_closed}).round(4)
cmp_init.index.name = "p (metric: gap closed)"; cmp_init.to_csv(TABLES / "nb04_init_comparison.csv"); cmp_init
"""))
    c.append(md("## E. Number of measurement shots in the optimisation loop\nHere the optimiser only sees a *sampled* energy estimate (shot noise), as on hardware. `exact` = infinite shots. `found optimum` is judged from 1 024 final measurements."))
    c.append(code(r"""
dfs = shots_sweep(qubo, shot_list=(32, 128, 512, 2048, None), p=3, seeds=range(10)); dfs.to_csv(TABLES / "nb04_shots_sweep.csv", index=False)
gs_ = dfs.groupby("shots", sort=False).agg(gap_closed=("gap_closed", "mean"), gap_std=("gap_closed", "std"), p_opt=("p_optimum", "mean"),
                                           found_optimum_rate=("found_optimum", "mean"), runtime_s=("runtime", "mean")).round(4)
fig, axs = plt.subplots(1, 2, figsize=(10, 3.8))
axs[0].bar(gs_.index.astype(str), gs_.gap_closed, yerr=gs_.gap_std, capsize=3, color="#7b3fe4"); axs[0].set_xlabel("shots per objective evaluation"); axs[0].set_ylabel("gap closed (exact <E> at final params)"); axs[0].set_title("Solution quality vs shot noise")
axs[1].bar(gs_.index.astype(str), gs_.p_opt, color="#2a9d8f"); axs[1].axhline(p_unif, color="k", ls=":", label="uniform 1/2^n"); axs[1].set_xlabel("shots per objective evaluation"); axs[1].set_ylabel("P(optimum)"); axs[1].set_title("Optimum probability"); axs[1].legend()
fig.tight_layout(); viz.save(fig, "04_shots_sweep.png"); plt.show(); gs_
"""))
    c.append(md(r"""
## F. Control: how many shots are needed, compared with trivial random samplers?
If we measure the final QAOA state $s$ times, the chance that *at least one* sample is the exact optimum is $1-(1-P_{\text{opt}})^s$. We compare with two trivial classical samplers that need no optimisation:
uniform random bitstrings ($P=1/256$) and uniform random **feasible** subsets ($P=1/\binom{8}{4}=1/70$). This is the check that decides whether "QAOA found the optimum" means anything.
"""))
    c.append(code(r"""
p_opt_list = dfd[dfd.p == 3].p_optimum.tolist()
budget = shot_budget_table(p_opt_list, p_unif, budgets=(1, 4, 16, 64, 256, 1024), p_feasible_uniform=p_unif_feas); budget.to_csv(TABLES / "nb04_shot_budget.csv", index=False)
fig, ax = plt.subplots(figsize=(7, 4))
ss = np.unique(np.round(np.logspace(0, 3.2, 40)).astype(int))
ax.plot(ss, [np.mean([success_within_shots(p, s) for p in p_opt_list]) for s in ss], color="#7b3fe4", lw=2, label="QAOA p=3 (mean of 10 seeds)")
ax.plot(ss, [success_within_shots(p_unif, s) for s in ss], "k:", lw=2, label="uniform random bitstrings")
ax.plot(ss, [success_within_shots(p_unif_feas, s) for s in ss], color="#2a9d8f", ls="--", lw=2, label="uniform random feasible subsets")
ax.set_xscale("log"); ax.set_xlabel("measurement budget s (shots / samples)"); ax.set_ylabel("P(exact optimum among s samples)"); ax.set_title("Shots-to-solution: QAOA vs trivial random samplers")
ax.legend(fontsize=8); viz.save(fig, "04_shots_to_solution.png"); plt.show()
print(f"mean QAOA p=3 P(opt) = {np.mean(p_opt_list):.4f} | uniform bitstrings {p_unif:.4f} | uniform feasible subsets {p_unif_feas:.4f}")
print(f"expected shots to see the optimum once: QAOA {1 / np.mean(p_opt_list):.0f} | uniform bitstrings {1 / p_unif:.0f} | uniform feasible subsets {1 / p_unif_feas:.0f}")
budget.round(4)
"""))
    c.append(md(r"""
## G. Noise (density-matrix simulation of a toy depolarizing + readout model)
Parameters are first optimised on the **ideal** simulator ($p=3$, five seeds) and then *executed* under noise strength $\varepsilon$: after every two-qubit gate both qubits depolarize with probability $\varepsilon$, after every single-qubit gate with $\varepsilon/10$, and each readout bit flips with probability $\varepsilon$. This is a **uniform toy model, not a calibrated device model**; with 140 gates at $p=3$ fully connected, even $\varepsilon=0.5\%$ per gate is already substantial. Noise-aware re-training is not attempted.
"""))
    c.append(code(r"""
t = time.perf_counter()
ideal_runs = [run_qaoa(qubo, p=3, optimizer="COBYLA", seed=s, maxiter=300) for s in range(5)]
dfn = noise_sweep(qubo, [r_["params"] for r_ in ideal_runs], p=3, levels=(0.0, 0.0005, 0.001, 0.002, 0.005, 0.01, 0.02), shots=1024)
dfn.to_csv(TABLES / "nb04_noise_sweep.csv", index=False)
gn = dfn.groupby("noise").agg(gap_closed=("gap_closed", "mean"), gap_std=("gap_closed", "std"), p_opt=("p_optimum", "mean"), p_feasible=("p_feasible", "mean"), found_opt_1024=("found_optimum", "mean")).round(4)
print(f"noise sweep took {time.perf_counter() - t:.1f}s"); gn
"""))
    c.append(code(r"""
fig, axs = plt.subplots(1, 3, figsize=(14, 3.9))
x = np.arange(len(gn)); lab = [f"{v:g}" for v in gn.index]
axs[0].errorbar(x, gn.gap_closed, gn.gap_std, marker="o", capsize=3, color="#7b3fe4"); axs[0].axhline(0, color="k", ls=":"); axs[0].set_ylabel("gap closed"); axs[0].set_title("Solution quality under noise")
axs[1].plot(x, gn.p_opt, marker="o", color="#7b3fe4"); axs[1].axhline(p_unif, color="k", ls=":", label="uniform 1/2^n"); axs[1].set_ylabel("P(optimum)"); axs[1].set_title("Optimum probability under noise"); axs[1].legend(fontsize=8)
axs[2].plot(x, gn.p_feasible, marker="o", color="#7b3fe4"); axs[2].axhline((qubo.all_bitstrings().sum(1) == k).mean(), color="k", ls=":", label="uniform"); axs[2].set_ylabel("P(cardinality = k)"); axs[2].set_title("Constraint satisfaction under noise"); axs[2].legend(fontsize=8)
for a in axs: a.set_xticks(x); a.set_xticklabels(lab); a.set_xlabel("two-qubit depolarizing error per gate (epsilon)")
fig.tight_layout(); viz.save(fig, "04_noise_robustness.png"); plt.show()
"""))
    c.append(md(r"""
## H. Ten different train/test splits: downstream performance, optimisation quality and subset stability
For each seed $s\in\{0,\dots,9\}$ **everything is recomputed from the new training split**: candidate pool, relevance/redundancy, QUBO, exact optimum, QAOA ($p=3$, COBYLA, 5 restarts, 1024 final shots), simulated annealing, MI-top-$k$, RFE and the exhaustive wrapper (best of the 70 subsets by 5-fold CV ROC-AUC with logistic regression, training data only). Metrics are computed on the corresponding test split.
"""))
    c.append(code(r"""
t = time.perf_counter(); metr, selrows, qinfo = [], [], []
for s in range(10):
    pr = prepare_problem(s); se = select_all_methods(pr); ev = evaluate_methods(pr, se); metr.append(ev)
    ex = set(se["QUBO-Exact"]["features"])
    for m, v in se.items():
        selrows.append(dict(seed=s, method=m, features=v["features"], n_features=len(v["features"]), qubo_energy=v["qubo_energy"], runtime_s=v["time"],
                            optimal_for_qubo=abs(v["qubo_energy"] - pr["qubo"].brute_force()["energy"]) < 1e-9, same_as_exact=set(v["features"]) == ex))
    q = se["QAOA"]["qaoa"]; qinfo.append(dict(seed=s, p_optimum=q["p_optimum"], gap_closed=q["gap_closed"], p_feasible=q["p_feasible"], found_optimum=q["found_optimum"],
                                              qaoa_best_energy=q["best_energy"], exact_energy=q["exact_energy"], restarts_evals=q["total_evals"]))
dfm, dfsel, dfq = pd.concat(metr, ignore_index=True), pd.DataFrame(selrows), pd.DataFrame(qinfo)
dfm.to_csv(TABLES / "nb04_multisplit_metrics.csv", index=False)
dfsel.assign(features=dfsel.features.map(lambda f: "; ".join(f))).to_csv(TABLES / "nb04_multisplit_selections.csv", index=False)
dfq.to_csv(TABLES / "nb04_multisplit_qaoa_quality.csv", index=False)
print(f"10 splits x 7 selectors x 3 models took {time.perf_counter() - t:.0f}s")
dfq.round(4)
"""))
    c.append(code(r"""
agg = dfm.groupby(["model", "method"])[["accuracy", "precision", "recall", "f1", "roc_auc", "n_features"]].agg(["mean", "std"])
agg.to_csv(TABLES / "nb04_multisplit_summary.csv")
def pm(model, metric):
    a = agg.loc[model][metric]; return (a["mean"].map("{:.3f}".format) + " ± " + a["std"].map("{:.3f}".format)).reindex(order_methods)
summary = pd.concat({f"{mdl} {met}": pm(mdl, met) for mdl in MODEL_NAMES for met in ("roc_auc", "f1")}, axis=1)
print("mean ± std over 10 splits (test set)"); summary
"""))
    c.append(code(r"""
for met, nm in (("roc_auc", "ROC-AUC"), ("f1", "F1-score")):
    fig = viz.grouped_bars(dfm, "method", met, "model", f"Downstream {nm} on held-out test data (mean ± std over 10 splits)", nm, order=order_methods,
                           hue_order=list(MODEL_NAMES), ylim=(0.85 if met == "f1" else 0.95, 1.0)); viz.save(fig, f"04_performance_{met}.png"); plt.show()
"""))
    c.append(code(r"""
nf = dfm[dfm.model == "LR"].groupby("method").n_features.agg(["mean", "std"]).reindex(order_methods)
fig, ax = plt.subplots(figsize=(7.5, 3.8)); ax.bar(nf.index, nf["mean"], yerr=nf["std"].fillna(0), color=[viz.PALETTE.get(m) for m in nf.index], capsize=2)
ax.set_ylabel("Number of selected features"); ax.set_title("Feature count by method (mean over 10 splits)"); plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
viz.save(fig, "04_feature_count.png"); plt.show()
print("QAOA subsets with cardinality != k:", int((dfsel[dfsel.method == "QAOA"].n_features != k).sum()), "of 10")
"""))
    c.append(code(r"""
rt = dfsel.groupby("method").runtime_s.agg(["mean", "std"]).reindex(order_methods[:7]); rt.to_csv(TABLES / "nb04_runtime_by_method.csv")
fig, ax = plt.subplots(figsize=(7.5, 4)); ax.bar(rt.index, rt["mean"], yerr=rt["std"], color=[viz.PALETTE.get(m) for m in rt.index], capsize=2); ax.set_yscale("log")
ax.set_ylabel("Selection runtime (s, log scale)"); ax.set_title("Selection runtime on a CPU (QAOA = 5 restarts on a simulator)"); plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
viz.save(fig, "04_runtime_comparison.png"); plt.show(); rt.round(4)
"""))
    c.append(md("### Optimisation quality of the selectors on the QUBO and agreement with the exact optimum"))
    c.append(code(r"""
oq = dfsel.groupby("method").agg(mean_QUBO_energy=("qubo_energy", "mean"), optimal_for_QUBO_rate=("optimal_for_qubo", "mean"), identical_to_exact_rate=("same_as_exact", "mean")).reindex(order_methods[:7]).round(3)
oq.to_csv(TABLES / "nb04_qubo_optimality.csv"); oq
"""))
    c.append(code(r"""
fig, axs = plt.subplots(1, 2, figsize=(11, 3.8)); xs = dfq.seed
axs[0].plot(xs, dfq.exact_energy, "ks-", label="exact optimum (enumeration)"); axs[0].plot(xs, dfq.qaoa_best_energy, "o--", color="#7b3fe4", label="QAOA best sampled")
axs[0].set_xlabel("split seed"); axs[0].set_ylabel("QUBO energy"); axs[0].set_title("QAOA vs exact optimum per split"); axs[0].legend(fontsize=8)
axs[1].bar(xs, dfq.p_optimum * 2 ** n, color="#7b3fe4"); axs[1].axhline(1, color="k", ls=":", label="uniform random"); axs[1].axhline(2 ** n / 70, color="#2a9d8f", ls="--", label="uniform over feasible subsets")
axs[1].set_xlabel("split seed"); axs[1].set_ylabel("enrichment P(opt) x 2^n"); axs[1].set_title("QAOA probability of the exact optimum, relative to uniform"); axs[1].legend(fontsize=8)
fig.tight_layout(); viz.save(fig, "04_qaoa_vs_exact_splits.png"); plt.show()
"""))
    c.append(md(r"""
### Stability of the selected subsets
Two different sources of variability: (i) **data resampling** (10 different splits — pools and QUBOs change) and (ii) **QAOA run-to-run randomness** on a *fixed* problem (random initialisation + shot noise), measured with 20 single-restart runs on the main split.
Stability is the mean pairwise Jaccard index $J(A,B)=|A\cap B|/|A\cup B|$ (1 = identical subsets).
"""))
    c.append(code(r"""
stab = {m: mean_pairwise_jaccard(list(dfsel[dfsel.method == m].features)) for m in order_methods[:7]}
runs20 = [run_qaoa(qubo, p=3, optimizer="COBYLA", seed=100 + s, maxiter=300) for s in range(20)]
sub20 = [tuple(selected_features(r_["best_x"], names)) for r_ in runs20]
stab_tbl = pd.DataFrame({"Jaccard across 10 data splits": pd.Series(stab)}).round(3)
stab_tbl.loc["QAOA", "Jaccard across 20 QAOA seeds (fixed split)"] = round(mean_pairwise_jaccard(sub20), 3)
stab_tbl.loc["QAOA", "fraction of 20 seeds returning the exact optimum"] = float(np.mean([r_["found_optimum"] for r_ in runs20]))
stab_tbl.to_csv(TABLES / "nb04_stability.csv"); print("QAOA: distinct subsets over 20 seeds:", len(set(sub20)))
stab_tbl
"""))
    c.append(code(r"""
freq = pd.DataFrame({m: selection_frequency(list(dfsel[dfsel.method == m].features)) for m in order_methods[:7]}).fillna(0).T
freq = freq[freq.sum().sort_values(ascending=False).index[:14]]; freq.to_csv(TABLES / "nb04_selection_frequency.csv")
fig = viz.stability_heatmap(freq, "Selection frequency of each feature over 10 train/test splits"); viz.save(fig, "04_selection_frequency.png"); plt.show()
fig, ax = plt.subplots(figsize=(7.5, 3.6)); ax.bar(list(stab), list(stab.values()), color=[viz.PALETTE.get(m) for m in stab]); ax.set_ylim(0, 1); ax.set_ylabel("mean pairwise Jaccard (10 splits)")
ax.set_title("Subset stability across data splits"); plt.setp(ax.get_xticklabels(), rotation=30, ha="right"); viz.save(fig, "04_feature_stability.png"); plt.show()
"""))
    c.append(md(r"""
### Paired comparison: QAOA minus each other selector (test ROC-AUC per split)
`sign_test_p` is a two-sided exact sign test on the non-tied splits. **Caveats:** only 10 splits; the splits share data (training sets overlap), so they are not independent; 24 comparisons are shown without multiplicity correction. Treat p-values as descriptive, not as confirmatory evidence.
"""))
    c.append(code(r"""
from scipy.stats import binomtest
rows = []
for mdl in MODEL_NAMES:
    pv = dfm[dfm.model == mdl].pivot(index="seed", columns="method", values="roc_auc")
    for m in ("QUBO-Exact", "QUBO-SA", "MI-top-k", "RFE", "Wrapper-Exhaustive", "Random", "All-pool", "All-30"):
        d = pv["QAOA"] - pv[m]; rows.append(dict(model=mdl, versus=m, mean_diff=d.mean(), std_diff=d.std(), splits_QAOA_better=int((d > 1e-12).sum()), splits_worse=int((d < -1e-12).sum()), splits_tied=int((d.abs() <= 1e-12).sum()),
                         sign_test_p=(binomtest(int((d > 1e-12).sum()), int((d.abs() > 1e-12).sum()), 0.5).pvalue if (d.abs() > 1e-12).sum() > 0 else np.nan)))
paired = pd.DataFrame(rows).round(4); paired.to_csv(TABLES / "nb04_paired_comparison.csv", index=False); paired
"""))
    c.append(md("## I. Runtime and scaling: what does simulation cost?"))
    c.append(code(r"""
sc = scaling_benchmark(ns=(6, 8, 10, 12, 14), p=3, reps=3); sc.to_csv(TABLES / "nb04_simulation_scaling.csv", index=False)
mem_n = np.arange(4, 31)
fig, axs = plt.subplots(1, 2, figsize=(12, 4))
axs[0].semilogy(sc.n_qubits, sc.sim_eval_s, "o-", color="#7b3fe4", label="one QAOA objective evaluation (state-vector sim., p=3)"); axs[0].semilogy(sc.n_qubits, sc.brute_force_s, "s-", color="#2a9d8f", label="exact enumeration of all 2^n energies")
axs[0].set_xlabel("n (qubits = candidate features)"); axs[0].set_ylabel("time (s)"); axs[0].set_title("Measured CPU time (1 core)"); axs[0].legend(fontsize=8)
axs[1].semilogy(mem_n, 2.0 ** mem_n * 16 / 2 ** 20, color="#7b3fe4", label="state vector (2^n complex128)"); axs[1].semilogy(mem_n, 4.0 ** mem_n * 16 / 2 ** 20, color="#e76f51", label="density matrix (4^n complex128, noise)")
axs[1].axhline(4 * 1024, color="gray", ls=":", label="4 GiB (this sandbox's RAM)"); axs[1].set_xlabel("n (qubits)"); axs[1].set_ylabel("memory (MiB)"); axs[1].set_title("Memory required to simulate the circuit"); axs[1].legend(fontsize=8)
fig.tight_layout(); viz.save(fig, "04_simulation_scaling.png"); plt.show(); sc.round(5)
"""))
    c.append(code(r"""
print(f"Notebook 04 total compute so far: {time.perf_counter() - T0:.0f}s")
"""))
    return c

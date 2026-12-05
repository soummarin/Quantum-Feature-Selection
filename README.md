# Q-Select — Hybrid Quantum-Classical Optimization for Intelligent Feature Selection

A self-contained research project that formulates **feature selection as a QUBO**, solves it with an **explicitly implemented QAOA circuit**, verifies it against **exact enumeration**, and compares it — on identical data, splits and classifiers — with **Mutual Information, RFE, an exhaustive wrapper search, simulated annealing and random baselines**.

> **Honest status summary (read first)**
> * QAOA is run on a **classical NumPy simulator** (gate-level state vector + density-matrix noise model). **Qiskit / Qiskit Aer were *not* available** in the environment where this project was built (no network, packages not installed), so **no result here was produced with Qiskit, Aer or quantum hardware.** An optional Qiskit builder is included (`src/qiskit_backend.py`) but it is **unexecuted/unvalidated**.
> * The notebooks were executed with a small custom executor (`scripts/nb_tools.py`), because Jupyter was not installed either. Outputs and figures in the `.ipynb` files are real execution outputs.
> * **No quantum advantage is claimed — none is demonstrated.** Control experiments show the problem is small enough that trivial random sampling nearly matches QAOA.

## 1. Overview
Q-Select asks which `k = 4` of 8 candidate features (pre-selected from the 30 WDBC features) maximise relevance to the diagnosis while minimising mutual redundancy, encodes this as an 8-variable QUBO, converts it to an Ising Hamiltonian, and minimises it with depth-`p` QAOA. Everything is CPU-only and runs in ≈ 3–4 minutes.

## 2. Motivation
Feature selection is a combinatorial problem (`2^n` subsets). QUBO/Ising encodings are the native input of quantum annealers and QAOA, so it is a natural testbed for quantum optimisation — but only an honest, controlled comparison tells whether the quantum route adds anything.

## 3. Research question
*Can QAOA-based combinatorial optimization identify compact and informative feature subsets while maintaining competitive classification performance compared with classical feature selection methods?*

## 4. Key objectives
Formulate + validate the QUBO · implement QAOA from gates · verify against exact optimum · study depth, optimiser, shots, initialisation, seeds, noise · compare with classical selectors under leakage-free evaluation · report limitations and controls.

## 5. Quantum computing background (short)
A state of *n* qubits is a vector of 2ⁿ amplitudes; Hadamards create the uniform superposition; QAOA alternates the **cost unitary** `e^{-iγH_C}` (phases proportional to the QUBO energy, built from `RZ`/`RZZ` gates) with a **mixer** `e^{-iβΣX_i}` (`RX` gates); angles `(γ, β)` are tuned by a classical optimiser to minimise ⟨H_C⟩; measuring yields bitstrings = candidate feature subsets. Details with equations: Notebook 03 and `docs/mathematical_formulation.md`.

## 6. Methodology
Dataset: Breast Cancer Wisconsin (Diagnostic), 569×30, malignant = positive class. Stratified 80/20 split (seed 42 for the main run; seeds 0–9 for robustness). All feature statistics, the candidate pool, the QUBO and all hyper-parameter decisions use **training data only**; scalers live inside `Pipeline`s. Candidate pool (30 → 8): rank by mutual information, greedily drop features with |r| ≥ 0.9 to an already-accepted one. Full description: `docs/methodology.md`.

## 7. QUBO formulation
`H(x) = −α Σ r_i x_i + β Σ_{i<j} C_ij x_i x_j + λ (Σ x_i − k)²`, `x_i ∈ {0,1}`, `r_i` = max-normalised mutual information, `C_ij` = |Pearson r|; `α=1, β=0.5, k=4`. Equivalent matrix form `xᵀQx + λk²` with `Q_ii = −αr_i + λ(1−2k)`, `Q_ij = (βC_ij + 2λ)/2`. **Penalty:** a proof (in the notebook/docs) shows that `λ > max(α·max r_i, β·max_i Σ_j C_ij)` guarantees every global minimiser has exactly *k* features; we use `λ = 1.1 ×` that bound (= 2.59). Validation: symmetric matrix; matrix energy = independent loop-based evaluator = Ising energy to ~1e-14 over all 256 bitstrings. Ising: `x = (1−z)/2`.

## 8. QAOA architecture
`|0⟩ⁿ → H⊗ⁿ → [ ∏RZ(2γh_i) ∏RZZ(2γJ_ij) ∏RX(2β) ]×p → measure`. Dense coupling ⇒ 28 `RZZ` per layer (140 gates at p = 3). Implemented in `src/qaoa_optimizer.py` as an explicit gate list executed on a state vector; verified against an independent single-diagonal-operator construction (agreement ~1e-17). Optimisers: COBYLA, Nelder–Mead, Powell (SciPy) and a hand-written SPSA; objective = exact ⟨H⟩ or a shot-sampled estimate. Noise: density-matrix simulation with per-gate depolarizing error + readout bit-flip (toy model).

## 9. Classical baselines (same 8-feature pool, k = 4)
Exact QUBO enumeration · simulated annealing on the QUBO · MI top-k · RFE (logistic regression) · exhaustive wrapper (best of 70 subsets by 5-fold CV ROC-AUC, training data only) · random subset; references: all 8 pool features, all 30 features. Downstream models: logistic regression, random forest, RBF-SVM.

## 10. Experimental setup
Main split (seed 42) + 10 independent splits (seeds 0–9) where *everything* (pool, QUBO, QAOA, baselines) is recomputed. QAOA: p = 3, COBYLA, ≤ 300 evaluations, 5 random restarts (best chosen by its own final objective), 1024 final shots. Sweeps: depth p = 1–5, 4 optimisers, shots 32–2048 + exact, random vs linear-ramp initialisation, 7 noise levels, 20 QAOA seeds for stability.

## 11. Results (all from executed notebooks; `results/`)
Mean over 10 splits × 3 classifiers (test set, positive = malignant); `results/tables/final_summary.csv`:

| Method | ROC-AUC | F1 | Recall | #features | Subset = exact QUBO optimum | Selection time (s, wall-clock; varies ±40 % between runs) |
|---|---|---|---|---|---|---|
| **QAOA (simulated)** | 0.9836 | 0.915 | 0.887 | 4 | 10/10 | 0.53 |
| Exact QUBO enumeration | 0.9836 | 0.915 | 0.887 | 4 | 10/10 | 0.0001 |
| QUBO simulated annealing | 0.9836 | 0.915 | 0.887 | 4 | 10/10 | 0.041 |
| MI top-k | 0.9805 | 0.900 | 0.877 | 4 | 0/10 | 0.019 |
| RFE | 0.9846 | 0.910 | 0.887 | 4 | 2/10 | 0.014 |
| Exhaustive wrapper | 0.9841 | 0.910 | 0.885 | 4 | 5/10 | 2.84 |
| Random 4-subset | 0.9679 | 0.879 | 0.861 | 4 | 0/10 | 0.0001 |
| All 8 pool features | 0.9879 | 0.923 | 0.902 | 8 | – | – |
| All 30 features | 0.9908 | 0.947 | 0.929 | 30 | – | – |

Key optimisation facts (p = 3): exact QUBO optimum on the main split = {worst radius, mean concave points, area error, worst texture}, found by QAOA; **P(one shot = optimum) = 0.0091** vs 0.0039 uniform bitstrings (×2.3) vs **0.0143 for uniform random feasible subsets** (QAOA is *lower*); energy gap closed ≈ 0.72 (p = 5: 0.74); P(optimum within 1024 shots) = 0.9999 (QAOA) vs 0.982 (uniform bitstrings). Optimiser comparison (gap closed): COBYLA 0.72, Nelder–Mead 0.78, Powell 0.78, **SPSA −1.30 (untuned; worse than uniform)**. Noise (ε per 2-qubit gate): gap closed 0.71 → 0.50 (ε = 1 %) → 0.35 (ε = 2 %). Subset stability (mean Jaccard over 10 splits): QAOA/exact 0.61, MI 0.76, RFE 0.56, wrapper 0.52, random 0.27; over 20 QAOA seeds on a fixed split: 1.0.
Figures: `results/figures/` (26 PNGs, e.g. `03_qaoa_circuit_p1.png`, `03_qaoa_convergence.png`, `04_performance_roc_auc.png`, `04_shots_to_solution.png`, `05_summary_overview.png`).

## 12. Interpretation
QAOA recovers the exact optimum and the resulting 4-feature classifiers are competitive (within ≈ 0.4–0.7 pp ROC-AUC of using 8 or 30 features, differences vs RFE/wrapper ≈ 10⁻³ and mixed in sign). But identical results come from exact enumeration and annealing in a fraction of the time, trivial feasible-subset sampling has a higher per-shot hit rate, and a 1024-shot uniform random sampler almost always contains the optimum. The *formulation* (QUBO proxy objective) matters more than the solver. **This is not evidence of quantum advantage.**

## 13. Limitations
Simulator only (ideal + toy noise), not Qiskit/Aer, no hardware · only 8 variables · proxy objective with fixed α, β · conservative provable λ makes the energy range (≈45) dwarf the optimum gap (≈0.05) · one dataset, 10 overlapping resamplings, 114-sample test sets, no multiplicity correction · SPSA untuned; SA tuned on training-side energies of splits 0–4 · differences < 0.5 pp are within noise · runtimes are CPU-simulation times and say nothing about hardware. See Notebook 05 for the full discussion.

## 14. Installation
```bash
python -m venv .venv && source .venv/bin/activate      # optional
pip install -r requirements.txt
```
Verified environment: Python 3.12.3, numpy 2.5.4, scipy 1.18.1, pandas 3.0.6, scikit-learn 1.9.1, matplotlib 3.11.2, seaborn 0.13.2. (Lower bounds in `requirements.txt` are untested.) For the optional Qiskit cross-check: `pip install qiskit`.

## 15. How to run
```bash
python -m unittest discover -s tests -t . -v      # 38 tests (37 pass, 1 Qiskit test skips if Qiskit absent)
bash scripts/run_all.sh                           # tests + regenerate & execute all 5 notebooks + verify  (~4 min, 1 CPU core)
cd scripts && python build_notebooks.py --execute nb04     # re-run a single notebook
```
The `.ipynb` files are generated from `scripts/nb0X.py` and executed with `scripts/nb_tools.py` (a minimal cell executor; this is how the shipped outputs were made). You may also open them in Jupyter (`jupyter nbconvert --execute --inplace notebooks/*.ipynb`) — **this path was not tested by the author**. Run order: 01 → 02 → 03 → 04 → 05 (05 reads tables written by 04; each notebook is otherwise independent). Experiments are seeded and reproducible: re-running reproduced every scientific number bit-for-bit (only wall-clock times differ).

## 16. Project structure
```
Q-Select/
├── README.md  requirements.txt  LICENSE  .gitignore
├── data/README.md                      # dataset documentation (no data files needed)
├── notebooks/01…05_*.ipynb             # executed, with outputs
├── src/  data_loader · preprocessing · feature_selection · qubo_model · qaoa_optimizer
│         classical_baselines · evaluation · experiment · sweeps · visualization · qiskit_backend(optional, unvalidated)
├── tests/  test_qubo.py · test_qaoa.py · test_evaluation.py
├── scripts/ nb_tools.py · nb_common.py · nb01…05.py · build_notebooks.py · verify_project.py · run_all.sh
├── results/ figures/ (26 PNG) · tables/ (30 CSV) · experiment_logs/ (unit_tests.log, notebook_execution.json, nb03_main_qaoa_run.json)
└── docs/ methodology.md · mathematical_formulation.md · technical_report.md
```

## 17. Technologies
Python 3.12 · NumPy · SciPy · scikit-learn · pandas · matplotlib · seaborn · `unittest`. (Qiskit: optional adapter only, not used for results.)

## 18. References
1. E. Farhi, J. Goldstone, S. Gutmann, "A Quantum Approximate Optimization Algorithm", arXiv:1411.4028 (2014).
2. S. Hadfield, Z. Wang, B. O'Gorman, E. G. Rieffel, D. Venturelli, R. Biswas, "From the Quantum Approximate Optimization Algorithm to a Quantum Alternating Operator Ansatz", *Algorithms* 12(2):34 (2019).
3. L. Zhou, S.-T. Wang, S. Choi, H. Pichler, M. D. Lukin, "Quantum Approximate Optimization Algorithm: Performance, Mechanism, and Implementation on Near-Term Devices", *Phys. Rev. X* 10, 021067 (2020).
4. A. Lucas, "Ising formulations of many NP problems", *Frontiers in Physics* 2:5 (2014).
5. G. Kochenberger et al., "The unconstrained binary quadratic programming problem: a survey", *J. Comb. Optim.* 28, 58–81 (2014).
6. H. Peng, F. Long, C. Ding, "Feature selection based on mutual information: criteria of max-dependency, max-relevance, and min-redundancy", *IEEE TPAMI* 27(8):1226–1238 (2005).
7. I. Guyon, J. Weston, S. Barnhill, V. Vapnik, "Gene selection for cancer classification using support vector machines", *Machine Learning* 46:389–422 (2002).
8. A. Kraskov, H. Stögbauer, P. Grassberger, "Estimating mutual information", *Phys. Rev. E* 69, 066138 (2004).
9. S. Mücke, R. Heese, S. Müller, M. Wolter, N. Piatkowski, "Feature selection on quantum computers", *Quantum Machine Intelligence* 5, 11 (2023).
10. J. C. Spall, "Multivariate stochastic approximation using a simultaneous perturbation gradient approximation", *IEEE Trans. Automatic Control* 37(3):332–341 (1992).
11. W. N. Street, W. H. Wolberg, O. L. Mangasarian, "Nuclear feature extraction for breast tumor diagnosis", *Proc. SPIE* 1905, 861–870 (1993); UCI repository page: https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic.
12. F. Pedregosa et al., "Scikit-learn: Machine Learning in Python", *JMLR* 12:2825–2830 (2011).
13. A. Javadi-Abhari et al., "Quantum computing with Qiskit", arXiv:2405.08810 (2024); Qiskit documentation: https://quantum.cloud.ibm.com/docs.
14. M. A. Nielsen, I. L. Chuang, *Quantum Computation and Quantum Information*, Cambridge University Press (2000).

*Please verify bibliographic details against the original sources before citing; they were written from the author's knowledge without network access to check them.*

# Q-Select: Hybrid Quantum-Classical Feature Selection with QUBO and QAOA — Technical Report

## Abstract
We formulate feature selection on the Breast Cancer Wisconsin (Diagnostic) dataset as an 8-variable QUBO (relevance − redundancy + cardinality penalty), implement the Quantum Approximate Optimization Algorithm as an explicit gate-level circuit simulated on a CPU, and compare it with exact enumeration, simulated annealing, mutual-information ranking, RFE, an exhaustive wrapper and random selection under leakage-free evaluation (10 stratified splits, 3 classifiers). Simulated QAOA (p = 3) returned the exact QUBO optimum in all 10 splits and the resulting 4-feature subsets reach mean test ROC-AUC 0.984 (vs 0.988 for the 8-feature pool and 0.991 for all 30 features). Control experiments show that these successes are not evidence of algorithmic merit at this problem size: the per-shot probability of the optimum under QAOA (0.9 %) is only 2.3× the uniform-random value and is below that of uniform sampling among feasible subsets (1.4 %); exact enumeration is ≈ 5×10³× and simulated annealing ≈ 13× cheaper in wall-clock time than the simulated QAOA selection. No quantum advantage is claimed.

## 1. Scope and environment disclosure
The project was generated in a sandbox with Python 3.12.3, NumPy 2.5.4, SciPy 1.18.1, pandas 3.0.6, scikit-learn 1.9.1, matplotlib 3.11.2, seaborn 0.13.2, **no network and no Qiskit, Qiskit Aer, Jupyter, nbformat or pytest**. Consequences: (i) QAOA is simulated by our own NumPy implementation (`src/qaoa_optimizer.py`), validated against an independent construction and analytic cases, **not** by Qiskit/Aer; (ii) `src/qiskit_backend.py` provides the identical circuit in Qiskit but was never executed (its cross-check test is skipped without Qiskit); (iii) notebooks were run by a custom executor (`scripts/nb_tools.py`); (iv) tests use `unittest`. Nothing was run on quantum hardware.

## 2. Problem and formulation
Given pool features `i = 1..8`, relevance `r_i` (training-set mutual information, max-normalised) and redundancy `C_ij = |ρ_ij|`, minimise `H(x) = −αΣ r_i x_i + βΣ_{i<j} C_ij x_i x_j + λ(Σ x_i − k)²` with `α=1, β=0.5, k=4`. A sufficient condition `λ > max(α max r, β max_i Σ_j C_ij)` guarantees cardinality-k optima (proof in `docs/mathematical_formulation.md`); we set `λ = 1.1×` that bound (2.585 on the main split). The QUBO was validated by three independent computations to ≈ 1e-14 over all 256 bitstrings (matrix form, loop-based definition, Ising form). Main-split exact optimum: energy −1.4839, {worst radius, mean concave points, area error, worst texture}; 70 of 256 bitstrings are feasible; the gap to the second-best energy is 0.053, while the energy range is 45.3 (dominated by infeasible strings).

## 3. QAOA implementation
Circuit: `H⊗8`, then p layers of `RZ(2γh_i)`, `RZZ(2γJ_ij)` (28 pairs, dense), `RX(2β)`; 140 gates at p = 3. Classical loop: SciPy COBYLA/Nelder–Mead/Powell or hand-written SPSA minimise ⟨H⟩ (exact, or estimated from a finite number of shots). The reported selection is the lowest-energy bitstring (≥ 1 feature) among 1024 final shots. A density-matrix simulator with depolarizing gate noise and readout error provides a noise study. Checks: normalisation; gate-level vs single-diagonal-operator probabilities (max diff 2e-17); zero-angle ⇒ uniform; single-qubit analytic case; depolarizing channel vs explicit Pauli-Kraus form.

## 4. Experimental design
See `docs/methodology.md`. Main split seed 42; robustness over seeds 0–9 recomputing pool, QUBO and all selectors from each training split; test data used only for final metrics.

## 5. Results
### 5.1 Downstream performance (mean over 10 splits and 3 classifiers; `results/tables/final_summary.csv`)
| Method | Accuracy | F1 | Recall | ROC-AUC (± std over splits) | #feat |
|---|---|---|---|---|---|
| QAOA = exact QUBO = SA | 0.939 | 0.915 | 0.887 | 0.9836 ± 0.010 | 4 |
| MI top-k | 0.928 | 0.900 | 0.877 | 0.9805 ± 0.011 | 4 |
| RFE | 0.936 | 0.910 | 0.887 | 0.9846 ± 0.008 | 4 |
| Exhaustive wrapper | 0.936 | 0.910 | 0.885 | 0.9841 ± 0.008 | 4 |
| Random 4-subset | 0.912 | 0.879 | 0.861 | 0.9679 ± 0.024 | 4 |
| All 8 pool features | 0.945 | 0.923 | 0.902 | 0.9879 ± 0.005 | 8 |
| All 30 features | 0.962 | 0.947 | 0.929 | 0.9908 ± 0.005 | 30 |

Paired per-split ROC-AUC differences (QAOA − other; `nb04_paired_comparison.csv`): vs RFE and wrapper |mean| ≤ 0.002 with mixed signs (ties in 2–5 of 10 splits); vs MI top-k +0.003/+0.001/+0.004 (LR/RF/SVM; exact sign-test p = 0.022/0.51/0.75, uncorrected); vs random +0.014 to +0.019; vs all 30 features −0.005 to −0.010. Because splits overlap and 24 comparisons are shown, p-values are descriptive only.

### 5.2 Optimisation quality
* QAOA's subset equals the exact optimum in 10/10 splits and in 20/20 seeds on the main split; SA also 10/10; RFE 2/10; wrapper 5/10; MI top-k 0/10 (`nb04_qubo_optimality.csv`). The wrapper's CV-optimal subset differs from the QUBO optimum in half the splits yet scores the same downstream — the QUBO proxy is adequate, not unique.
* Depth sweep (10 seeds each, ≤ 300 evaluations): gap closed 0.69, 0.70, 0.72, 0.73, 0.74 for p = 1…5; P(optimum) 0.0078 → 0.0098 (uniform: 0.0039; uniform over feasible subsets: 0.0143).
* Optimisers at p = 3 (gap closed): COBYLA 0.72, Nelder–Mead 0.78, Powell 0.78 (1480 evaluations), SPSA −1.30 (default untuned gains; worse than uniform).
* Initialisation: a deterministic linear-ramp start performs within the range of random starts (`nb04_init_comparison.csv`).
* Shots in the objective (32/128/512/2048/exact): gap closed 0.38/0.50/0.57/0.59/0.72.
* Noise (optimised ideal parameters executed noisily; ε per two-qubit gate): gap closed 0.71 (0), 0.60 (0.5 %), 0.50 (1 %), 0.35 (2 %); P(optimum) 0.0090 → 0.0053.
* **Controls:** P(optimum found within *s* samples) for s = 64: QAOA 0.44, uniform bitstrings 0.22, uniform feasible subsets 0.60; s = 1024: 0.9999, 0.982, 1.000.

### 5.3 Stability
Mean pairwise Jaccard across 10 data splits: QAOA/exact/SA 0.61, MI 0.76, RFE 0.56, wrapper 0.52, random 0.27. Across 20 QAOA seeds on a fixed split: 1.0 (one distinct subset) — a consequence of 1024 shots almost surely containing the optimum.

### 5.4 Cost
QAOA selection (5 restarts, simulator) 0.53 s vs exact enumeration 1×10⁻⁴ s, SA 0.041 s, MI 0.019 s, RFE 0.014 s, wrapper 2.84 s (values from the shipped `final_summary.csv`; wall-clock varies by tens of percent between runs on this shared machine). One p = 3 evaluation: 2.2 ms at n = 8, 158 ms at n = 14 (×72; an earlier run measured 0.8 ms and 70 ms), while exact enumeration of all 2ⁿ energies was roughly 9–22× cheaper than one simulated evaluation at the same n (timings vary between runs). State-vector memory 2ⁿ·16 B; density matrix 4ⁿ·16 B (4 GiB at n = 14).

## 6. Discussion
1. QAOA is a *valid* solver of the feature-selection QUBO at n = 8, and the subsets it returns are competitive classically. 2. The evidence does not support superiority: every alternative that optimises the same QUBO yields identical subsets, and trivial sampling is nearly as successful at 1024 shots. 3. Variational QAOA at low depth leaves ≈ 25–30 % of the energy gap open here, consistent with the general expectation that finite-p QAOA is an approximate method; the large penalty-induced energy range plausibly makes the problem harder. 4. The modelling choices (α, β, λ, proxy relevance/redundancy, pool construction) influence the selected subset more than the choice of solver (β sensitivity in Notebook 02). 5. Gate noise and shot noise reduce solution quality monotonically in our toy model; real hardware would additionally suffer routing overhead for the dense `H_C`.

## 7. Limitations
Simulator only; Qiskit path unvalidated; n = 8; one dataset; 10 overlapping splits and 114-sample test sets; uncorrected multiple comparisons; limited tuning of SA/SPSA; toy noise model; proxy objective with a priori α, β; the conservative λ. See Notebook 05.

## 8. Future work
Run with Qiskit Aer/hardware; larger pools with approximate simulators; constraint-preserving mixers (Hadfield et al. 2019); warm-starting, CVaR objectives, parameter transfer; penalty-weight ablation; richer relevance/redundancy measures; nested CV across datasets.

## 9. Reproducibility
Seeds fixed; a complete re-execution of all five notebooks reproduced all 30 result tables exactly except wall-clock columns. `bash scripts/run_all.sh` regenerates everything (~4 min, one CPU core).

## References
See the reference list in `README.md` (Farhi–Goldstone–Gutmann 2014; Hadfield et al. 2019; Zhou et al. 2020; Lucas 2014; Kochenberger et al. 2014; Peng et al. 2005; Guyon et al. 2002; Kraskov et al. 2004; Mücke et al. 2023; Spall 1992; Street et al. 1993; Pedregosa et al. 2011; Javadi-Abhari et al. 2024; Qiskit documentation https://quantum.cloud.ibm.com/docs). Details should be verified against the originals before citation.

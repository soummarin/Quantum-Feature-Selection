# Methodology

## Data and leakage control
1. Load WDBC (569×30); relabel malignant = 1.
2. Stratified 80/20 split with fixed seed **before** any analysis that informs a decision.
3. Training-only steps: EDA, mutual information, correlation, candidate pool, relevance/redundancy, QUBO construction, QAOA parameter optimisation, SA schedule, RFE, wrapper search (5-fold stratified CV inside the training set).
4. Test-only steps: final metrics. The test set never informs selection, tuning or restart choice (the best restart is chosen by QAOA's own final objective).
5. Scaling is a `StandardScaler` inside each `Pipeline` → fitted on the training fold only (also inside CV). Unit test: `test_scaler_fit_inside_pipeline`.

## Candidate pool (30 → 8)
Rank by kNN mutual information (`n_neighbors=3`); accept a feature only if |r| < 0.9 with all accepted ones; relax the threshold in 0.02 steps if fewer than 8 survive (not needed on the main split). **Why 8 qubits:** 2⁸ = 256 states make thousands of simulated evaluations cheap, the density-matrix noise model costs 4⁸ = 65 536 amplitudes (1 MiB), and C(8,4) = 70 feasible subsets are large enough for a non-trivial choice yet exactly verifiable. 6 would be nearly trivial; 10 would cost 16 MiB per density matrix and ≈ 16× more time.

## Selectors (all choose k = 4 inside the same pool)
QAOA (p = 3, COBYLA, 300 evals, 5 restarts, 1024 final shots; selection = lowest-QUBO-energy sampled bitstring with ≥ 1 feature) · exact QUBO enumeration · QUBO simulated annealing (single-bit flips, 8000 steps, T 3.0 → 0.1) · MI top-k · RFE with logistic regression · exhaustive wrapper (70 subsets, CV ROC-AUC of logistic regression) · random subset.

## Classifiers
Logistic regression (linear, convex, partner of RFE) · random forest, 200 trees (non-linear ensemble) · RBF-SVM (kernel method). Metrics: accuracy, precision, recall, F1, ROC-AUC (positive class = malignant).

## Experiments
A main split; B depth p = 1–5; C optimisers (COBYLA, Nelder–Mead, Powell, SPSA); D random vs linear-ramp init; E shot noise in the objective (32–2048 shots, exact); F random-sampling controls and shots-to-solution; G density-matrix noise sweep (7 levels, 5 parameter sets, parameters optimised noiselessly); H 10 full re-runs on different splits with stability (Jaccard), selection frequencies and paired differences (exact sign tests, uncorrected); I simulation scaling (n = 6–14 measured; memory extrapolated analytically).

## Reproducibility
Fixed seeds everywhere (`SEED = 42` plus per-run offsets). A full re-run of Notebooks 01–04 reproduced all scientific values bit-for-bit (verified for Notebook 03's table and for Notebook 04's paired-comparison table, whose values were identical before/after a re-execution); only wall-clock columns vary.

## Verification of the software
`python -m unittest discover -s tests -t .` — 38 tests (QUBO construction/evaluation, bit decoding, QUBO↔Ising equivalence, gate-list structure, normalisation, gate-level vs diagonal-operator equality, single-qubit analytic check, optimiser smoke tests, depolarizing channel vs Kraus operators, metrics on a hand-computed confusion matrix, leakage-related checks). `scripts/verify_project.py` checks that every notebook code cell executed without error.

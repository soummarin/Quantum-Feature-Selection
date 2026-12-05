# Mathematical formulation

## 1. QUBO
Variables `x ∈ {0,1}ⁿ` (`x_i = 1` ⇔ feature *i* selected). With relevance `r_i ∈ [0,1]` and redundancy `C_ij = |ρ_ij| ∈ [0,1]` (`C_ii := 0`):

$$H(x) = -\alpha\sum_i r_i x_i + \beta\sum_{i<j}C_{ij}x_ix_j + \lambda\Big(\sum_i x_i - k\Big)^2 .$$

Since `x_i² = x_i`: `(Σx_i − k)² = Σ_i (1−2k)x_i + 2Σ_{i<j}x_ix_j + k²`. Hence `H(x) = xᵀQx + λk²` with

$$Q_{ii} = -\alpha r_i + \lambda(1-2k),\qquad Q_{ij}=Q_{ji}=\tfrac12(\beta C_{ij}+2\lambda)\ (i\ne j).$$

(Check: `xᵀQx = Σ_i Q_ii x_i + 2Σ_{i<j}Q_ij x_ix_j`.) `src/qubo_model.build_feature_selection_qubo` implements this; `energy_direct` re-implements `H` from the definition with explicit loops, and the unit tests compare both over all bitstrings.

## 2. Critical examination
* **Bounded:** finite domain ⇒ bounded. The continuous relaxation is non-convex (the smallest eigenvalue of Q was −21.9 on the main instance).
* **Signs:** reward (−α), penalties (+β, +λ), all weights ≥ 0.
* **Constraint:** soft. *Claim:* if `λ > B := max(α·max_i r_i, β·max_i Σ_j C_ij)`, every global minimiser has `|x| = k`. *Proof.* Let `|x| = m ≠ k`. Flip one bit that moves `m` towards `k`. The penalty changes by `λ[(m∓1−k)² − (m−k)²]`, a decrease of `λ(2|m−k|−1) ≥ λ`. Removing feature *i* raises the relevance term by `α r_i ≤ α max r` and does not raise redundancy; adding feature *i* lowers the relevance term and raises redundancy by at most `β Σ_j C_ij ≤ β max_i Σ_j C_ij`. So the total change is ≤ `B − λ < 0`; `x` is not a minimiser. ∎ (`tests/test_qubo.py::test_sufficient_lambda_enforces_cardinality` checks it on 15 random instances × 3 values of k.)
  The bound is conservative: on the main instance `B = 2.35` while the empirical smallest working λ is ≈ 0.11.
* **Valid & symmetric Q:** `QUBO.is_valid()`.
* **Meaning:** an mRMR-type criterion (Peng et al. 2005) — univariate relevance + pairwise redundancy; not classifier-aware.

## 3. Ising form
With `x_i = (1 − z_i)/2`, `z_i = ±1` the eigenvalue of Pauli `Z_i` (`|0⟩ ↔ z=+1 ↔ x=0`), and `x_ix_j = (1 − z_i − z_j + z_iz_j)/4`:

$$H = c + \sum_i h_i z_i + \sum_{i<j}J_{ij}z_iz_j,\quad h_i = -\tfrac12 Q_{ii}-\tfrac12\sum_{j\ne i}Q_{ij},\ \ J_{ij}=\tfrac12 Q_{ij},\ \ c=\lambda k^2+\tfrac12\sum_iQ_{ii}+\tfrac12\sum_{i<j}Q_{ij}.$$

Cost Hamiltonian: `H_C = Σ h_i Z_i + Σ_{i<j} J_ij Z_iZ_j`; `⟨x|H_C|x⟩ = H(x) − c`.

## 4. QAOA
$$|\gamma,\beta\rangle=\prod_{l=p}^{1}e^{-i\beta_l H_M}e^{-i\gamma_l H_C}\,H^{\otimes n}|0\rangle^{\otimes n},\quad H_M=\sum_iX_i,\quad F_p=\langle\gamma,\beta|H_C|\gamma,\beta\rangle.$$

Gate decomposition (global phase dropped): `e^{−iγH_C} = ∏_i RZ_i(2γh_i) ∏_{i<j} RZZ_ij(2γJ_ij)`, `e^{−iβH_M} = ∏_i RX_i(2β)`, with `RZ(θ)=e^{−iθZ/2}`, `RZZ(θ)=e^{−iθ Z⊗Z/2}`, `RX(θ)=e^{−iθX/2}`. Born rule: `P(x)=|⟨x|ψ⟩|²`. Implementation convention: little-endian (qubit *i* = bit *i* of the basis-state index; bitstring labels print qubit n−1 on the left, as Qiskit does). For numerical conditioning, `h, J` are divided by `s = Σ|h_i| + Σ|J_ij|` inside the circuit only; reported energies are original QUBO energies.

## 5. Metrics defined in this project
* **Gap closed** `= (⟨E⟩_uniform − ⟨E⟩_QAOA)/(⟨E⟩_uniform − E_min)` (0 = uniform superposition, 1 = ground state).
* **Approximation ratio** `(E_max − ⟨E⟩)/(E_max − E_min)` is also stored but is inflated here (the uniform state already scores 0.867) because `E_max` is an extreme infeasible bitstring.
* **P(optimum)**, **P(feasible)** = probability mass on global minimisers / on cardinality-k strings.
* **Shots-to-solution** `1 − (1 − P_opt)^s` vs trivial samplers (`1/2ⁿ` and `1/C(n,k)`).
* **Jaccard** `J(A,B)=|A∩B|/|A∪B|` for subset stability.

## 6. Noise model (toy)
Single-qubit depolarizing channel `ρ → (1−p)ρ + (p/3)ΣσρσΣ = (1−4p/3)ρ + (4p/3)(I/2 ⊗ Tr_q ρ)`; applied to both qubits after each `RZZ` (strength ε) and to the target after each 1-qubit gate (ε/10); readout bit-flip ε. Verified against explicit Pauli-Kraus construction (`tests/test_qaoa.py`).

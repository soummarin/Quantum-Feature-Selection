from nb_common import SETUP
from nb_tools import md, code


def cells():
    c = []
    c.append(md(r"""
# Notebook 03 — QAOA Implementation
Build the **Quantum Approximate Optimization Algorithm** circuit for the QUBO of Notebook 02, optimise its parameters classically, measure, decode the bitstring and compare with the exact optimum.

> **Backend disclosure (read this).** The environment in which this project was generated had **no Qiskit / Qiskit Aer and no network access**, so they could not be installed.
> The QAOA circuit here is therefore executed on a **from-scratch, gate-level NumPy simulator** (`src/qaoa_optimizer.py`): an explicit list of `H`, `RZ`, `RZZ`, `RX` gates is applied to a $2^n$-amplitude state vector — it is a genuine QAOA circuit simulation, not a classical optimiser with a quantum label.
> `src/qiskit_backend.py` builds the *same* circuit with Qiskit; it is **not executed here** (its cross-check test is skipped until Qiskit is installed). Nothing in this notebook was run on Qiskit Aer or on quantum hardware.

## 1. Background
**Qubits and basis states.** A qubit state is $|\psi\rangle=a|0\rangle+b|1\rangle$, $|a|^2+|b|^2=1$. $n$ qubits span $2^n$ basis states $|x\rangle$, $x\in\{0,1\}^n$; a state is a vector of $2^n$ complex amplitudes. **Superposition**: $|+\rangle^{\otimes n}=2^{-n/2}\sum_x|x\rangle$ contains all bitstrings with equal amplitude.

**Gates used.** Hadamard $H$; rotations $R_X(\theta)=e^{-i\theta X/2}$, $R_Z(\theta)=e^{-i\theta Z/2}$ and the two-qubit $R_{ZZ}(\theta)=e^{-i\theta Z\otimes Z/2}$. **Measurement** in the computational basis returns bitstring $x$ with probability $|\langle x|\psi\rangle|^2$ (Born rule).

**QAOA** (Farhi, Goldstone, Gutmann 2014). With the cost Hamiltonian $H_C=\sum_ih_iZ_i+\sum_{i<j}J_{ij}Z_iZ_j$ (diagonal; eigenvalue on $|x\rangle$ = QUBO energy minus a constant) and the mixer $H_M=\sum_iX_i$:
$$
|\boldsymbol\gamma,\boldsymbol\beta\rangle=\prod_{l=p}^{1}\Big[e^{-i\beta_lH_M}e^{-i\gamma_lH_C}\Big]\,|+\rangle^{\otimes n},\qquad
F_p(\boldsymbol\gamma,\boldsymbol\beta)=\langle\boldsymbol\gamma,\boldsymbol\beta|H_C|\boldsymbol\gamma,\boldsymbol\beta\rangle .
$$
Gate decomposition: $e^{-i\gamma H_C}=\prod_iR_{Z_i}(2\gamma h_i)\prod_{i<j}R_{ZZ_{ij}}(2\gamma J_{ij})$ (up to a global phase) and $e^{-i\beta H_M}=\prod_iR_{X_i}(2\beta)$.
A **classical optimiser** adjusts the $2p$ angles to minimise $F_p$ (the *hybrid quantum-classical loop*: quantum circuit evaluates $F_p$, classical routine proposes new angles). After convergence, the circuit is **measured** many times; the lowest-energy sampled bitstring is the answer.
As $p\to\infty$ QAOA can approach the exact ground state (adiabatic limit), but at finite $p$ there is no guarantee that it finds it.

**Scaling convention.** We divide $h,J$ by the cheap classical quantity $s=\sum|h_i|+\sum|J_{ij}|$ so that $\gamma=O(1)$. This rescales $\gamma$ only; reported energies are always the original QUBO energies.
"""))
    c.append(code(SETUP))
    c.append(code(r"""
import platform, scipy, sklearn
from src.qiskit_backend import qiskit_available
print("python", platform.python_version(), "| numpy", np.__version__, "| scipy", scipy.__version__, "| scikit-learn", sklearn.__version__)
print("Qiskit available in this environment:", qiskit_available(), " -> backend used: NumPy gate-level simulator (src/qaoa_optimizer.py)")
from src.experiment import prepare_problem
from src.qubo_model import *
from src.qaoa_optimizer import *
prob = prepare_problem(SEED); qubo, names, cfg = prob["qubo"], prob["pool"], prob["cfg"]
n, k = qubo.n, cfg["k"]
h, J, const = to_ising(qubo); scale = ising_scale(h, J); hs = h / scale; Js = {a: b / scale for a, b in J.items()}
E = qubo.all_energies(); bf = qubo.brute_force(); card = qubo.all_bitstrings().sum(1)
print(f"n={n} qubits, k={k}, Ising scale s={scale:.3f}, exact optimum energy {bf['energy']:.4f} = {bitstring_label(bf['x'])} -> {selected_features(bf['x'], names)}")
"""))
    c.append(md("## 2. Circuit construction and visualisation\nThe diagram below is drawn from the **same gate list** that the simulator executes (depth $p=1$; $\\gamma=0.5,\\ \\beta=0.3$ as example angles)."))
    c.append(code(r"""
gates = build_qaoa_gates(n, hs, Js, [0.5], [0.3])
fig = viz.circuit_diagram(gates, n, title=f"QAOA circuit, p=1, n={n} qubits")
viz.save(fig, "03_qaoa_circuit_p1.png"); plt.show()
rows = []
for p in range(1, 6):
    g = build_qaoa_gates(n, hs, Js, [0.1] * p, [0.1] * p); names_g = [x[0] for x in g]
    rows.append(dict(p=p, H=names_g.count("H"), RZ=names_g.count("RZ"), RZZ=names_g.count("RZZ"), RX=names_g.count("RX"), total_gates=len(g), parameters=2 * p))
gate_tbl = pd.DataFrame(rows); gate_tbl.to_csv(TABLES / "nb03_gate_counts.csv", index=False); gate_tbl
"""))
    c.append(md(r"""
The cardinality penalty couples *every* pair of variables, so $H_C$ is a dense (fully connected) Ising model: $\binom{8}{2}=28$ $R_{ZZ}$ gates per layer. On real hardware with limited connectivity this would require SWAP routing and a much deeper circuit — one reason hardware results would be worse than this ideal simulation.

## 3. Correctness checks of the simulator
"""))
    c.append(code(r"""
rng = np.random.default_rng(0); params = rng.uniform(0, 1.5, 6); p = 3
st = run_gates(build_qaoa_gates(n, hs, Js, params[:p], params[p:]), n)
pg = qaoa_probs(params, n, hs, Js, p); pd_ = diagonal_qaoa_probs(params, n, hs, Js, p)
print("norm of state:", float(np.vdot(st, st).real))
print("max |P_gate-level - P_diagonal-operator|:", float(np.abs(pg - pd_).max()), "(two independent constructions of the same circuit)")
print("uniform superposition at zero angles:", bool(np.allclose(qaoa_probs(np.zeros(6), n, hs, Js, 3), 1 / 2 ** n)))
# Ising Hamiltonian eigenvalue = QUBO energy - const
Z = np.array([1 - 2 * ((np.arange(2 ** n) >> q) & 1) for q in range(n)], float)
HC = sum(h[q] * Z[q] for q in range(n)) + sum(v * Z[i] * Z[j] for (i, j), v in J.items())
print("max |diag(H_C) + const - QUBO energy|:", float(np.abs(HC + const - E).max()))
"""))
    c.append(md("## 4. The cost landscape at $p=1$\nExact expectation $F_1(\\gamma,\\beta)$ on a $60\\times60$ grid (3 600 circuit evaluations)."))
    c.append(code(r"""
gs, bs = np.linspace(0, 2 * np.pi, 60), np.linspace(0, np.pi, 60)
F = np.array([[qaoa_probs(np.array([g, b]), n, hs, Js, 1) @ E for g in gs] for b in bs])
iy, ix = np.unravel_index(F.argmin(), F.shape)
fig, ax = plt.subplots(figsize=(7, 4.5))
im = ax.pcolormesh(gs, bs, F, cmap="viridis", shading="auto"); plt.colorbar(im, label="<H> (QUBO energy)")
ax.plot(gs[ix], bs[iy], "r*", ms=14, label=f"grid minimum {F.min():.3f}"); ax.set_xlabel("gamma (cost angle)"); ax.set_ylabel("beta (mixer angle)")
ax.set_title("QAOA p=1 energy landscape"); ax.legend(); viz.save(fig, "03_p1_landscape.png"); plt.show()
print(f"grid minimum <H> = {F.min():.4f} | uniform-superposition value <H> = {E.mean():.4f} | exact minimum {E.min():.4f}")
"""))
    c.append(md(r"""
## 5. Hybrid optimisation: $p=3$, COBYLA, five random initialisations
COBYLA (Powell's derivative-free trust-region method) minimises the exact expectation $F_3$; each objective evaluation is one circuit execution (6 parameters, ≤300 evaluations).
Initial angles: $\gamma_l\sim U(0,\pi)$, $\beta_l\sim U(0,\pi/2)$. Selecting the best restart uses only the optimiser's own final objective — never the exact optimum or any test data.
"""))
    c.append(code(r"""
runs = [run_qaoa(qubo, p=3, optimizer="COBYLA", seed=SEED * 1000 + r, maxiter=300, final_shots=1024) for r in range(5)]
best_i = int(np.argmin([r_["final_objective"] for r_ in runs])); best = runs[best_i]
tbl = pd.DataFrame([{"restart": i, "final <H>": r_["expectation"], "approx_ratio": r_["approx_ratio"], "P(optimum)": r_["p_optimum"],
                     "P(feasible, |x|=k)": r_["p_feasible"], "best sampled E": r_["best_energy"], "found optimum": r_["found_optimum"],
                     "evaluations": r_["n_evals"], "runtime_s": r_["runtime"]} for i, r_ in enumerate(runs)]).round(4)
tbl.to_csv(TABLES / "nb03_restarts.csv", index=False)
print(f"selected restart: {best_i} (lowest final objective)")
tbl
"""))
    c.append(code(r"""
fig = viz.convergence_plot([r_["history"] for r_ in runs], bf["energy"], labels=[f"restart {i}" for i in range(5)],
                           title="QAOA (p=3, COBYLA) convergence: energy expectation vs circuit evaluations")
ax = fig.axes[0]; ax.axhline(E.mean(), color="gray", ls=":", label="uniform superposition <H>"); ax.set_ylim(bf["energy"] - 1, E.mean() + 2); ax.legend(fontsize=8)
viz.save(fig, "03_qaoa_convergence.png"); plt.show()
print("Fraction of the way from the uniform-state energy to the exact minimum reached by each restart:",
      [round(float((E.mean() - r_["expectation"]) / (E.mean() - E.min())), 3) for r_ in runs])
"""))
    c.append(md("## 6. Measurement analysis, decoding and comparison with exact enumeration"))
    c.append(code(r"""
probs, counts = best["probs"], best["counts"]; order = np.argsort(E)
fig = viz.probability_vs_energy(E, probs, k=k, card=card, title="QAOA (p=3) output distribution vs exact spectrum")
viz.save(fig, "03_qaoa_vs_exact.png"); plt.show()
top = np.argsort(-counts)[:10]
meas = pd.DataFrame({"bitstring": [bitstring_label(bits_from_index(i, n)) for i in top], "counts (of 1024)": counts[top], "QUBO energy": E[top].round(4),
                     "exact rank": [int(np.flatnonzero(order == i)[0]) + 1 for i in top], "cardinality": card[top]})
meas.to_csv(TABLES / "nb03_top_measured.csv", index=False); meas
"""))
    c.append(code(r"""
xq = best["best_x"]
cmp_ = pd.DataFrame({"method": ["Exact enumeration", "QAOA (best sampled bitstring)"], "bitstring": [bitstring_label(bf["x"]), bitstring_label(xq)],
                     "energy": [bf["energy"], best["best_energy"]], "features": [", ".join(selected_features(bf["x"], names)), ", ".join(selected_features(xq, names))]})
print(cmp_.to_string(index=False))
print()
print(f"P(measuring the exact optimum) = {best['p_optimum']:.4f}  vs uniform random 1/2^n = {1 / 2 ** n:.4f}  -> enrichment x{best['p_optimum'] * 2 ** n:.2f}")
print(f"P(feasible bitstring, |x|=k)   = {best['p_feasible']:.4f}  vs uniform random {(card == k).mean():.4f}")
print(f"approximation ratio (E_max - <E>) / (E_max - E_min) = {best['approx_ratio']:.4f}  -- NOTE: the *uniform state already scores* {(E.max() - E.mean()) / (E.max() - E.min()):.4f} because E_max is an extreme infeasible bitstring, so this ratio flatters any method")
print(f"gap closed (E_uniform - <E>) / (E_uniform - E_min) = {best['gap_closed']:.4f}   [0 = no better than uniform sampling, 1 = perfect]")
print(f"energy rank of the QAOA <H> expectation among all 256 bitstrings: {(E < best['expectation']).sum() + 1}")
import json; _ = (viz.LOG_DIR / "nb03_main_qaoa_run.json").write_text(json.dumps({"p": 3, "optimizer": "COBYLA", "params": best["params"].tolist(),
    "best_bitstring": bitstring_label(xq), "best_energy": best["best_energy"], "exact_energy": bf["energy"], "p_optimum": best["p_optimum"],
    "approx_ratio": best["approx_ratio"], "n_evals": best["n_evals"], "seed": best["seed"]}, indent=1))
"""))
    c.append(md(r"""
## 7. Interpretation
* The QAOA circuit **is** executed (explicit gates on a state vector) and the optimiser does reduce $\langle H\rangle$ far below the uniform-superposition value.
* The decoded bitstring is compared with the exact optimum above. The table of measured bitstrings shows *how* the probability mass is distributed — QAOA shifts probability mass towards low-energy, cardinality-$k$ bitstrings, but the mass is spread over many feasible bitstrings of quite different quality (the most frequently measured ones include exact ranks well beyond the top 10), not concentrated on the optimum.
* **Important caveat for the headline "found the optimum".** With only 256 basis states and 1024 shots, even *uniform random sampling* hits any given bitstring with probability $1-(1-1/256)^{1024}\approx98\,\%$. "QAOA's best sampled bitstring equals the exact optimum" is therefore weak evidence of algorithmic merit. The meaningful quantities are the **enrichment of $P(\text{optimum})$ over $1/2^n$**, the **gap closed** (the plain approximation ratio is inflated, see above), and the **shots needed** — analysed against a random-sampling control in Notebook 04.
"""))
    return c

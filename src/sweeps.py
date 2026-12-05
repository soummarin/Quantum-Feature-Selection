"""Robustness sweeps (depth, optimizer, shots, initialisation, noise, scaling).
Each function returns a tidy DataFrame; notebooks only plot / interpret."""
import time
import numpy as np
import pandas as pd
from .qaoa_optimizer import (run_qaoa, qaoa_probs, noisy_qaoa_probs, ising_scale, build_qaoa_gates,
                             summarize_result)
from .qubo_model import to_ising, build_feature_selection_qubo
from .qaoa_optimizer import _z_table  # noqa: F401  (kept for completeness)

ROW_KEYS = ("approx_ratio", "gap_closed", "p_optimum", "p_feasible", "found_optimum", "expectation", "best_energy",
            "exact_energy", "n_evals", "runtime", "best_index")


def _row(res, **tags):
    d = {k: res[k] for k in ROW_KEYS}
    d.update(tags)
    return d


def depth_sweep(qubo, depths=(1, 2, 3, 4, 5), seeds=range(10), optimizer="COBYLA", maxiter=300, init="random"):
    return pd.DataFrame([_row(run_qaoa(qubo, p=p, optimizer=optimizer, seed=s, maxiter=maxiter, init=init),
                              p=p, seed=s, optimizer=optimizer, init=init)
                         for p in depths for s in seeds])


def optimizer_sweep(qubo, optimizers=("COBYLA", "Nelder-Mead", "Powell", "SPSA"), p=3, seeds=range(10), maxiter=300):
    return pd.DataFrame([_row(run_qaoa(qubo, p=p, optimizer=o, seed=s, maxiter=maxiter), p=p, seed=s, optimizer=o)
                         for o in optimizers for s in seeds])


def shots_sweep(qubo, shot_list=(32, 128, 512, 2048, None), p=3, seeds=range(10), optimizer="COBYLA", maxiter=300):
    rows = []
    for sh in shot_list:
        for s in seeds:
            r = run_qaoa(qubo, p=p, optimizer=optimizer, seed=s, shots=sh, maxiter=maxiter)
            rows.append(_row(r, shots=("exact" if sh is None else sh), seed=s, p=p))
    return pd.DataFrame(rows)


def init_sweep(qubo, depths=(1, 2, 3, 4), seeds=range(10), optimizer="COBYLA", maxiter=300):
    return pd.concat([depth_sweep(qubo, depths, seeds, optimizer, maxiter, "random"),
                      depth_sweep(qubo, depths, [0], optimizer, maxiter, "linear_ramp")], ignore_index=True)


def noise_sweep(qubo, params_list, p, levels=(0.0, 0.0005, 0.001, 0.002, 0.005, 0.01, 0.02), shots=1024, seed=0):
    """Evaluate noiselessly-optimised parameters under a depolarizing + readout noise model."""
    n = qubo.n
    h, J, _ = to_ising(qubo)
    sc = ising_scale(h, J)
    hs, Js = h / sc, {k: v / sc for k, v in J.items()}
    E = qubo.all_energies()
    rng = np.random.default_rng(seed)
    rows = []
    for si, params in enumerate(params_list):
        for eps in levels:
            probs = noisy_qaoa_probs(np.asarray(params), n, hs, Js, p, noise=eps)
            counts = rng.multinomial(shots, probs)
            res = summarize_result(qubo, probs, counts, E, params, [], [], 0.0, dict(shots=None))
            rows.append(dict(param_set=si, noise=eps, **{k: res[k] for k in
                             ("approx_ratio", "gap_closed", "p_optimum", "p_feasible", "found_optimum", "expectation", "best_energy")}))
    return pd.DataFrame(rows)


def scaling_benchmark(ns=(6, 8, 10, 12, 14), p=3, reps=3, seed=0):
    """Wall-clock of one QAOA objective evaluation (simulator) vs vectorised brute force."""
    rng = np.random.default_rng(seed)
    rows = []
    for n in ns:
        r = rng.random(n)
        A = rng.random((n, n))
        C = (A + A.T) / 2
        q = build_feature_selection_qubo(r, C, n // 2, 1.0, 0.5, 2.0)
        h, J, _ = to_ising(q)
        sc = ising_scale(h, J)
        hs, Js = h / sc, {k: v / sc for k, v in J.items()}
        params = rng.uniform(0, 1, 2 * p)
        E = q.all_energies()
        t = time.perf_counter()
        for _ in range(reps):
            float(qaoa_probs(params, n, hs, Js, p) @ E)
        t_sim = (time.perf_counter() - t) / reps
        t = time.perf_counter()
        for _ in range(reps):
            q.brute_force()
        t_bf = (time.perf_counter() - t) / reps
        rows.append(dict(n_qubits=n, states=2 ** n, gates=len(build_qaoa_gates(n, hs, Js, [0.1] * p, [0.1] * p)),
                         sim_eval_s=t_sim, brute_force_s=t_bf,
                         statevector_MiB=2 ** n * 16 / 2 ** 20, density_matrix_MiB=4 ** n * 16 / 2 ** 20))
    return pd.DataFrame(rows)


def success_within_shots(p_hit, shots):
    """P(at least one of ``shots`` i.i.d. measurements is an optimal bitstring)."""
    return 1.0 - (1.0 - p_hit) ** shots


def uniform_hit_probability(qubo, tol=1e-9):
    """Probability that ONE uniformly random bitstring is a global minimiser (control)."""
    E = qubo.all_energies()
    return float((E <= E.min() + tol).sum() / len(E))


def feasible_uniform_hit_probability(qubo, k, tol=1e-9):
    """Control: P(hit a global minimiser) when sampling uniformly among the C(n,k)
    cardinality-k bitstrings (a trivial classical sampler that knows the constraint)."""
    E = qubo.all_energies()
    card = qubo.all_bitstrings().sum(1)
    feas = card == k
    return float(((E <= E.min() + tol) & feas).sum() / feas.sum())


def shot_budget_table(p_opt_list, p_uniform, budgets=(1, 4, 16, 64, 256, 1024), p_feasible_uniform=None):
    """Success-within-budget for QAOA (given final-parameter P(optimum)) vs uniform random sampling."""
    rows = []
    for b in budgets:
        q = [success_within_shots(p, b) for p in p_opt_list]
        row = dict(shots=b, qaoa_mean=float(np.mean(q)), qaoa_min=float(np.min(q)),
                   uniform_random=success_within_shots(p_uniform, b))
        if p_feasible_uniform is not None:
            row["uniform_feasible_only"] = success_within_shots(p_feasible_uniform, b)
        rows.append(row)
    return pd.DataFrame(rows)

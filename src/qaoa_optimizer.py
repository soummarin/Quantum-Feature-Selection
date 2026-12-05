"""QAOA implemented from scratch: gate-level state-vector + density-matrix simulation.

IMPORTANT: this is a *classical simulation* of a quantum circuit (NumPy). The circuit is
an explicit list of gates (H, RZ, RZZ, RX) that is executed on a 2^n amplitude vector -
it is not a classical optimiser relabelled as QAOA. Qiskit / Aer were not installable in
the development sandbox; see ``qiskit_backend.py`` for an (untested here) Qiskit builder
producing the same circuit.

Gate conventions: RZ(t)=exp(-i t Z/2), RZZ(t)=exp(-i t Z(x)Z/2), RX(t)=exp(-i t X/2).
QAOA layer l:  exp(-i gamma_l H_C) exp(-i beta_l H_M),  H_M = sum_i X_i,
with exp(-i gamma H_C) = prod_i RZ_i(2 gamma h_i) prod_{i<j} RZZ_ij(2 gamma J_ij)
(up to a global phase) and exp(-i beta H_M) = prod_i RX_i(2 beta).
"""
import time
import numpy as np
from scipy.optimize import minimize
from .qubo_model import to_ising, bits_from_index

OPTIMIZERS = ("COBYLA", "Nelder-Mead", "Powell", "SPSA")
_ZCACHE = {}


def _z_table(n):
    if n not in _ZCACHE:
        idx = np.arange(2 ** n)
        _ZCACHE[n] = np.array([1 - 2 * ((idx >> q) & 1) for q in range(n)], dtype=float)
    return _ZCACHE[n]


# --------------------------------------------------------------------------- circuit
def ising_scale(h, J):
    """Classical, cheap normaliser sum|h|+sum|J| so that gamma lives on an O(1) scale."""
    s = float(np.abs(h).sum() + sum(abs(v) for v in J.values()))
    return s if s > 0 else 1.0


def build_qaoa_gates(n, h, J, gammas, betas):
    """Ordered gate list of the depth-p QAOA circuit (initial state |0...0>)."""
    gates = [("H", q) for q in range(n)]
    for g, b in zip(gammas, betas):
        for q in range(n):
            if h[q] != 0:
                gates.append(("RZ", q, 2.0 * g * h[q]))
        for (i, j) in sorted(J):
            if J[(i, j)] != 0:
                gates.append(("RZZ", i, j, 2.0 * g * J[(i, j)]))
        for q in range(n):
            gates.append(("RX", q, 2.0 * b))
    return gates


def _apply_1q(state, q, U):
    s = state.reshape(-1, 2, 2 ** q)
    a, b = s[:, 0, :].copy(), s[:, 1, :].copy()
    s[:, 0, :] = U[0, 0] * a + U[0, 1] * b
    s[:, 1, :] = U[1, 0] * a + U[1, 1] * b


def _unitary(gate):
    name, t = gate[0], (gate[-1] if len(gate) > 1 else 0.0)
    if name == "H":
        return np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2)
    if name == "RX":
        c, s = np.cos(t / 2), -1j * np.sin(t / 2)
        return np.array([[c, s], [s, c]], dtype=complex)
    raise ValueError(name)


def run_gates(gates, n):
    """Execute a gate list on |0...0>; returns the final state vector."""
    Z = _z_table(n)
    state = np.zeros(2 ** n, dtype=complex)
    state[0] = 1.0
    for g in gates:
        name = g[0]
        if name in ("H", "RX"):
            _apply_1q(state, g[1], _unitary(g))
        elif name == "RZ":
            state *= np.exp(-0.5j * g[2] * Z[g[1]])
        elif name == "RZZ":
            state *= np.exp(-0.5j * g[3] * Z[g[1]] * Z[g[2]])
        else:
            raise ValueError(f"unknown gate {name}")
    return state


def qaoa_probs(params, n, h, J, p):
    gates = build_qaoa_gates(n, h, J, params[:p], params[p:])
    return np.abs(run_gates(gates, n)) ** 2


def diagonal_qaoa_probs(params, n, h, J, p):
    """Independent reference: apply exp(-i gamma H_C) as ONE diagonal operator
    (built from the Ising energies) instead of gate by gate. Used in tests."""
    Z = _z_table(n)
    diag = sum(h[q] * Z[q] for q in range(n)) + sum(v * Z[i] * Z[j] for (i, j), v in J.items())
    state = np.ones(2 ** n, dtype=complex) / np.sqrt(2 ** n)
    for l in range(p):
        state = state * np.exp(-1j * params[l] * diag)
        for q in range(n):
            _apply_1q(state, q, _unitary(("RX", q, 2 * params[p + l])))
    return np.abs(state) ** 2


# --------------------------------------------------------------------------- noise
def _apply_1q_rho(rho, q, U):
    def f(M):
        t = M.reshape(-1, 2, 2 ** q, M.shape[1])
        a, b = t[:, 0].copy(), t[:, 1].copy()
        t[:, 0] = U[0, 0] * a + U[0, 1] * b
        t[:, 1] = U[1, 0] * a + U[1, 1] * b
        return M
    M = f(rho.copy())
    return f(M.conj().T.copy())


def depolarize(rho, q, n, p):
    """Single-qubit depolarizing channel (total Pauli-error probability p) on qubit q."""
    lam = 4.0 * p / 3.0
    t = rho.reshape((2,) * (2 * n))
    ra, ca = n - 1 - q, 2 * n - 1 - q
    part = np.trace(t, axis1=ra, axis2=ca)
    out = (1 - lam) * t
    for a in (0, 1):
        idx = [slice(None)] * (2 * n)
        idx[ra], idx[ca] = a, a
        out[tuple(idx)] += (lam / 2.0) * part
    return out.reshape(rho.shape)


def noisy_qaoa_probs(params, n, h, J, p, noise=0.0, p1_ratio=0.1, readout=None):
    """Density-matrix simulation with a gate-level depolarizing model.

    After every two-qubit gate (RZZ) both qubits suffer depolarizing noise of strength
    ``noise``; after every single-qubit gate, strength ``noise * p1_ratio``. Measurement
    has a symmetric bit-flip error ``readout`` (default = ``noise``). This is a *toy,
    uniform* error model, not a calibrated model of any real device.
    """
    readout = noise if readout is None else readout
    Z = _z_table(n)
    gates = build_qaoa_gates(n, h, J, params[:p], params[p:])
    rho = np.zeros((2 ** n, 2 ** n), dtype=complex)
    rho[0, 0] = 1.0
    for g in gates:
        name = g[0]
        if name in ("H", "RX"):
            rho = _apply_1q_rho(rho, g[1], _unitary(g))
            qs, pe = [g[1]], noise * p1_ratio
        elif name == "RZ":
            ph = np.exp(-0.5j * g[2] * Z[g[1]])
            rho = rho * ph[:, None] * ph.conj()[None, :]
            qs, pe = [g[1]], noise * p1_ratio
        else:
            ph = np.exp(-0.5j * g[3] * Z[g[1]] * Z[g[2]])
            rho = rho * ph[:, None] * ph.conj()[None, :]
            qs, pe = [g[1], g[2]], noise
        if pe > 0:
            for q in qs:
                rho = depolarize(rho, q, n, pe)
    probs = np.clip(np.real(np.diag(rho)), 0, None)
    probs = probs / probs.sum()
    return apply_readout_error(probs, n, readout)


def apply_readout_error(probs, n, eps):
    if eps <= 0:
        return probs
    t = probs.reshape((2,) * n)
    for a in range(n):
        t = (1 - eps) * t + eps * np.flip(t, axis=a)
    return t.reshape(-1)


# --------------------------------------------------------------------------- optimisers
def _spsa(f, x0, maxiter, rng, a=0.3, c=0.15, A=10.0, alpha=0.602, gamma=0.101):
    x = np.array(x0, float)
    for k in range(max(1, maxiter // 2)):
        ak, ck = a / (k + 1 + A) ** alpha, c / (k + 1) ** gamma
        delta = rng.choice([-1.0, 1.0], size=x.size)
        g = (f(x + ck * delta) - f(x - ck * delta)) / (2 * ck) * (1.0 / delta)
        x = x - ak * g
    return x


def initial_params(p, rng, init="random"):
    if init == "random":
        return np.concatenate([rng.uniform(0, np.pi, p), rng.uniform(0, np.pi / 2, p)])
    if init == "linear_ramp":  # Trotterised-annealing style ramp (deterministic)
        frac = (np.arange(1, p + 1) - 0.5) / p
        return np.concatenate([0.8 * frac, 0.8 * (1 - frac)])
    raise ValueError(init)


# --------------------------------------------------------------------------- main driver
def run_qaoa(qubo, p=2, optimizer="COBYLA", seed=0, shots=None, maxiter=200,
             init="random", final_shots=1024, x0=None):
    """Run one QAOA optimisation (a single random initialisation).

    shots=None : the optimiser minimises the exact expectation <H> (ideal simulator).
    shots=int  : the objective is the sample mean of QUBO energies from ``shots`` shots
                 per evaluation (what real hardware would provide).
    After optimisation, ``final_shots`` measurements are taken at the final parameters and
    the lowest-QUBO-energy bitstring with >=1 selected feature is the QAOA selection.
    Analysis-only quantities (exact spectrum -> approximation ratio, P(optimum)) are
    computed from the exact enumeration and never fed back into the optimisation.
    """
    rng = np.random.default_rng(seed)
    n = qubo.n
    h, J, _ = to_ising(qubo)
    scale = ising_scale(h, J)
    hs, Js = h / scale, {k: v / scale for k, v in J.items()}
    E = qubo.all_energies()
    hist, hist_exact = [], []

    def objective(params):
        probs = qaoa_probs(params, n, hs, Js, p)
        exact = float(probs @ E)
        if shots is None:
            val = exact
        else:
            val = float(rng.multinomial(shots, probs / probs.sum()) @ E) / shots
        hist.append(val)
        hist_exact.append(exact)
        return val

    x0 = initial_params(p, rng, init) if x0 is None else np.asarray(x0, float)
    t0 = time.perf_counter()
    if optimizer == "SPSA":
        xf = _spsa(objective, x0, maxiter, rng)
    elif optimizer in ("COBYLA", "Nelder-Mead", "Powell"):
        xf = minimize(objective, x0, method=optimizer, options={"maxiter": maxiter}).x
    else:
        raise ValueError(f"unknown optimizer {optimizer}")
    runtime = time.perf_counter() - t0

    probs = qaoa_probs(xf, n, hs, Js, p)
    counts = rng.multinomial(final_shots, probs / probs.sum())
    return summarize_result(qubo, probs, counts, E, xf, hist, hist_exact, runtime,
                            dict(p=p, optimizer=optimizer, seed=seed, shots=shots, scale=scale,
                                 n_evals=len(hist)))


def summarize_result(qubo, probs, counts, E, params, hist, hist_exact, runtime, extra):
    n = qubo.n
    Emin, Emax = float(E.min()), float(E.max())
    exp_exact = float(probs @ E)
    opt_mask = E <= Emin + 1e-9
    sampled = np.flatnonzero(counts)
    card = qubo.all_bitstrings().sum(1)
    valid = [s for s in sampled if card[s] >= 1]
    best = int(min(valid, key=lambda s: E[s])) if valid else int(sampled[np.argmin(E[sampled])])
    k = qubo.meta.get("k")
    mean_sampled = float(counts @ E) / counts.sum()
    res = dict(extra)
    res.update(
        params=np.asarray(params), probs=probs, counts=counts, runtime=runtime,
        history=np.asarray(hist), history_exact=np.asarray(hist_exact),
        best_index=best, best_x=bits_from_index(best, n), best_energy=float(E[best]),
        expectation=exp_exact, mean_sampled_energy=mean_sampled,
        approx_ratio=(Emax - exp_exact) / (Emax - Emin) if Emax > Emin else 1.0,
        gap_closed=(float(E.mean()) - exp_exact) / (float(E.mean()) - Emin) if E.mean() > Emin else 1.0,
        p_optimum=float(probs[opt_mask].sum()),
        p_feasible=float(probs[card == k].sum()) if k is not None else np.nan,
        found_optimum=bool(E[best] <= Emin + 1e-9), exact_energy=Emin,
        final_objective=exp_exact if extra.get("shots") is None else mean_sampled,
    )
    return res


def run_qaoa_multistart(qubo, n_restarts=5, seed=0, **kw):
    """Several random initialisations; keep the one with the best *final objective*
    (a quantity the optimiser itself observes - no oracle knowledge of the optimum)."""
    runs = [run_qaoa(qubo, seed=seed * 1000 + r, **kw) for r in range(n_restarts)]
    best = min(runs, key=lambda d: d["final_objective"])
    best["restart_objectives"] = [d["final_objective"] for d in runs]
    best["total_runtime"] = sum(d["runtime"] for d in runs)
    best["total_evals"] = sum(d["n_evals"] for d in runs)
    return best

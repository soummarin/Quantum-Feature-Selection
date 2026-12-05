"""QUBO formulation of feature selection, Ising conversion and exact enumeration.

Conventions (used consistently across the whole project)
--------------------------------------------------------
* Variable x_i in {0,1}: x_i = 1  <=>  feature i is selected.
* Bit ordering is little-endian (same as Qiskit): basis-state index
  s = sum_i x_i 2^i, i.e. qubit i holds bit i. Bitstring *labels* are printed
  with qubit n-1 on the left (Qiskit style).
* Spin mapping: x_i = (1 - z_i)/2 with z_i = +/-1 the eigenvalue of Pauli Z_i,
  so |0> (z=+1) <-> x=0 and |1> (z=-1) <-> x=1.

Objective (minimised)
---------------------
  H(x) = -alpha * sum_i r_i x_i + beta * sum_{i<j} C_ij x_i x_j + lam * (sum_i x_i - k)^2
Using x_i^2 = x_i the QUBO is  H(x) = x^T Q x + offset  with
  Q_ii = -alpha r_i + lam (1 - 2k),   Q_ij = Q_ji = (beta C_ij + 2 lam)/2,   offset = lam k^2.
"""
from dataclasses import dataclass, field
import numpy as np


# --------------------------------------------------------------------------- bit helpers
def bits_from_index(idx, n):
    """Little-endian bit vector x (length n) of basis-state index ``idx``."""
    return np.array([(idx >> i) & 1 for i in range(n)], dtype=int)


def index_from_bits(x):
    return int(sum(int(b) << i for i, b in enumerate(x)))


def bitstring_label(x):
    """Qiskit-style label: qubit n-1 leftmost."""
    return "".join(str(int(b)) for b in reversed(list(x)))


def parse_bitstring(label):
    """Inverse of :func:`bitstring_label`."""
    return np.array([int(c) for c in reversed(label)], dtype=int)


def selected_features(x, names):
    return [names[i] for i, b in enumerate(x) if int(b) == 1]


# --------------------------------------------------------------------------- QUBO object
@dataclass
class QUBO:
    Q: np.ndarray                 # symmetric, x^T Q x form (linear terms on the diagonal)
    offset: float = 0.0
    names: list = None
    meta: dict = field(default_factory=dict)

    @property
    def n(self):
        return self.Q.shape[0]

    def is_valid(self, tol=1e-12):
        """Square, finite and symmetric."""
        return (self.Q.ndim == 2 and self.Q.shape[0] == self.Q.shape[1]
                and bool(np.all(np.isfinite(self.Q))) and np.allclose(self.Q, self.Q.T, atol=tol))

    def energy(self, x):
        x = np.asarray(x, dtype=float)
        return float(x @ self.Q @ x + self.offset)

    def all_bitstrings(self):
        """(2^n, n) array; row s is the little-endian bit vector of index s."""
        idx = np.arange(2 ** self.n)
        return ((idx[:, None] >> np.arange(self.n)) & 1).astype(int)

    def all_energies(self):
        X = self.all_bitstrings().astype(float)
        return np.einsum("ij,jk,ik->i", X, self.Q, X) + self.offset

    def brute_force(self, tol=1e-9):
        """Exact optimum by enumerating all 2^n bitstrings."""
        E = self.all_energies()
        i = int(np.argmin(E))
        ties = np.flatnonzero(E <= E[i] + tol)
        return {"index": i, "x": bits_from_index(i, self.n), "energy": float(E[i]),
                "minimizers": ties.tolist(), "energies": E,
                "worst_energy": float(E.max())}

    def best_with_cardinality(self, k):
        E = self.all_energies()
        card = self.all_bitstrings().sum(1)
        masked = np.where(card == k, E, np.inf)
        i = int(np.argmin(masked))
        return {"index": i, "x": bits_from_index(i, self.n), "energy": float(E[i])}


# --------------------------------------------------------------------------- construction
def build_feature_selection_qubo(r, C, k, alpha=1.0, beta=0.5, lam=2.0, names=None):
    r = np.asarray(r, float)
    C = np.asarray(C, float)
    n = len(r)
    assert C.shape == (n, n) and np.allclose(C, C.T), "C must be symmetric n x n"
    Cz = C.copy()
    np.fill_diagonal(Cz, 0.0)
    Q = (beta * Cz + 2.0 * lam * (1 - np.eye(n))) / 2.0
    Q[np.diag_indices(n)] = -alpha * r + lam * (1 - 2 * k)
    return QUBO(Q=Q, offset=lam * k ** 2, names=names,
                meta=dict(k=k, alpha=alpha, beta=beta, lam=lam))


def energy_direct(x, r, C, k, alpha, beta, lam):
    """Independent evaluator written straight from the *definition* of H(x)
    (no matrix algebra, explicit loops) - used to cross-check the QUBO matrix."""
    n = len(r)
    relevance = sum(r[i] * x[i] for i in range(n))
    redundancy = sum(C[i][j] * x[i] * x[j] for i in range(n) for j in range(i + 1, n))
    card = sum(x)
    return -alpha * relevance + beta * redundancy + lam * (card - k) ** 2


def sufficient_lambda(r, C, alpha=1.0, beta=0.5):
    """Penalty weight guaranteeing every global minimiser has cardinality k.

    Proof sketch: if |x| = m != k, flipping one bit towards k lowers the penalty by
    lam(2|m-k|-1) >= lam, while the relevance/redundancy part can rise by at most
    B = max( alpha*max_i r_i , beta*max_i sum_j C_ij ). Hence lam > B suffices.
    """
    r = np.asarray(r, float)
    C = np.asarray(C, float).copy()
    np.fill_diagonal(C, 0.0)
    return float(max(alpha * r.max(), beta * C.sum(1).max()))


def min_lambda_scan(r, C, k, alpha, beta, grid=None):
    """Empirical check: smallest lam on a grid whose exact optimum has cardinality k."""
    grid = np.linspace(0.0, 4.0, 81) if grid is None else grid
    for lam in grid:
        q = build_feature_selection_qubo(r, C, k, alpha, beta, lam)
        if int(q.brute_force()["x"].sum()) == k:
            return float(lam)
    return None


# --------------------------------------------------------------------------- Ising
def to_ising(qubo):
    """Convert QUBO to Ising: E(z) = const + sum_i h_i z_i + sum_{i<j} J_ij z_i z_j.

    From x_i = (1 - z_i)/2:
        x_i      = (1 - z_i)/2
        x_i x_j  = (1 - z_i - z_j + z_i z_j)/4
    =>  h_i = -Q_ii/2 - (1/2) sum_{j != i} Q_ij ,   J_ij = Q_ij / 2 (i<j),
        const = offset + sum_i Q_ii/2 + sum_{i<j} Q_ij/2 .
    Returns (h array, J dict {(i,j): value}, const).
    """
    Q, n = qubo.Q, qubo.n
    off_diag = Q - np.diag(np.diag(Q))
    h = -np.diag(Q) / 2.0 - off_diag.sum(1) / 2.0
    J = {(i, j): Q[i, j] / 2.0 for i in range(n) for j in range(i + 1, n)}
    const = qubo.offset + np.diag(Q).sum() / 2.0 + sum(Q[i, j] for (i, j) in J) / 2.0
    return h, J, float(const)


def ising_energy(h, J, const, z):
    z = np.asarray(z, float)
    return float(const + h @ z + sum(v * z[i] * z[j] for (i, j), v in J.items()))


def x_to_z(x):
    return 1 - 2 * np.asarray(x, int)

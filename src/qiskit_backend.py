"""OPTIONAL Qiskit builder for the same QAOA circuit.

STATUS: **NOT EXECUTED in the development sandbox** (Qiskit could not be installed there).
It is written against the stable circuit API (QuantumCircuit.h / rx / rz / rzz and
qiskit.quantum_info.Statevector). ``tests/test_qaoa.py::test_qiskit_crosscheck`` compares
it with the NumPy simulator and is automatically SKIPPED when Qiskit is absent. Run the
test locally after ``pip install qiskit`` to validate it.
"""
import numpy as np


def qiskit_available():
    try:
        import qiskit  # noqa: F401
        return True
    except Exception:
        return False


def build_qaoa_circuit(n, h, J, gammas, betas):
    from qiskit import QuantumCircuit
    qc = QuantumCircuit(n)
    qc.h(range(n))
    for g, b in zip(gammas, betas):
        for q in range(n):
            if h[q] != 0:
                qc.rz(2.0 * g * h[q], q)
        for (i, j) in sorted(J):
            if J[(i, j)] != 0:
                qc.rzz(2.0 * g * J[(i, j)], i, j)
        for q in range(n):
            qc.rx(2.0 * b, q)
    return qc


def qiskit_probs(n, h, J, gammas, betas):
    """Exact outcome probabilities (little-endian index, same as the NumPy simulator)."""
    from qiskit.quantum_info import Statevector
    qc = build_qaoa_circuit(n, h, J, gammas, betas)
    return np.asarray(Statevector(qc).probabilities())

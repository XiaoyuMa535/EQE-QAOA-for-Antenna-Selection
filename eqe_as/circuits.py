"""Qiskit circuits for the three variants and compiled-resource counting.

Bit/qubit convention: basis index bit i <-> qiskit qubit i (little-endian),
matching the simulators, so Statevector(circuit) == sim.state(params) up to a
global phase.

Cost layer exp(+i gamma s(z)), s = f/scale, is written in the Z basis
  s(z) = sum_S c_S prod_{i in S} Z_i,  c = WHT(s) / 2^m,
and implemented with PauliEvolutionGate (all terms commute -> exact).
"""
import numpy as np

from .mixer import brickwork_layers


# ----------------------------------------------------------------- Walsh
def walsh_z_coefficients(diag):
    """c_S for diag(z) = sum_S c_S (-1)^{popcount(z & S)}; index S is a bitmask."""
    c = np.asarray(diag, dtype=float).copy()
    n = len(c)
    h = 1
    while h < n:
        c = c.reshape(-1, 2, h)
        c = np.stack([c[:, 0] + c[:, 1], c[:, 0] - c[:, 1]], axis=1).reshape(-1)
        h *= 2
    return c / n


def z_terms(diag, tol=1e-12):
    """[(mask, coeff)] for non-identity Z strings with |coeff| > tol, and the constant."""
    c = walsh_z_coefficients(diag)
    terms = [(S, c[S]) for S in range(1, len(c)) if abs(c[S]) > tol]
    return terms, c[0]


def _z_label(mask, n):
    return "".join("Z" if (mask >> i) & 1 else "I" for i in reversed(range(n)))


def append_diagonal_phase(qc, qubits, diag, gamma, tol=1e-12):
    """Append exp(+i gamma diag(z)) on `qubits` (diag over 2^len(qubits) states)."""
    from qiskit.quantum_info import SparsePauliOp
    from qiskit.circuit.library import PauliEvolutionGate
    n = len(qubits)
    terms, const = z_terms(diag, tol)
    qc.global_phase += gamma * const
    if not terms:
        return qc
    op = SparsePauliOp([_z_label(S, n) for S, _ in terms], coeffs=[-c for _, c in terms])
    qc.append(PauliEvolutionGate(op, time=float(gamma)), list(qubits))
    return qc


# ----------------------------------------------------------------- Dicke
def dicke_circuit(N, L):
    """Deterministic Dicke-state preparation |D_L^N> (Baertschi & Eidenbenz, 2019).

    Uses split-and-cyclic-shift blocks with O(N L) gates.
    """
    from qiskit import QuantumCircuit
    qc = QuantumCircuit(N, name=f"Dicke({N},{L})")
    q = lambda pos: pos - 1            # paper position 1..N -> qubit index
    for j in range(N - L, N):          # |0^{N-L} 1^L>
        qc.x(j)

    def scs(n, k):
        # two-qubit block on positions (n-1, n)
        a, t = q(n - 1), q(n)
        qc.cx(a, t)
        qc.cry(2 * np.arccos(np.sqrt(1 / n)), t, a)
        qc.cx(a, t)
        for l in range(2, k + 1):     # three-qubit blocks
            a, mid, t = q(n - l), q(n - l + 1), q(n)
            qc.cx(a, t)
            qc.append(_ccry(2 * np.arccos(np.sqrt(l / n))), [t, mid, a])
            qc.cx(a, t)

    for n in range(N, L, -1):
        scs(n, L)
    for n in range(L, 1, -1):
        scs(n, n - 1)
    return qc


def _ccry(theta):
    from qiskit.circuit.library import RYGate
    return RYGate(theta).control(2)


# ---------------------------------------------------------------- circuits
def original_qaoa_circuit(N, L, edges, score_full, gammas, betas, measure=False,
                          ising=None, scale=1.0):
    """Original QAOA: Dicke state, cost layer, brickwork XY mixer.

    If `ising` = (const, h, J) of the pairwise cost is given, the cost layer
    uses RZ / RZZ gates (O(N^2) terms); otherwise the full diagonal
    `score_full` (length 2^N) is Walsh-decomposed.
    """
    from qiskit import QuantumCircuit
    from qiskit.circuit.library import XXPlusYYGate
    qc = QuantumCircuit(N, name="QAOA")
    qc.compose(dicke_circuit(N, L), inplace=True)
    layers = brickwork_layers(edges)
    for g, b in zip(gammas, betas):
        if ising is not None:
            const, h, J = ising
            qc.global_phase += g * const / scale
            for i in range(N):
                if abs(h[i]) > 0:
                    qc.rz(-2 * g * h[i] / scale, i)
            for i in range(N):
                for j in range(i + 1, N):
                    if abs(J[i, j]) > 0:
                        qc.rzz(-2 * g * J[i, j] / scale, i, j)
        else:
            append_diagonal_phase(qc, range(N), score_full, g)
        for lay in layers:
            for i, j in lay:
                qc.append(XXPlusYYGate(2 * b, 0.0), [i, j])
    if measure:
        qc.measure_all()
    return qc


def eqe_qaoa_circuit(sim, gammas, betas, measure=False):
    """Exact EQE-QAOA on m qubits: uniform state over M codes, cost, mapped mixer."""
    from qiskit import QuantumCircuit
    from qiskit.circuit.library import StatePreparation, UnitaryGate
    m = sim.m
    qc = QuantumCircuit(m, name="EQE-QAOA")
    qc.append(StatePreparation(sim.psi0), range(m))
    for g, b in zip(gammas, betas):
        append_diagonal_phase(qc, range(m), sim.score, g)
        qc.append(UnitaryGate(sim.mixer_unitary(b), check_input=False), range(m))
    if measure:
        qc.measure_all()
    return qc


def eqe_rx_circuit(sim, gammas, betas, measure=False, tol=1e-12):
    """EQE-RX on m qubits: H on every qubit, cost, RX(2 beta) on every qubit."""
    from qiskit import QuantumCircuit
    m = sim.m
    qc = QuantumCircuit(m, name="EQE-RX")
    qc.h(range(m))
    for g, b in zip(gammas, betas):
        append_diagonal_phase(qc, range(m), sim.score, g, tol)
        qc.rx(2 * float(b), range(m))
    if measure:
        qc.measure_all()
    return qc


# ------------------------------------------------------------- resources
def compiled_resources(qc, backend, seeds=(11, 23, 37, 53), optimization_level=3):
    """Transpile with several seeds; keep the fewest 2Q gates (ties: depth, seed).

    Returns (best transpiled circuit, resource dict).
    """
    from qiskit import transpile
    best = None
    for s in seeds:
        t = transpile(qc, backend=backend, optimization_level=optimization_level,
                      seed_transpiler=s)
        two_q = sum(1 for ins in t.data if ins.operation.num_qubits == 2)
        two_q_depth = t.depth(lambda ins: ins.operation.num_qubits == 2)
        key = (two_q, t.depth(), s)
        if best is None or key < best[0]:
            best = (key, t, {"logical_qubits": qc.num_qubits, "native_2q_count": two_q,
                             "native_depth": t.depth(), "native_2q_depth": two_q_depth,
                             "seed": s, "ops": dict(t.count_ops())})
    return best[1], best[2]

"""Conserved-quantity computation.

proposed_Q      : additive diagonal Q(a) = sum_i a_i x_i, a in ker(D)   (Section IV.A)
pauli_basis_Q   : general Q = sum_P q_P P over all 4^N Pauli strings     (Section III.B)
commutator_residuals : eps_C, eps_M (normalised Frobenius norms)
"""
import time
import numpy as np
import scipy.linalg as sla
import scipy.sparse as sp


def proposed_Q(transition_vectors, tol=1e-10):
    """Null space of the transition matrix D. Returns (A, seconds), columns of A span ker(D)."""
    t0 = time.perf_counter()
    A = sla.null_space(np.asarray(transition_vectors, dtype=float), rcond=tol)
    return A, time.perf_counter() - t0


def q_labels(a, N):
    """q(z) = a^T x(z) for every z in {0..2^N-1}."""
    z = np.arange(1 << N, dtype=np.int64)
    bits = ((z[:, None] >> np.arange(N)) & 1).astype(float)
    return bits @ a


def commutator_residuals(q_diag, hc_diag, HM):
    """Q and H_C diagonal, H_M sparse. [Q,H]_{zw} = (q_z - q_w) H_{zw}."""
    q = np.asarray(q_diag, dtype=float)
    eps_c = 0.0  # both diagonal -> commutator identically zero
    HM = sp.coo_matrix(HM)
    comm = (q[HM.row] - q[HM.col]) * HM.data
    nq = np.linalg.norm(q)
    eps_m = np.linalg.norm(comm) / (nq * np.linalg.norm(HM.data))
    return eps_c, eps_m


# ---------------------------------------------------------------- Pauli basis
_P1 = [np.eye(2), np.array([[0, 1], [1, 0]]), np.array([[0, -1j], [1j, 0]]),
       np.diag([1.0, -1.0])]


def _pauli(idx, N):
    """Pauli string; idx[i] in {0,1,2,3} acts on qubit i (qubit i = bit i)."""
    M = np.array([[1.0]])
    for i in reversed(range(N)):       # kron order: highest qubit first
        M = np.kron(M, _P1[idx[i]])
    return M


def pauli_basis_Q(hc_diag, HM_dense, N, tol=1e-8):
    """Solve sum_P q_P [P, H] = 0 for H in {H_C, H_M} over all 4^N real q_P.

    Uses the Gram matrix of the stacked commutator vectors (4^N x 4^N).
    Returns (dimension of commutant, Q from the solution closest to the
    additive form for reference, seconds).
    """
    t0 = time.perf_counter()
    HC = np.diag(hc_diag)
    nP = 4 ** N
    dim = 1 << N
    cols = np.empty((2 * dim * dim, nP), dtype=complex)
    for p in range(nP):
        idx = [(p >> (2 * i)) & 3 for i in range(N)]
        P = _pauli(idx, N)
        cols[: dim * dim, p] = (P @ HC - HC @ P).ravel()
        cols[dim * dim:, p] = (P @ HM_dense - HM_dense @ P).ravel()
    Gm = (cols.conj().T @ cols).real          # real coefficients q_P
    w, U = np.linalg.eigh(Gm)
    null = U[:, w < tol * max(1.0, w.max())]
    return null.shape[1], null, time.perf_counter() - t0

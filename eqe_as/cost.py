"""Cost functions encoded in the diagonal cost Hamiltonian.

H_C is diagonal: H_C |x> = -f(x) |x>  (QAOA minimises energy, we maximise f).

Two choices of f:
  'exact'    : f(x) = C(x), the log-det sum capacity. Building it on the
               feasible set needs C(N, L) capacity evaluations.
  'pairwise' : second-order (pairwise-interaction) truncation of C,
               f(x) = sum_i c_i x_i + sum_{i<j} k_ij x_i x_j,
               c_i = C({i}),  k_ij = C({i,j}) - C({i}) - C({j}).
               Needs only O(N^2) capacity evaluations and is exact for L <= 2.
"""
import numpy as np

from .channel import capacity_batch


def pairwise_coefficients(G, snr):
    N = G.shape[0]
    c = capacity_batch(G, np.eye(N), snr)
    iu, ju = np.triu_indices(N, 1)
    X = np.zeros((len(iu), N))
    X[np.arange(len(iu)), iu] = 1
    X[np.arange(len(iu)), ju] = 1
    cij = capacity_batch(G, X, snr)
    Kmat = np.zeros((N, N))
    Kmat[iu, ju] = cij - c[iu] - c[ju]
    Kmat = Kmat + Kmat.T
    return c, Kmat


def pairwise_value(X, c, Kmat):
    X = np.atleast_2d(np.asarray(X, dtype=float))
    return X @ c + 0.5 * np.einsum("bi,ij,bj->b", X, Kmat, X)


def cost_values(G, snr, X, kind="pairwise", coeffs=None):
    """f(x) for each row of X (0/1)."""
    if kind == "exact":
        return capacity_batch(G, X, snr)
    if kind == "pairwise":
        if coeffs is None:
            coeffs = pairwise_coefficients(G, snr)
        return pairwise_value(X, *coeffs)
    raise ValueError(kind)


def pairwise_ising(c, Kmat):
    """Pauli-Z form of the pairwise cost via x_i = (1 - Z_i)/2.

    f = const + sum_i h_i Z_i + sum_{i<j} J_ij Z_i Z_j  (used for circuits).
    """
    N = len(c)
    iu, ju = np.triu_indices(N, 1)
    k = Kmat[iu, ju]
    const = c.sum() / 2 + k.sum() / 4
    h = -c / 2 - Kmat.sum(1) / 4
    J = np.zeros((N, N))
    J[iu, ju] = k / 4
    return const, h, J

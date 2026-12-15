"""MU-MIMO channel model and sum capacity (Section II).

Bit convention used across the package: integer basis index z, bit i of z
((z >> i) & 1) is the selection variable x_{i+1} of antenna i+1.
"""
import numpy as np


def db2lin(snr_db):
    return 10.0 ** (np.asarray(snr_db) / 10.0)


def rayleigh_channel(N, K, rng, corr=0.0):
    """G in C^{N x K}, entries CN(0,1).

    corr > 0 applies exponential receive correlation R_ij = corr^|i-j|
    (Kronecker model, G = R^{1/2} G_w).
    """
    G = (rng.standard_normal((N, K)) + 1j * rng.standard_normal((N, K))) / np.sqrt(2)
    if corr > 0:
        idx = np.arange(N)
        R = corr ** np.abs(idx[:, None] - idx[None, :])
        G = np.linalg.cholesky(R) @ G
    return G


def capacity_batch(G, X, snr):
    """Sum capacity C(x) = ln det(I_K + rho/K G^H diag(x) G) for each row of X.

    X : (B, N) 0/1 array (any Hamming weight). snr : linear rho = Pt/sigma^2.
    """
    X = np.atleast_2d(np.asarray(X, dtype=float))
    K = G.shape[1]
    # G^H diag(x) G for a batch: sum_i x_i g_i g_i^H
    outer = np.einsum("ik,il->ikl", G.conj(), G)            # (N, K, K)
    A = np.einsum("bi,ikl->bkl", X, outer) * (snr / K)
    A = A + np.eye(K)[None]
    _, logdet = np.linalg.slogdet(A)
    return logdet.real


def capacity(G, x, snr):
    return float(capacity_batch(G, np.asarray(x)[None], snr)[0])


def int_to_bits(z, N):
    z = np.asarray(z, dtype=np.int64)
    return ((z[..., None] >> np.arange(N)) & 1).astype(np.int8)


def bits_to_int(X):
    X = np.asarray(X, dtype=np.int64)
    return (X << np.arange(X.shape[-1])).sum(-1)

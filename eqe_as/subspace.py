"""Effective subspace, isometric mapping V and reduced Hamiltonians.

Feasible set F_L = {x : sum x_i = L}, M = C(N, L), m = ceil(log2 M).
V maps code r in {0..M-1} to the r-th feasible state in colex order
(combinatorial number system), so encode/decode costs O(N) per state and
no lookup table over 2^N is needed. Codes M..2^m-1 are invalid.
"""
from itertools import combinations
from math import comb, ceil, log2
import numpy as np
import scipy.sparse as sp


def n_reduced_qubits(N, L):
    M = comb(N, L)
    return max(1, ceil(log2(M))) if M > 1 else 1


def rank_colex(S):
    """S sorted ascending -> rank in colex order."""
    return sum(comb(c, t + 1) for t, c in enumerate(S))


def unrank_colex(r, N, L):
    S = []
    for t in range(L, 0, -1):
        c = t - 1
        while comb(c + 1, t) <= r:
            c += 1
        S.append(c)
        r -= comb(c, t)
    return tuple(sorted(S))


def feasible_states(N, L):
    """Feasible bitstrings (as ints) indexed by colex rank."""
    combos = list(combinations(range(N), L))
    ranks = np.array([rank_colex(S) for S in combos])
    order = np.argsort(ranks)
    z = np.array([sum(1 << i for i in S) for S in combos], dtype=np.int64)[order]
    return z


def effective_subspace_scan(q_full, z0, tol=1e-9):
    """Generic construction: all z with q(z) = q(z0) (scans 2^N states)."""
    return np.flatnonzero(np.abs(q_full - q_full[z0]) < tol)


def reduced_xy_mixer(z_feas, edges, pad_to=None):
    """H~_M = V^dagger H_M V built directly from local XY transitions, O(M |E|)."""
    M = len(z_feas)
    lookup = {int(z): r for r, z in enumerate(z_feas)}
    rows, cols = [], []
    for r, z in enumerate(z_feas):
        z = int(z)
        for i, j in edges:
            if ((z >> i) ^ (z >> j)) & 1:
                rows.append(r)
                cols.append(lookup[z ^ ((1 << i) | (1 << j))])
    dim = pad_to or M
    return sp.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(dim, dim))

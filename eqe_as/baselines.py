"""Classical baselines: exhaustive search, greedy selection, random selection."""
from itertools import combinations
from math import comb
import numpy as np

from .channel import capacity_batch


def exhaustive(G, L, snr, batch=20000):
    """Optimal subset by enumerating all C(N, L) subsets."""
    N = G.shape[0]
    best_val, best_S = -np.inf, None
    it = combinations(range(N), L)
    while True:
        chunk = [c for _, c in zip(range(batch), it)]
        if not chunk:
            break
        X = np.zeros((len(chunk), N))
        for r, c in enumerate(chunk):
            X[r, list(c)] = 1
        vals = capacity_batch(G, X, snr)
        k = int(np.argmax(vals))
        if vals[k] > best_val:
            best_val, best_S = float(vals[k]), chunk[k]
    return best_val, tuple(best_S)


def greedy(G, L, snr):
    """Add the antenna with the largest capacity gain, L times."""
    N = G.shape[0]
    x = np.zeros(N)
    for _ in range(L):
        cand = np.flatnonzero(x == 0)
        X = np.repeat(x[None], len(cand), 0)
        X[np.arange(len(cand)), cand] = 1
        vals = capacity_batch(G, X, snr)
        x[cand[int(np.argmax(vals))]] = 1
    return float(capacity_batch(G, x[None], snr)[0]), tuple(np.flatnonzero(x))


def random_selection(G, L, snr, rng, n_samples=1000):
    """Average capacity of uniformly random feasible subsets."""
    N = G.shape[0]
    X = np.zeros((n_samples, N))
    for r in range(n_samples):
        X[r, rng.choice(N, L, replace=False)] = 1
    return float(capacity_batch(G, X, snr).mean())


def n_feasible(N, L):
    return comb(N, L)

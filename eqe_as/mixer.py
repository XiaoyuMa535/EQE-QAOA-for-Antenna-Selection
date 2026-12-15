"""XY mixer H_M = sum_{(i,j) in E} (X_i X_j + Y_i Y_j)/2 in the full 2^N space.

(X X + Y Y)/2 = |01><10| + |10><01| on qubits i, j.
"""
import numpy as np
import scipy.sparse as sp


def mixer_edges(N, topology="ring"):
    if topology == "ring":
        return [(i, (i + 1) % N) for i in range(N)] if N > 2 else [(0, 1)]
    if topology == "chain":
        return [(i, i + 1) for i in range(N - 1)]
    if topology == "complete":
        return [(i, j) for i in range(N) for j in range(i + 1, N)]
    raise ValueError(topology)


def brickwork_layers(edges):
    """Greedy edge colouring: each layer holds qubit-disjoint (commuting) edges.

    Ring with even N -> 2 layers, odd N -> 3 layers. Used for the circuit
    (Trotterised) form of the XY mixer.
    """
    layers = []
    for e in edges:
        for lay in layers:
            if all(set(e).isdisjoint(f) for f in lay):
                lay.append(e)
                break
        else:
            layers.append([e])
    return layers


def full_xy_mixer(N, edges):
    dim = 1 << N
    z = np.arange(dim, dtype=np.int64)
    rows, cols = [], []
    for i, j in edges:
        m = (((z >> i) ^ (z >> j)) & 1).astype(bool)
        rows.append(z[m])
        cols.append(z[m] ^ ((1 << i) | (1 << j)))
    rows = np.concatenate(rows)
    cols = np.concatenate(cols)
    return sp.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(dim, dim))


def xy_transition_vectors(N, edges):
    """Local transition 10 <-> 01 on (i, j) gives v = e_j - e_i (Section IV.A)."""
    V = np.zeros((len(edges), N))
    for r, (i, j) in enumerate(edges):
        V[r, j], V[r, i] = 1.0, -1.0
    return V


def dicke_state_full(N, L):
    z = np.arange(1 << N, dtype=np.int64)
    w = np.array([bin(t).count("1") for t in z])
    psi = (w == L).astype(complex)
    return psi / np.linalg.norm(psi)

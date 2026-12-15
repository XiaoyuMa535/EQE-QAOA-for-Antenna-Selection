# EQE-QAOA-for-Antenna-Selection

Simulation framework (`eqe_as`) for EQE-QAOA applied to MU-MIMO receive antenna selection.

State-vector simulation core (numpy / scipy only). Qiskit is needed later for
Exp 4 (transpiled circuit resources) and Exp 5 (IBM hardware).

| Module | Content |
|---|---|
| `channel.py` | Rayleigh / exponentially correlated channel, batched sum capacity `ln det(I + rho/K G^H diag(x) G)` |
| `baselines.py` | exhaustive search, greedy selection, random selection |
| `cost.py` | cost `f(x)`: `exact` (log-det) or `pairwise` (C_i, k_ij = C_ij - C_i - C_j); Ising (Z, ZZ) form for circuits |
| `mixer.py` | XY mixer (ring / chain / complete), transition vectors `e_j - e_i`, Dicke state |
| `conserved.py` | proposed Q (`ker(D)`), Pauli-basis Q (4^N unknowns), commutator residuals eps_C, eps_M |
| `subspace.py` | colex ranking of the C(N,L) feasible states (isometry V), generic H_eff scan, reduced XY mixer built from local transitions in O(M\|E\|) |
| `qaoa.py` | `FullQAOA` (N qubits), `EQEQAOA` (m qubits, exact), `EQEQAOA_RX` (m qubits, RX mixer, invalid codes: `penalty` or `remap`), COBYLA + layer-wise INTERP optimisation |
| `metrics.py` | p_feasible, expected capacity, post-selected capacity, approximation ratio, p_optimal, TVD (all with the exact capacity) |

Conventions: bit i of basis index z is x_{i+1}; H_C = -f/scale (QAOA minimises
energy); scale = std of f over a random sample of feasible subsets.

Run the self-check: `python3 tests/check_core.py`

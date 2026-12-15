# EQE-QAOA-for-Antenna-Selection

Simulation framework (`eqe_as`) for EQE-QAOA applied to MU-MIMO receive antenna selection.

State-vector simulators (numpy / scipy) plus Qiskit circuits for Exp 4 (compiled
resources) and Exp 5 (IBM hardware). Qiskit versions match the earlier Max-Cut
EQE-RX notebook:

```
pip install qiskit==2.6.1 qiskit-ibm-runtime==0.51.0 qiskit-aer==0.17.2 numpy scipy pandas matplotlib
```

| Module | Content |
|---|---|
| `channel.py` | Rayleigh / exponentially correlated channel, batched sum capacity `ln det(I + rho/K G^H diag(x) G)` |
| `baselines.py` | exhaustive search, greedy selection, random selection |
| `cost.py` | cost `f(x)`: `exact` (log-det) or `pairwise` (C_i, k_ij = C_ij - C_i - C_j); Ising (Z, ZZ) form for circuits |
| `mixer.py` | XY mixer (ring / chain / complete), brickwork layers, transition vectors `e_j - e_i`, Dicke state |
| `conserved.py` | proposed Q (`ker(D)`), Pauli-basis Q (4^N unknowns), commutator residuals eps_C, eps_M |
| `subspace.py` | colex ranking of the C(N,L) feasible states (isometry V), generic H_eff scan, reduced XY mixer built from local transitions in O(M\|E\|) |
| `qaoa.py` | `FullQAOA` (N qubits), `EQEQAOA` (m qubits, exact), `EQEQAOA_RX` (m qubits, H initial state, RX mixer, invalid codes `remap` (default) or `penalty`); XY mixer `trotter` (brickwork product, = circuit) or `exact`; L-BFGS-B with adjoint gradients, multi-start, depth continuation |
| `circuits.py` | Walsh-Hadamard Z decomposition of diagonal costs, Dicke-state circuit (Baertschi-Eidenbenz), original QAOA / EQE-QAOA / EQE-RX circuits, best-of-seeds transpilation and 2Q/depth counts |
| `metrics.py` | p_feasible, expected capacity, post-selected capacity, approximation ratio, p_optimal, TVD (all with the exact capacity) |

Conventions: bit i of basis index z is x_{i+1} and qiskit qubit i (little-endian);
H_C = -f/scale (QAOA minimises energy); scale = std of f over a random sample of
feasible subsets. With `mixer_mode='trotter'` every XY factor commutes with Q, so
FullQAOA and EQEQAOA remain exactly equivalent and match the circuits.

Run the self-check: `python3 tests/check_core.py`

## Experiments

Run from this folder (Windows: same commands in a terminal with the Python that has the packages above).

| Script | What it does |
|---|---|
| `experiments/exp1_performance.py OUT_DIR [N_INSTANCES=100] [N_WORKERS=2]` | Exp 1 sweeps A (SNR), B (N), C (L), D (depth p); writes `exp1_A_snr.csv` ... `exp1_D_p.csv`, one row per (channel, method, p) |
| `experiments/plot_exp1.py OUT_DIR [P=3]` | reads those CSVs, writes `exp1_performance.png` and `exp1_summary.csv` (mean, std, n, 95 % CI) |

```
python experiments/exp1_performance.py results/exp1 100 4
python experiments/plot_exp1.py results/exp1
```

Exp 1 defaults: N=8, L=3, K=2, 10 dB, p=3, i.i.d. Rayleigh, pairwise cost for
QAOA (all methods scored with the exact capacity), ring XY mixer in brickwork
form. Original QAOA (N qubits, full space) and EQE-QAOA (m qubits) are
optimised separately from identical starting parameters; their results agree
to about 1e-9. EQE-RX belongs to Exp 4/5 (`VARIANTS` in the script switches it
back on). Seeds are fixed per (sweep, point, instance), so reruns give the
same numbers. With 100 instances the four sweeps take roughly 35 min on one core,
mostly original QAOA at N = 14, 16 (about 14 s per instance at N = 16 against
0.3 s for EQE-QAOA); N_WORKERS spreads instances over processes.

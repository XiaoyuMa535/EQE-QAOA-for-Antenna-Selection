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
| `experiments/exp1_performance.py OUT_DIR [options]` | Exp 1 sweeps A (SNR), B (N), C (L), D (depth p); writes `exp1_A_snr.csv` ... `exp1_D_p.csv` (one row per channel, method, p) and `exp1_config.json`. `--help` lists the options |
| `experiments/plot_exp1.py OUT_DIR [P]` | reads those CSVs, writes `exp1_performance.png` and `exp1_summary.csv` (mean, std, n, 95 % CI); titles are read from the data |

```
python experiments/exp1_performance.py results/exp1 --instances 100 --workers 4
python experiments/plot_exp1.py results/exp1
```

Exp 1 defaults: N=12, L=3, K=3, 10 dB, p=6; sweeps SNR -10..20 dB, N 6..16,
L 3..6, p 1..10. i.i.d. Rayleigh, pairwise cost for QAOA (all methods scored
with the exact capacity), ring XY mixer in brickwork form. Original QAOA
(N qubits, full space) and EQE-QAOA (m qubits) are optimised separately from
identical starting parameters; their results agree to about 1e-8. EQE-RX
belongs to Exp 4/5 (`--variants qaoa eqe rx_remap rx_penalty` adds it). Seeds
are fixed per (sweep, point, instance), so reruns give the same numbers.

Runtime per instance at p=6 (smoke test): original QAOA about 7 s at N=12,
27 s at N=14 and 100 s at N=16; EQE-QAOA under 2 s for every N. All four sweeps
with 100 instances take roughly 7 h on one core, mostly original QAOA at
N=14, 16. `--workers` spreads instances over processes;
`--qaoa-max-N 12` skips original QAOA above N=12 (EQE-QAOA still runs) and
cuts the total to roughly 4 h on one core (A, C and D still run original
QAOA at N=12).

### Exp 2: quantum resource efficiency (qubits and memory)

| Script | What it does |
|---|---|
| `experiments/exp2_resources.py OUT_DIR [--parts A B] [options]` | Part A (analytic): qubits vs N (L = 2, 3, 4, N up to 64) and vs L (N = 16), state-vector memory 16*2^N vs 16*2^m. Part B (measured): peak memory of one expectation+gradient evaluation, original QAOA up to `--full-max-N` (20), EQE-QAOA up to N = 32 |
| `experiments/plot_exp2.py OUT_DIR [--L 3] [--N-bars ...]` | three separate figures `exp2_qubits_vs_N.png` (grouped bars, L=3), `exp2_qubits_vs_L.png` (N=16, original = 16 dashed), `exp2_memory_vs_N.png` (measured peak, log); the same three lettered side by side in `exp2_resources.png`; `exp2_memory_summary.csv` |

```
python experiments/exp2_resources.py results/exp2
python experiments/plot_exp2.py results/exp2
```

No runtime is measured, so Exp 2 can run next to other jobs. Part A takes
seconds, Part B a few minutes (mostly original QAOA at N = 18, 20).

### Exp 3: conserved-quantity computation (Pauli-basis vs proposed)

| Script | What it does |
|---|---|
| `experiments/exp3_conserved.py OUT_DIR [options]` | For antenna-selection H_C (pairwise, `--cost exact` optional) and ring / complete XY mixers: time and peak memory of computing Q with the Pauli-basis method (4^N unknowns, N = 3..6) and the proposed method (N unknowns, N up to 64); residuals eps_C, eps_M and the H_eff check for N <= 16; Pauli commutant dimension and distance of the proposed Q from it |
| `experiments/exp3_end_to_end.py OUT_DIR [options]` | End-to-end classical-simulation time of original QAOA, original EQE-QAOA (Pauli-basis Q) and improved EQE-QAOA (proposed Q), each split into Q computation / reduction / optimisation (p = 3); original EQE for N = 4..6, the others for N up to 16 |
| `experiments/plot_exp3.py OUT_DIR` | `exp3_time.png`, `exp3_memory.png`, `exp3_correctness.csv`; with the end-to-end CSV also `exp3_e2e_breakdown.png` (share of each stage, total time on top), `exp3_e2e_total.png` (total time vs N, log), `exp3_e2e_summary.csv` |

```
python experiments/exp3_conserved.py results/exp3
python experiments/exp3_end_to_end.py results/exp3
python experiments/plot_exp3.py results/exp3
```

Timing is only meaningful on an idle machine (run after Exp 1). The Pauli-basis
method at N = 6 takes about a minute and roughly 1.5 GB per call; each script
takes several minutes to roughly a quarter of an hour.

### Exp 4: compiled circuit resources (Original QAOA vs EQE-QAOA vs EQE-RX)

Shared with Exp 5 through `eqe_as/hardware.py` (instances, angles, circuits,
transpilation, decoding, metrics), so every Exp 4 row is a circuit that Exp 5 runs.

| Script | What it does |
|---|---|
| `experiments/exp4_compiled.py OUT_DIR [options]` | Builds the three circuits with the ideal optimal angles for (N, L) = (6,2) (8,2) (12,2) (16,2) (20,2) (24,2) (6,3) (8,3) (10,3), p = 1, 2, 3 channels, and transpiles them for the current `ibm_quebec` (Heron r2, 156 qubits, CZ, fractional RZZ / RX; needs a saved IBM account) or `--backend FakeMarrakesh` (fractional gates emulated); opt level 3, best of seeds 11/23/37/53. Records logical / native 2Q gates, routing overhead, depth, 2Q depth, active qubits, ESP; also the initial state, one cost layer and one mixer layer compiled on their own. EQE-QAOA only up to m = 8 (`--eqe-max-m`) |
| `experiments/plot_exp4.py OUT_DIR [--p 1] [--main 6,2]` | `exp4_2q_count.png`, `exp4_depth.png`, `exp4_esp.png`, `exp4_2q_vs_p.png`, `exp4_breakdown.png`, `exp4_summary.csv` |
| `experiments/exp4_compiled.ipynb` | Same run and plots from Jupyter |

```
python experiments/exp4_compiled.py results/exp4 --workers 4      # or --backend FakeMarrakesh
python experiments/plot_exp4.py results/exp4
```

### Exp 5: IBM hardware, small to large N

| Step | What it does |
|---|---|
| `experiments/exp5_hardware.py prepare OUT` | instances, ideal-optimal angles (Original QAOA reuses the EQE-QAOA angles, so no 2^N simulation), transpiled circuits (QPY + manifest), ideal and random-selection metrics. Defaults: the Exp 4 configs, p = 1, 2, 10 channels, `ibm_quebec` with fractional gates, EQE-QAOA only for m <= 5 |
| `... simulate OUT` | optional local dry run: Aer density matrix with FakeMarrakesh noise, circuits with <= 10 routed qubits only; no QPU |
| `... submit OUT --pilot` | first channel of the first (N, L) only; waits and prints the QPU seconds used and the estimate for all circuits |
| `... submit OUT` | SamplerV2 in a Batch, one job per (N, L), 4096 shots, DD and twirling off; job IDs in `jobs.json` |
| `... fetch OUT` | downloads finished jobs (run as often as needed), records QPU usage |
| `... analyze OUT` | feasibility, approximation ratio (raw and post-selected), P(optimal), best of shots, retained gain over random selection -> `exp5_results.csv` |
| `experiments/plot_exp5.py OUT [--L 2] [--p 1] [--source hardware]` | `exp5_retention_L*_p*.png`, `exp5_feasible_*`, `exp5_ratio_*`, `exp5_popt_*`, `exp5_summary.csv` |
| `experiments/exp5_hardware.ipynb` | the whole flow from Jupyter |

The IBM account must be saved once with `QiskitRuntimeService.save_account(...)`;
never put the token in a script or notebook.

## Feasibility study (next paper): hidden symmetry in UAV topology QUBOs

`feasibility/uav_hidden_symmetry.py OUT_DIR [--N 6 8 10] [--snapshots 50] [--workers 4]`
builds the UAV topology QUBO of Zhang, Emu and Dobre (ICC 2026, arXiv:2601.19724) for
random / grid / ring / twin-cluster deployments, continuous (Shannon) or MCS-quantised
link rates and several position jitters, computes the exact automorphism groups of the
UAV rate matrix (G_node) and of the QUBO (G_qubo), counts the G-orbits on all 2^n
bitstrings (Burnside) and reports the qubits an X-mixer QAOA could save
(n - ceil(log2 #orbits)). Writes `uav_symmetry_results.csv`, `uav_symmetry_summary.csv`
and figures `uav_saved_vs_jitter_*.png`, `uav_saved_vs_N_*.png`. Needs numpy, pandas,
networkx, matplotlib; a full default run takes a few minutes.

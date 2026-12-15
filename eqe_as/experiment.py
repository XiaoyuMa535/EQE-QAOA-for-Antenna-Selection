"""Per-instance evaluation shared by the experiments.

One channel realisation -> all classical baselines and all quantum variants,
every metric computed with the exact sum capacity.
"""
import time
import numpy as np

from .channel import rayleigh_channel, capacity_batch, int_to_bits, db2lin
from .baselines import greedy
from .cost import cost_values
from .mixer import mixer_edges
from .subspace import feasible_states
from .qaoa import FullQAOA, EQEQAOA, EQEQAOA_RX, cost_scale, optimize_layerwise


def best_of_shots(probs, decode, cap_feas, shots):
    """E[max capacity over `shots` i.i.d. samples]; invalid samples count as 0."""
    vals = np.where(decode >= 0, cap_feas[np.where(decode >= 0, decode, 0)], 0.0)
    order = np.argsort(vals)
    v, p = vals[order], probs[order]
    F = np.clip(np.cumsum(p), 0, 1)
    F_prev = np.r_[0.0, F[:-1]]
    return float(np.sum(v * (F ** shots - F_prev ** shots)))


def run_instance(N, L, K, snr_db, P_max, seed, cost_kind="pairwise",
                 topology="ring", mixer_mode="trotter", variants=("qaoa", "eqe"),
                 restarts=4, shots=(100,), corr=0.0, n_scale_samples=200):
    """Returns a list of dict rows: one per (method, p) plus the classical baselines.

    variants: any of "qaoa" (original QAOA, N qubits), "eqe" (EQE-QAOA, m qubits),
    "rx_remap", "rx_penalty". "qaoa" and "eqe" share the optimiser seed, so they
    start from identical parameters and, being exactly equivalent, should give
    the same result up to floating-point error.
    """
    rng = np.random.default_rng(seed)
    G = rayleigh_channel(N, K, rng, corr)
    snr = db2lin(snr_db)
    zf = feasible_states(N, L)
    X = int_to_bits(zf, N)
    cap = capacity_batch(G, X, snr)                  # exact capacity of every feasible subset
    c_opt = float(cap.max())
    base = dict(N=N, L=L, K=K, snr_db=snr_db, seed=seed, cost=cost_kind, corr=corr, c_opt=c_opt)
    rows = []
    t0 = time.perf_counter()
    c_gr, _ = greedy(G, L, snr)
    rows.append({**base, "method": "greedy", "p": 0, "E_cap": c_gr, "approx_ratio": c_gr / c_opt,
                 "p_optimal": float(abs(c_gr - c_opt) < 1e-9), "p_feasible": 1.0, "time_s": time.perf_counter() - t0})
    rows.append({**base, "method": "random", "p": 0, "E_cap": float(cap.mean()),
                 "approx_ratio": float(cap.mean()) / c_opt, "p_optimal": float(np.mean(np.abs(cap - c_opt) < 1e-9)),
                 "p_feasible": 1.0, "time_s": 0.0})
    rows.append({**base, "method": "exhaustive", "p": 0, "E_cap": c_opt, "approx_ratio": 1.0,
                 "p_optimal": 1.0, "p_feasible": 1.0, "time_s": 0.0})

    f_feas = cost_values(G, snr, X, cost_kind)
    idx = rng.choice(len(zf), size=min(n_scale_samples, len(zf)), replace=False)
    _, scale = cost_scale(f_feas[idx])
    sims = {}
    if "qaoa" in variants:
        Xall = int_to_bits(np.arange(1 << N), N)
        f_full = cost_values(G, snr, Xall, cost_kind)
        sims["qaoa"] = FullQAOA(N, L, mixer_edges(N, topology), f_full, scale, mixer_mode)
    if "eqe" in variants:
        sims["eqe"] = EQEQAOA(N, L, mixer_edges(N, topology), f_feas, scale, mixer_mode)
    if "rx_remap" in variants:
        sims["rx_remap"] = EQEQAOA_RX(N, L, f_feas, scale, "remap")
    if "rx_penalty" in variants:
        sims["rx_penalty"] = EQEQAOA_RX(N, L, f_feas, scale, "penalty")
    opt_seed = {"qaoa": 0, "eqe": 0, "rx_remap": 1, "rx_penalty": 2}
    for name, sim in sims.items():
        rng_opt = np.random.default_rng(list(np.atleast_1d(seed)) + [99, opt_seed[name]])
        t0 = time.perf_counter()
        res = optimize_layerwise(sim, P_max, rng_opt, restarts=restarts)
        dt = time.perf_counter() - t0
        for P, (th, _) in res.items():
            pr = sim.probs(th)
            valid = sim.decode >= 0
            caps = np.where(valid, cap[np.where(valid, sim.decode, 0)], 0.0)
            e = float(pr @ caps)
            row = {**base, "method": name, "p": P, "E_cap": e, "approx_ratio": e / c_opt,
                   "p_optimal": float(pr[valid & (np.abs(caps - c_opt) < 1e-9)].sum()),
                   "p_feasible": float(pr[valid].sum()), "time_s": dt, "qubits": sim.N if name == "qaoa" else sim.m,
                   "M": len(zf),
                   "params": np.round(th, 8).tolist()}
            for S in shots:
                row[f"best_of_{S}"] = best_of_shots(pr, sim.decode, cap, S)
                row[f"best_of_{S}_ratio"] = row[f"best_of_{S}"] / c_opt
            rows.append(row)
    return rows

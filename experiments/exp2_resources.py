"""Exp 2: quantum resource efficiency of EQE-QAOA vs original QAOA.

Compares qubit count and memory only (no runtime).

Part A (analytic, seconds):
  - qubits vs N for L in --L-qubits (N up to --N-max-analytic)
  - qubits vs L at N = --N-fixed
  - state-vector memory 16 * 2^N (original) vs 16 * 2^m (EQE), complex128
Part B (measured, a few minutes):
  - peak traced memory (tracemalloc) of one expectation+gradient evaluation of
    the state-vector simulators, for N in --N-list and --instances channels;
    original QAOA only for N <= --full-max-N. Settings as Exp 1 (L, K, SNR, p,
    ring XY mixer in brickwork form, pairwise cost). The peak exceeds the bare
    state vector because the gradient keeps the p intermediate states.

Memory does not depend on CPU load, so this can run next to other jobs.

Usage:
  python experiments/exp2_resources.py OUT_DIR [--parts A B] [--N-list 6 8 ... 32]
         [--full-max-N 20] [--instances 3] [--L 3] [--K 3] [--snr 10] [--p 6]
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")
import sys, json, argparse, tracemalloc
from math import comb, ceil, log2

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import pandas as pd
import eqe_as as E


def m_qubits(N, L):
    M = comb(N, L)
    return max(1, ceil(log2(M))) if M > 1 else 1


def part_a(a):
    rows = []
    for L in a.L_qubits:
        for N in range(max(L + 1, 4), a.N_max_analytic + 1):
            m = m_qubits(N, L)
            rows.append(dict(table="qubits_vs_N", N=N, L=L, M=comb(N, L), n_orig=N, m_eqe=m,
                             mem_orig_bytes=16 * 2.0 ** N, mem_eqe_bytes=16 * 2.0 ** m))
    N = a.N_fixed
    for L in range(1, N):
        m = m_qubits(N, L)
        rows.append(dict(table="qubits_vs_L", N=N, L=L, M=comb(N, L), n_orig=N, m_eqe=m,
                         mem_orig_bytes=16 * 2.0 ** N, mem_eqe_bytes=16 * 2.0 ** m))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(a.out_dir, "exp2_A_qubits_memory.csv"), index=False)
    print(f"Part A: {len(df)} rows written", flush=True)


def _peak(sim, x):
    tracemalloc.start()
    sim.value_and_grad(x)
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return int(peak)


def part_b(a):
    rows = []
    for N in a.N_list:
        for inst in range(a.instances):
            rng = np.random.default_rng([2026, 20, N, inst])
            G = E.rayleigh_channel(N, a.K, rng)
            snr = E.db2lin(a.snr)
            edges = E.mixer_edges(N, "ring")
            x = np.r_[rng.uniform(-1, 1, a.p), rng.uniform(-1, 1, a.p)]
            base = dict(N=N, L=a.L, K=a.K, snr_db=a.snr, p=a.p, instance=inst)
            z_feas = E.feasible_states(N, a.L)
            coeffs = E.pairwise_coefficients(G, snr)
            f_feas = E.cost_values(G, snr, E.int_to_bits(z_feas, N), "pairwise", coeffs)
            _, scale = E.cost_scale(f_feas[: min(200, len(f_feas))])

            eqe = E.EQEQAOA(N, a.L, edges, f_feas, scale, "trotter")
            rows.append({**base, "method": "eqe", "qubits": eqe.m, "dim": 2 ** eqe.m, "M": len(z_feas),
                         "state_bytes": 16 * 2 ** eqe.m, "peak_bytes": _peak(eqe, x)})
            if N <= a.full_max_N:
                f_full = E.cost_values(G, snr, E.int_to_bits(np.arange(1 << N), N), "pairwise", coeffs)
                full = E.FullQAOA(N, a.L, edges, f_full, scale, "trotter")
                rows.append({**base, "method": "qaoa", "qubits": N, "dim": 2 ** N, "M": len(z_feas),
                             "state_bytes": 16 * 2 ** N, "peak_bytes": _peak(full, x)})
                del full, f_full
        last = pd.DataFrame([r for r in rows if r["N"] == N])
        msg = ", ".join(f"{m}: peak {last[last.method == m].peak_bytes.median()/1e6:.2f} MB"
                        for m in ("qaoa", "eqe") if (last.method == m).any())
        print(f"Part B: N={N} done ({msg})", flush=True)
        pd.DataFrame(rows).to_csv(os.path.join(a.out_dir, "exp2_B_memory.csv"), index=False)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Exp 2: qubit count and memory")
    ap.add_argument("out_dir")
    ap.add_argument("--parts", nargs="+", default=["A", "B"], choices=["A", "B"])
    ap.add_argument("--L", type=int, default=3)
    ap.add_argument("--K", type=int, default=3)
    ap.add_argument("--snr", type=float, default=10.0)
    ap.add_argument("--p", type=int, default=6)
    ap.add_argument("--L-qubits", type=int, nargs="+", default=[2, 3, 4])
    ap.add_argument("--N-max-analytic", type=int, default=64)
    ap.add_argument("--N-fixed", type=int, default=16)
    ap.add_argument("--N-list", type=int, nargs="+", default=[6, 8, 10, 12, 14, 16, 18, 20, 24, 28, 32])
    ap.add_argument("--full-max-N", type=int, default=20)
    ap.add_argument("--instances", type=int, default=3)
    a = ap.parse_args(argv)
    os.makedirs(a.out_dir, exist_ok=True)
    with open(os.path.join(a.out_dir, "exp2_config.json"), "w") as fh:
        json.dump(vars(a), fh, indent=2)
    if "A" in a.parts:
        part_a(a)
    if "B" in a.parts:
        part_b(a)


if __name__ == "__main__":
    main()

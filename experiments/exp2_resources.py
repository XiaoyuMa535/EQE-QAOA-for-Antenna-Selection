"""Exp 2: resource efficiency of EQE-QAOA vs original QAOA (ideal simulation).

Part A (analytic, seconds):  qubits and state-vector memory
  - qubits vs N for L in --L-qubits (N up to --N-max-analytic)
  - qubits vs L at N = --N-fixed
  - state-vector memory 16 * 2^N (original) vs 16 * 2^m (EQE), complex128
Part B (timed, single process, one BLAS thread):
  for N in --N-list, --instances channel realisations each (L, K, SNR, p as Exp 1):
  - EQE-QAOA preprocessing: Q (null space of D), H_eff (direct enumeration of the
    C(N,L) feasible states), V (code lookup), H~_C (cost on feasible states),
    H~_M (reduced XY transition pairs)
  - original QAOA preprocessing: cost vector over 2^N states, full XY transition pairs
  - one expectation+gradient evaluation (= one optimiser iteration) at random
    parameters, median of --repeats calls
  - peak traced memory of one evaluation (tracemalloc)
  Original QAOA is timed only for N <= --full-max-N.

Timing is only meaningful on an otherwise idle machine. Run Part A at any
time (--parts A); run Part B when nothing else is using the CPU.

Usage:
  python experiments/exp2_resources.py OUT_DIR [--parts A B] [--N-list 6 8 ... 32]
         [--full-max-N 20] [--instances 5] [--repeats 5] [--L 3] [--K 3] [--snr 10] [--p 6]
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")
import sys, json, time, argparse, tracemalloc
from math import comb, ceil, log2

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import pandas as pd
import eqe_as as E
from eqe_as.qaoa import _PairLayer, _edge_pairs_full, _edge_pairs_reduced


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


def _timed(fn, *args):
    t0 = time.perf_counter()
    out = fn(*args)
    return out, time.perf_counter() - t0


def _eval_cost(sim, x, repeats):
    ts = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        sim.value_and_grad(x)
        ts.append(time.perf_counter() - t0)
    tracemalloc.start()
    sim.value_and_grad(x)
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return float(np.median(ts)), int(peak)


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

            # ---- EQE-QAOA preprocessing
            (A_null, _), t_Q = _timed(lambda: E.proposed_Q(E.xy_transition_vectors(N, edges)))
            z_feas, t_Heff = _timed(E.feasible_states, N, a.L)
            _, t_V = _timed(lambda: {int(z): r for r, z in enumerate(z_feas)})
            X = E.int_to_bits(z_feas, N)
            coeffs, t_c = _timed(E.pairwise_coefficients, G, snr)
            f_feas, t_HC = _timed(lambda: E.cost_values(G, snr, X, "pairwise", coeffs))
            t_HC += t_c
            _, scale = E.cost_scale(f_feas[: min(200, len(f_feas))])
            layers, t_HM = _timed(lambda: [_PairLayer([_edge_pairs_reduced(z_feas, e) for e in lay])
                                           for lay in E.brickwork_layers(edges)])
            eqe = E.EQEQAOA(N, a.L, edges, f_feas, scale, "trotter")
            eqe.factors = layers
            t_eval, peak = _eval_cost(eqe, x, a.repeats)
            rows.append({**base, "method": "eqe", "qubits": eqe.m, "dim": 2 ** eqe.m, "M": len(z_feas),
                         "t_Q": t_Q, "t_Heff": t_Heff, "t_V": t_V, "t_HC": t_HC, "t_HM": t_HM,
                         "t_pre": t_Q + t_Heff + t_V + t_HC + t_HM, "t_eval": t_eval,
                         "peak_bytes": peak, "state_bytes": 16 * 2 ** eqe.m})

            # ---- original QAOA
            if N <= a.full_max_N:
                Xall, t_bits = _timed(E.int_to_bits, np.arange(1 << N), N)
                f_full, t_HCf = _timed(lambda: E.cost_values(G, snr, Xall, "pairwise", coeffs))
                t_HCf += t_bits + t_c
                layers_f, t_HMf = _timed(lambda: [_PairLayer([_edge_pairs_full(N, e) for e in lay])
                                                  for lay in E.brickwork_layers(edges)])
                full = E.FullQAOA.__new__(E.FullQAOA)          # assemble without rebuilding
                full.N, full.L = N, a.L
                full.f_basis = f_full
                full.score = f_full / scale
                full.psi0 = E.dicke_state_full(N, a.L)
                full.factors = layers_f
                t_eval_f, peak_f = _eval_cost(full, x, a.repeats)
                rows.append({**base, "method": "qaoa", "qubits": N, "dim": 2 ** N, "M": len(z_feas),
                             "t_Q": 0.0, "t_Heff": 0.0, "t_V": 0.0, "t_HC": t_HCf, "t_HM": t_HMf,
                             "t_pre": t_HCf + t_HMf, "t_eval": t_eval_f,
                             "peak_bytes": peak_f, "state_bytes": 16 * 2 ** N})
                del full, layers_f, f_full, Xall
        last = [r for r in rows if r["N"] == N]
        msg = ", ".join(f"{m}: eval {np.median([r['t_eval'] for r in last if r['method']==m])*1e3:.1f} ms"
                        for m in ("qaoa", "eqe") if any(r["method"] == m for r in last))
        print(f"Part B: N={N} done ({msg})", flush=True)
        pd.DataFrame(rows).to_csv(os.path.join(a.out_dir, "exp2_B_timing.csv"), index=False)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Exp 2: resource efficiency")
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
    ap.add_argument("--instances", type=int, default=5)
    ap.add_argument("--repeats", type=int, default=5)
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

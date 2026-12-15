"""Exp 3: conserved-quantity computation, Pauli-basis method vs proposed method.

Pauli-basis method (Section III.B): Q = sum_P q_P P over all 4^N Pauli strings;
  solve [Q, H_C] = [Q, H_M] = 0 as a linear system (Gram matrix + eigh).
Proposed method (Section IV.A): Q(a) = sum_i a_i x_i, a in ker(D), D built from
  the local XY transitions e_j - e_i of the mixer; N unknowns.

Antenna-selection Hamiltonians as in Exp 1: H_C from the pairwise (or exact)
sum capacity of an i.i.d. Rayleigh channel (K users, 10 dB), H_M = XY mixer on a
ring or on the complete graph.

Measured for each (N, mixer, instance):
  time_s       median wall time of computing Q (one BLAS thread)
  peak_bytes   tracemalloc peak of one computation (separate call)
  unknowns     4^N (Pauli) or N (proposed)
  eps_C, eps_M normalised commutator residuals of the proposed Q (N <= --check-max-N)
  heff_ok      the eigenspace of the proposed Q that holds the Dicke state is
               exactly the C(N, L) feasible states (N <= --check-max-N)
  commutant_dim, q_in_commutant   (Pauli method) dimension of the solution space
               and relative distance of the proposed Q from it

Timing is only meaningful on an otherwise idle machine.

Usage:
  python experiments/exp3_conserved.py OUT_DIR [--pauli-N 3 4 5 6]
         [--proposed-N 3 4 5 6 8 12 16 24 32 48 64] [--mixers ring complete]
         [--cost pairwise] [--instances 5] [--check-max-N 16]
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")
import sys, json, time, argparse, tracemalloc
from math import comb

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import pandas as pd
import eqe_as as E


def choose_L(N):
    return max(1, min(3, N // 2))


def proposed(N, edges):
    A, _ = E.proposed_Q(E.xy_transition_vectors(N, edges))
    return A


def timed(fn, repeats):
    ts, out = [], None
    for _ in range(repeats):
        t0 = time.perf_counter()
        out = fn()
        ts.append(time.perf_counter() - t0)
    return out, float(np.median(ts))


def peak(fn):
    tracemalloc.start()
    fn()
    _, pk = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return int(pk)


def q_pauli_vector(a, N):
    """Q(a) = sum_i a_i (I - Z_i)/2 in Pauli coordinates (index p = sum_i idx_i 4^i)."""
    v = np.zeros(4 ** N)
    v[0] = a.sum() / 2
    for i in range(N):
        v[3 * 4 ** i] = -a[i] / 2
    return v


def main(argv=None):
    ap = argparse.ArgumentParser(description="Exp 3: conserved-quantity computation")
    ap.add_argument("out_dir")
    ap.add_argument("--pauli-N", type=int, nargs="+", default=[3, 4, 5, 6])
    ap.add_argument("--proposed-N", type=int, nargs="+", default=[3, 4, 5, 6, 8, 12, 16, 24, 32, 48, 64])
    ap.add_argument("--mixers", nargs="+", default=["ring", "complete"], choices=["ring", "complete", "chain"])
    ap.add_argument("--cost", default="pairwise", choices=["pairwise", "exact"])
    ap.add_argument("--K", type=int, default=3)
    ap.add_argument("--snr", type=float, default=10.0)
    ap.add_argument("--instances", type=int, default=5)
    ap.add_argument("--repeats", type=int, default=20, help="timing repeats for the proposed method")
    ap.add_argument("--check-max-N", type=int, default=16)
    a = ap.parse_args(argv)
    os.makedirs(a.out_dir, exist_ok=True)
    with open(os.path.join(a.out_dir, "exp3_config.json"), "w") as fh:
        json.dump(vars(a), fh, indent=2)

    rows = []
    Ns = sorted(set(a.pauli_N) | set(a.proposed_N))
    for N in Ns:
        L = choose_L(N)
        for mixer in a.mixers:
            edges = E.mixer_edges(N, mixer)
            for inst in range(a.instances):
                rng = np.random.default_rng([2026, 30, N, inst])
                G = E.rayleigh_channel(N, a.K, rng)
                snr = E.db2lin(a.snr)
                base = dict(N=N, L=L, K=a.K, mixer=mixer, cost=a.cost, instance=inst,
                            n_edges=len(edges))
                need_full = N <= a.check_max_N or N in a.pauli_N
                if need_full:
                    hc = -E.cost_values(G, snr, E.int_to_bits(np.arange(1 << N), N), a.cost)
                    HM = E.full_xy_mixer(N, edges)

                # ---- proposed method
                if N in a.proposed_N:
                    A, t = timed(lambda: proposed(N, edges), a.repeats)
                    pk = peak(lambda: proposed(N, edges))
                    a_vec = A[:, 0] / A[np.argmax(np.abs(A[:, 0])), 0]
                    row = {**base, "method": "proposed", "unknowns": N, "time_s": t,
                           "peak_bytes": pk, "kernel_dim": A.shape[1]}
                    if N <= a.check_max_N:
                        q = E.q_labels(a_vec, N)
                        eC, eM = E.commutator_residuals(q, hc, HM)
                        z_feas = E.feasible_states(N, L)
                        heff = E.effective_subspace_scan(q, z_feas[0])
                        row.update(eps_C=eC, eps_M=eM,
                                   heff_ok=bool(set(heff) == set(z_feas) and len(heff) == comb(N, L)))
                    rows.append(row)

                # ---- Pauli-basis method
                if N in a.pauli_N:
                    HMd = HM.toarray()
                    reps = 1 if N >= 6 else 3
                    (dimc, null, _), t = timed(lambda: E.pauli_basis_Q(hc, HMd, N), reps)
                    pk = peak(lambda: E.pauli_basis_Q(hc, HMd, N))
                    A = proposed(N, edges)
                    vq = q_pauli_vector(A[:, 0], N)
                    resid = float(np.linalg.norm(vq - null @ (null.T @ vq)) / np.linalg.norm(vq))
                    rows.append({**base, "method": "pauli", "unknowns": 4 ** N, "time_s": t,
                                 "peak_bytes": pk, "commutant_dim": dimc, "q_in_commutant": resid})
                    del null
            last = [r for r in rows if r["N"] == N and r["mixer"] == mixer]
            msg = ", ".join(f"{m}: {np.median([r['time_s'] for r in last if r['method'] == m]):.2e} s"
                            for m in ("pauli", "proposed") if any(r["method"] == m for r in last))
            print(f"N={N:2d} {mixer:8s} done ({msg})", flush=True)
        pd.DataFrame(rows).to_csv(os.path.join(a.out_dir, "exp3_results.csv"), index=False)


if __name__ == "__main__":
    main()

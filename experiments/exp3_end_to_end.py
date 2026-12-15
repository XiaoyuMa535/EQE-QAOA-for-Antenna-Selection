"""Exp 3 (part 2): end-to-end classical-simulation time of solving antenna selection.

Three methods, each timed in three stages on the same channel instance:
                    Q computation           reduction                         optimisation
  Original QAOA     -                       full cost vector, full XY pairs   N-qubit simulation
  Original EQE      Pauli basis (4^N)       H_eff, V, H~_C, H~_M              m-qubit simulation
  Improved EQE      proposed, ker(D) (N)    H_eff, V, H~_C, H~_M              m-qubit simulation

* Pauli stage includes building the full diagonal H_C and the dense H_M it needs.
* Reduction (both EQE variants, same code): H_eff = basis states whose Q label equals
  that of the Dicke support (scan of 2^N labels), V = code lookup, H~_C = cost on
  H_eff, H~_M = reduced XY transition pairs.
* Optimisation: layer-wise L-BFGS-B with adjoint gradients up to depth p, identical
  seeds for all methods (pairwise cost, ring XY mixer in brickwork form).
Original EQE is run only for N in --pauli-N (it needs about 8 GB at N = 7).

This times classical simulation, not quantum execution. Run on an idle machine.

Usage:
  python experiments/exp3_end_to_end.py OUT_DIR [--pauli-N 4 5 6]
         [--N-list 4 5 6 8 10 12 14 16] [--p 3] [--instances 3] [--K 3] [--snr 10]
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")
import sys, json, time, argparse

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import pandas as pd
import eqe_as as E
from eqe_as.qaoa import _PairLayer, _edge_pairs_full, _edge_pairs_reduced


def choose_L(N):
    return max(1, min(3, N // 2))


class Timer:
    def __init__(self):
        self.t = {}

    def __call__(self, key, fn):
        t0 = time.perf_counter()
        out = fn()
        self.t[key] = self.t.get(key, 0.0) + time.perf_counter() - t0
        return out


def reduce_from_labels(q, N, L, G, snr, coeffs, scale, edges, T):
    """Shared EQE reduction: H_eff from Q labels, V, H~_C, H~_M; returns EQE simulator."""
    z_dicke = (1 << L) - 1                                   # one basis state in the Dicke support
    z_feas = T("reduce", lambda: E.effective_subspace_scan(q, z_dicke).astype(np.int64))
    T("reduce", lambda: {int(z): r for r, z in enumerate(z_feas)})
    f_feas = T("reduce", lambda: E.cost_values(G, snr, E.int_to_bits(z_feas, N), "pairwise", coeffs))
    layers = T("reduce", lambda: [_PairLayer([_edge_pairs_reduced(z_feas, e) for e in lay])
                                  for lay in E.brickwork_layers(edges)])
    sim = E.EQEQAOA(N, L, edges, np.zeros(len(z_feas)), scale, "trotter")  # shell; fill below
    M = len(z_feas)
    sim.z_feas, sim.M = z_feas, M
    dim = 1 << sim.m
    f = np.zeros(dim); f[:M] = f_feas
    sim.f_basis, sim.score = f, f / scale
    sim.psi0 = np.zeros(dim, complex); sim.psi0[:M] = 1 / np.sqrt(M)
    sim.decode = np.where(np.arange(dim) < M, np.arange(dim), -1)
    sim.factors = layers
    return sim


def main(argv=None):
    ap = argparse.ArgumentParser(description="Exp 3 part 2: end-to-end classical-simulation time")
    ap.add_argument("out_dir")
    ap.add_argument("--N-list", type=int, nargs="+", default=[4, 5, 6, 8, 10, 12, 14, 16])
    ap.add_argument("--pauli-N", type=int, nargs="+", default=[4, 5, 6])
    ap.add_argument("--p", type=int, default=3)
    ap.add_argument("--restarts", type=int, default=4)
    ap.add_argument("--instances", type=int, default=3)
    ap.add_argument("--K", type=int, default=3)
    ap.add_argument("--snr", type=float, default=10.0)
    a = ap.parse_args(argv)
    os.makedirs(a.out_dir, exist_ok=True)
    with open(os.path.join(a.out_dir, "exp3_e2e_config.json"), "w") as fh:
        json.dump(vars(a), fh, indent=2)

    # warm-up: first calls pay one-off import / allocation costs that are not part of any method
    _G = E.rayleigh_channel(4, a.K, np.random.default_rng(0))
    _f = E.cost_values(_G, 10.0, E.int_to_bits(np.arange(16), 4), "pairwise")
    _s = E.FullQAOA(4, 2, E.mixer_edges(4, "ring"), _f, 1.0, "trotter")
    E.optimize_layerwise(_s, 2, np.random.default_rng(0), restarts=2)
    E.pauli_basis_Q(-_f, E.full_xy_mixer(4, E.mixer_edges(4, "ring")).toarray(), 4)

    rows = []
    for N in a.N_list:
        L = choose_L(N)
        edges = E.mixer_edges(N, "ring")
        for inst in range(a.instances):
            rng = np.random.default_rng([2026, 31, N, inst])
            G = E.rayleigh_channel(N, a.K, rng)
            snr = E.db2lin(a.snr)
            coeffs = E.pairwise_coefficients(G, snr)
            # normalisation from a random feasible sample (same for every method)
            X = np.zeros((min(200, 50 * N), N))
            for r in range(len(X)):
                X[r, rng.choice(N, L, replace=False)] = 1
            _, scale = E.cost_scale(E.cost_values(G, snr, X, "pairwise", coeffs))
            base = dict(N=N, L=L, K=a.K, p=a.p, instance=inst, M=len(E.feasible_states(N, L)))
            opt_seed = [2026, 32, N, inst]

            # ---- original QAOA
            T = Timer()
            f_full = T("reduce", lambda: E.cost_values(G, snr, E.int_to_bits(np.arange(1 << N), N),
                                                      "pairwise", coeffs))
            layers = T("reduce", lambda: [_PairLayer([_edge_pairs_full(N, e) for e in lay])
                                          for lay in E.brickwork_layers(edges)])
            full = E.FullQAOA.__new__(E.FullQAOA)
            full.N, full.L, full.f_basis, full.score = N, L, f_full, f_full / scale
            full.psi0, full.factors = E.dicke_state_full(N, L), layers
            res = T("opt", lambda: E.optimize_layerwise(full, a.p, np.random.default_rng(opt_seed),
                                                        restarts=a.restarts))
            rows.append({**base, "method": "qaoa", "qubits": N, "t_Q": 0.0,
                         "t_reduce": T.t["reduce"], "t_opt": T.t["opt"],
                         "value": res[a.p][1]})
            del full, layers, f_full

            # ---- improved EQE (proposed Q)
            T = Timer()
            A = T("Q", lambda: E.proposed_Q(E.xy_transition_vectors(N, edges))[0])
            q = T("Q", lambda: E.q_labels(A[:, 0] / A[np.argmax(np.abs(A[:, 0])), 0], N))
            sim = reduce_from_labels(q, N, L, G, snr, coeffs, scale, edges, T)
            res = T("opt", lambda: E.optimize_layerwise(sim, a.p, np.random.default_rng(opt_seed),
                                                       restarts=a.restarts))
            rows.append({**base, "method": "eqe_improved", "qubits": sim.m, "t_Q": T.t["Q"],
                         "t_reduce": T.t["reduce"], "t_opt": T.t["opt"], "value": res[a.p][1]})

            # ---- original EQE (Pauli-basis Q)
            if N in a.pauli_N:
                T = Timer()
                def pauli_stage():
                    hc = -E.cost_values(G, snr, E.int_to_bits(np.arange(1 << N), N), "pairwise", coeffs)
                    HMd = E.full_xy_mixer(N, edges).toarray()
                    return E.pauli_basis_Q(hc, HMd, N)
                dimc, null, _ = T("Q", pauli_stage)
                # diagonal element of the solution space that separates Hamming-weight sectors:
                # project the Pauli-Z part onto the commutant and read its labels
                def labels_from_pauli():
                    zmask = [p for p in range(4 ** N)
                             if all(((p >> (2 * i)) & 3) in (0, 3) for i in range(N))]
                    Zc = null[zmask]                                 # Z-only rows of the basis
                    w = Zc @ rng.standard_normal(Zc.shape[1])        # generic diagonal element
                    z = np.arange(1 << N, dtype=np.int64)
                    lab = np.zeros(1 << N)
                    for k, pidx in enumerate(zmask):
                        S = sum(1 << i for i in range(N) if ((pidx >> (2 * i)) & 3) == 3)
                        par = np.array([bin(int(t) & S).count("1") & 1 for t in z])
                        lab += w[k] * (1 - 2 * par)
                    return np.round(lab, 9)
                q = T("Q", labels_from_pauli)
                sim = reduce_from_labels(q, N, L, G, snr, coeffs, scale, edges, T)
                res = T("opt", lambda: E.optimize_layerwise(sim, a.p, np.random.default_rng(opt_seed),
                                                           restarts=a.restarts))
                rows.append({**base, "method": "eqe_original", "qubits": sim.m, "t_Q": T.t["Q"],
                             "t_reduce": T.t["reduce"], "t_opt": T.t["opt"], "value": res[a.p][1],
                             "M_found": sim.M})
                del null
        d = pd.DataFrame([r for r in rows if r["N"] == N])
        d["t_total"] = d.t_Q + d.t_reduce + d.t_opt
        msg = ", ".join(f"{m}: {d[d.method == m].t_total.median():.2f} s"
                        for m in ("qaoa", "eqe_original", "eqe_improved") if (d.method == m).any())
        print(f"N={N:2d} done (total median: {msg})", flush=True)
        out = pd.DataFrame(rows)
        out["t_total"] = out.t_Q + out.t_reduce + out.t_opt
        out.to_csv(os.path.join(a.out_dir, "exp3_end_to_end.csv"), index=False)


if __name__ == "__main__":
    main()

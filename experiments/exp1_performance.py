"""Exp 1: antenna selection performance (ideal simulation).

Default point: N=12, L=3, K=3, 10 dB, p=6 (i.i.d. Rayleigh, pairwise cost,
ring XY mixer in brickwork form). Sweeps around it:
  A  SNR  in {-10, -5, 0, 5, 10, 15, 20} dB
  B  N    in {6, 8, 10, 12, 14, 16}
  C  L    in {3, 4, 5, 6}                  (L >= K)
  D  p    in {1, ..., 10}
In A-C the depth-p results are plotted; rows for every depth <= p are kept.

Each point uses the same channel for every method. Original QAOA (N qubits,
full space) and EQE-QAOA (m qubits) are optimised separately from identical
starting parameters; exact equivalence means their curves should coincide.
EQE-RX is a hardware-oriented variant evaluated in Exp 4/5, not here
(--variants qaoa eqe rx_remap rx_penalty to include it).

Usage:
  python experiments/exp1_performance.py OUT_DIR [--instances 100] [--workers 4]
         [--sweeps A_snr B_N C_L D_p] [--N 12] [--L 3] [--K 3] [--snr 10] [--p 6]
         [--N-list 6 8 10 12 14 16] [--L-list 3 4 5 6] [--p-max 10]
         [--snr-list -10 -5 0 5 10 15 20] [--variants qaoa eqe] [--qaoa-max-N 14]

--qaoa-max-N skips the original-QAOA arm (full 2^N simulation) for N above the
given value; EQE-QAOA still runs there. Runtime per instance at p=6 measured in
a smoke test: original QAOA about 7 s (N=12), 27 s (N=14), 100 s (N=16);
EQE-QAOA under 2 s for all N.
"""
import os
# One BLAS/OpenMP thread per worker process: with many workers, numpy's default
# multithreading oversubscribes the CPU and makes the run much slower.
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")
import sys, json, time, argparse
from multiprocessing import Pool

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pandas as pd
from eqe_as.experiment import run_instance

SWEEP_ID = {"A_snr": 0, "B_N": 1, "C_L": 2, "D_p": 3}


def make_sweeps(a):
    base = dict(N=a.N, L=a.L, K=a.K, snr_db=a.snr, P_max=a.p)
    return {
        "A_snr": [dict(base, snr_db=s) for s in a.snr_list],
        "B_N":   [dict(base, N=n) for n in a.N_list],
        "C_L":   [dict(base, L=l) for l in a.L_list],
        "D_p":   [dict(base, P_max=a.p_max)],
    }


def _job(args):
    sweep, point_idx, inst, cfg, variants, qaoa_max_N = args
    seed = [2026, SWEEP_ID[sweep], point_idx, inst]       # reproducible, method-independent
    if qaoa_max_N is not None and cfg["N"] > qaoa_max_N:
        variants = tuple(v for v in variants if v != "qaoa")
    rows = run_instance(cfg["N"], cfg["L"], cfg["K"], cfg["snr_db"], cfg["P_max"], seed,
                        variants=variants)
    for r in rows:
        r.update(sweep=sweep, point=point_idx, instance=inst, seed=json.dumps(seed),
                 P_max=cfg["P_max"])
        r["params"] = json.dumps(r.get("params", []))
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description="Exp 1: antenna selection performance")
    ap.add_argument("out_dir")
    ap.add_argument("--instances", type=int, default=100, help="channel realisations per point")
    ap.add_argument("--workers", type=int, default=2, help="parallel processes")
    ap.add_argument("--sweeps", nargs="+", default=list(SWEEP_ID), choices=list(SWEEP_ID))
    ap.add_argument("--N", type=int, default=12)
    ap.add_argument("--L", type=int, default=3)
    ap.add_argument("--K", type=int, default=3)
    ap.add_argument("--snr", type=float, default=10.0, help="dB")
    ap.add_argument("--p", type=int, default=6, help="QAOA depth for sweeps A-C")
    ap.add_argument("--snr-list", type=float, nargs="+", default=[-10, -5, 0, 5, 10, 15, 20])
    ap.add_argument("--N-list", type=int, nargs="+", default=[6, 8, 10, 12, 14, 16])
    ap.add_argument("--L-list", type=int, nargs="+", default=[3, 4, 5, 6])
    ap.add_argument("--p-max", type=int, default=10, help="largest depth in sweep D")
    ap.add_argument("--variants", nargs="+", default=["qaoa", "eqe"],
                    choices=["qaoa", "eqe", "rx_remap", "rx_penalty"])
    ap.add_argument("--qaoa-max-N", type=int, default=None,
                    help="run original QAOA only for N <= this (default: all N)")
    a = ap.parse_args(argv)

    sweeps = make_sweeps(a)
    os.makedirs(a.out_dir, exist_ok=True)
    with open(os.path.join(a.out_dir, "exp1_config.json"), "w") as fh:
        json.dump(vars(a), fh, indent=2)
    for sweep in a.sweeps:
        jobs = [(sweep, i, k, cfg, tuple(a.variants), a.qaoa_max_N)
                for i, cfg in enumerate(sweeps[sweep]) for k in range(a.instances)]
        t0 = time.perf_counter()
        rows, done, step = [], 0, max(1, len(jobs) // 20)
        print(f"{sweep}: {len(jobs)} instances started", flush=True)
        with Pool(a.workers) as pool:
            for rs in pool.imap_unordered(_job, jobs, chunksize=1):
                rows.extend(rs)
                done += 1
                if done % step == 0 or done == len(jobs):
                    el = time.perf_counter() - t0
                    eta = el / done * (len(jobs) - done)
                    print(f"  {sweep}: {done}/{len(jobs)} ({100*done/len(jobs):.0f}%), "
                          f"elapsed {el/60:.1f} min, about {eta/60:.1f} min left", flush=True)
        df = pd.DataFrame(rows).sort_values(["point", "instance", "method", "p"])
        df.to_csv(os.path.join(a.out_dir, f"exp1_{sweep}.csv"), index=False)
        print(f"{sweep}: done, {len(jobs)} instances in {(time.perf_counter()-t0)/60:.1f} min", flush=True)


if __name__ == "__main__":
    main()

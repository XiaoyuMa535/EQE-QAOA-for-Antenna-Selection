"""Exp 1: antenna selection performance (ideal simulation).

Sweeps (defaults N=8, L=3, K=2, 10 dB, p=3, i.i.d. Rayleigh, pairwise cost,
ring XY mixer in brickwork form, RX invalid codes remapped):
  A  SNR  in {-10, -5, 0, 5, 10, 15, 20} dB
  B  N    in {6, 8, 10, 12, 14, 16}        (L=3)
  C  L    in {2, 3, 4, 5}                  (N=10)
  D  p    in {1, ..., 6}                   (N=8, L=3)
Each point uses the same channel for every method. Original QAOA (N qubits,
full space) and EQE-QAOA (m qubits) are optimised separately from identical
starting parameters; exact equivalence means their curves should coincide.
EQE-RX is a hardware-oriented variant evaluated in Exp 4/5, not here (add
"rx_remap", "rx_penalty" to VARIANTS to include it).

Usage:  python experiments/exp1_performance.py OUT_DIR [N_INSTANCES] [N_WORKERS]
"""
import os, sys, json, time
from multiprocessing import Pool

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pandas as pd
from eqe_as.experiment import run_instance

DEFAULT = dict(N=8, L=3, K=2, snr_db=10, P_max=3)
SWEEPS = {
    "A_snr": [dict(DEFAULT, snr_db=s) for s in (-10, -5, 0, 5, 10, 15, 20)],
    "B_N":   [dict(DEFAULT, N=n) for n in (6, 8, 10, 12, 14, 16)],
    "C_L":   [dict(DEFAULT, N=10, L=l) for l in (2, 3, 4, 5)],
    "D_p":   [dict(DEFAULT, P_max=6)],
}
SWEEP_ID = {k: i for i, k in enumerate(SWEEPS)}
VARIANTS = ("qaoa", "eqe")


def _job(args):
    sweep, point_idx, inst, cfg = args
    seed = [2026, SWEEP_ID[sweep], point_idx, inst]       # reproducible, method-independent
    rows = run_instance(cfg["N"], cfg["L"], cfg["K"], cfg["snr_db"], cfg["P_max"], seed,
                        variants=VARIANTS)
    for r in rows:
        r.update(sweep=sweep, point=point_idx, instance=inst, seed=json.dumps(seed))
        r["params"] = json.dumps(r.get("params", []))
    return rows


def main(out_dir, n_instances=100, workers=2, sweeps=None):
    os.makedirs(out_dir, exist_ok=True)
    for sweep in (sweeps or SWEEPS):
        jobs = [(sweep, i, k, cfg) for i, cfg in enumerate(SWEEPS[sweep]) for k in range(n_instances)]
        t0 = time.perf_counter()
        with Pool(workers) as pool:
            rows = [r for rs in pool.imap_unordered(_job, jobs, chunksize=4) for r in rs]
        df = pd.DataFrame(rows).sort_values(["point", "instance", "method", "p"])
        df.to_csv(os.path.join(out_dir, f"exp1_{sweep}.csv"), index=False)
        print(f"{sweep}: {len(jobs)} instances, {time.perf_counter()-t0:.0f} s", flush=True)


if __name__ == "__main__":
    a = sys.argv[1:]
    main(a[0], int(a[1]) if len(a) > 1 else 100, int(a[2]) if len(a) > 2 else 2)

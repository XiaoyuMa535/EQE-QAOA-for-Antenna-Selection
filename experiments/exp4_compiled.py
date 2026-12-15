"""Exp 4: compiled circuit resources of Original QAOA, EQE-QAOA and EQE-RX.

The circuits are exactly the ones Exp 5 runs on IBM hardware: same (N, L),
channels, angles (ideal optimum), target and transpilation (see
eqe_as/hardware.py). Instances 0..k-1 here are instances 0..k-1 of Exp 5.

  Original QAOA  N qubits: Dicke state, cost RZ/RZZ (pairwise Ising),
                 ring XY mixer as XXPlusYY gates in brickwork form
  EQE-QAOA       m qubits: StatePreparation of the uniform state over M codes,
                 cost as Z-string phases, mixer V^+ U_M V as a dense UnitaryGate
  EQE-RX         m qubits: H on all qubits, same cost layer, RX(2 beta)

Target: by default the current ibm_quebec (Heron r2, 156 qubits, CZ) read
through a saved IBM account, with fractional gates (native RZZ, RX). Without an
account use --backend FakeMarrakesh (same generation and size); fractional
gates are then emulated (RZZ / RX added with the CZ / SX error rates).
Transpilation: optimization_level 3, the best of several seeds (fewest native
2Q gates, then depth).

Recorded per (N, L, p, method, instance, stage), stage = full (p layers +
measurement) / init / cost / mixer (one layer each, compiled on its own):
  logical_2q   2Q gates in the device basis without the coupling map
  native_2q    2Q gates after layout and routing; routing_2q = difference
  native_1q, native_depth, native_2q_depth, active_qubits
  esp          prod (1 - error) over gates and measurements (calibration data)
  transpile_s  wall time of the kept transpilation

Usage:
  python experiments/exp4_compiled.py OUT_DIR
         [--configs 6,2 8,2 12,2 16,2 20,2 24,2 6,3 8,3 10,3] [--p 1 2]
         [--instances 3] [--backend ibm_quebec | FakeMarrakesh] [--no-fractional]
         [--eqe-max-m 8] [--seeds 11 23 37 53] [--workers 1]
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")
import sys, json, time, argparse
from concurrent.futures import ProcessPoolExecutor, as_completed

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import pandas as pd
import eqe_as as E
from eqe_as import hardware as H
from eqe_as import circuits as C

STAGES = ("full", "init", "cost", "mixer")
DEFAULT_CONFIGS = ["6,2", "8,2", "12,2", "16,2", "20,2", "24,2", "6,3", "8,3", "10,3"]


def stage_circuits(method, I, theta):
    """{stage: QuantumCircuit}; 'full' carries p layers and measurement."""
    from qiskit import QuantumCircuit
    from qiskit.circuit.library import StatePreparation, UnitaryGate, XXPlusYYGate
    P = len(theta) // 2
    g0, b0 = float(theta[0]), float(theta[P])
    full = H.build_circuit(method, I, theta)
    if method == "qaoa":
        N = I.N
        init = C.dicke_circuit(N, I.L)
        const, h, J = I.ising
        cost = QuantumCircuit(N)
        for i in range(N):
            if abs(h[i]) > 0:
                cost.rz(-2 * g0 * h[i] / I.scale, i)
        for i in range(N):
            for j in range(i + 1, N):
                if abs(J[i, j]) > 0:
                    cost.rzz(-2 * g0 * J[i, j] / I.scale, i, j)
        mixer = QuantumCircuit(N)
        for lay in E.brickwork_layers(I.edges):
            for i, j in lay:
                mixer.append(XXPlusYYGate(2 * b0, 0.0), [i, j])
    else:
        sim = I.sims[method]
        m = sim.m
        init, cost, mixer = QuantumCircuit(m), QuantumCircuit(m), QuantumCircuit(m)
        if method == "eqe":
            init.append(StatePreparation(sim.psi0), range(m))
            mixer.append(UnitaryGate(sim.mixer_unitary(b0), check_input=False), range(m))
        else:
            init.h(range(m))
            mixer.rx(2 * b0, range(m))
        C.append_diagonal_phase(cost, range(m), sim.score, g0)
    return dict(full=full, init=init, cost=cost, mixer=mixer)


def run_task(N, L, inst, a):
    target, _, label = H.load_target(a.backend, a.fractional, a.instance_name)
    I = H.Instance(N, L, inst, a.K, a.snr_db)
    ang = I.angles(a.p, a.params)
    rows = []
    for meth in H.METHODS:
        if meth == "eqe" and I.m > a.eqe_max_m:
            continue
        for P in a.p:
            circs = stage_circuits(meth, I, ang[meth][P])
            for st in STAGES:
                if st != "full" and P != a.p[0]:
                    continue                      # one layer does not depend on p
                _, res = H.compile_best(circs[st], target, a.seeds)
                rows.append(dict(N=N, L=L, K=a.K, m=I.m, M=I.M, p=P, method=meth, instance=inst,
                                 stage=st, backend=label, params=a.params, **res))
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("out_dir")
    ap.add_argument("--configs", nargs="+", default=DEFAULT_CONFIGS)
    ap.add_argument("--p", nargs="+", type=int, default=[1, 2])
    ap.add_argument("--instances", type=int, default=3)
    ap.add_argument("--K", type=int, default=3)
    ap.add_argument("--snr-db", type=float, default=10.0)
    ap.add_argument("--backend", default="ibm_quebec",
                    help="IBM device (needs a saved account) or a fake backend, e.g. FakeMarrakesh")
    ap.add_argument("--instance-name", default=None, help="IBM instance (CRN) if not the default")
    ap.add_argument("--no-fractional", dest="fractional", action="store_false")
    ap.add_argument("--seeds", nargs="+", type=int, default=[11, 23, 37, 53])
    ap.add_argument("--eqe-max-m", type=int, default=8,
                    help="skip EQE-QAOA (dense mixer synthesis) above this many qubits")
    ap.add_argument("--params", choices=["optimized", "random"], default="optimized")
    ap.add_argument("--workers", type=int, default=1)
    a = ap.parse_args(argv)
    a.p = sorted(set(a.p))
    configs = [tuple(int(v) for v in c.split(",")) for c in a.configs]
    os.makedirs(a.out_dir, exist_ok=True)

    _, _, label = H.load_target(a.backend, a.fractional, a.instance_name)   # fail early
    with open(os.path.join(a.out_dir, "exp4_config.json"), "w") as fh:
        json.dump(dict(vars(a), configs=configs, backend_label=label, cost="pairwise",
                       mixer="ring XY brickwork", opt_level=3, rx_invalid="remap"), fh, indent=2)
    tasks = [(N, L, i) for N, L in configs for i in range(a.instances)]
    print(f"{len(tasks)} tasks: configs {configs}, p {a.p}, {a.instances} instance(s), "
          f"target {label}, {a.workers} worker(s)", flush=True)
    rows, t0 = [], time.perf_counter()
    out = os.path.join(a.out_dir, "exp4_results.csv")

    def done(r, k):
        rows.extend(r)
        pd.DataFrame(rows).to_csv(out, index=False)
        el = time.perf_counter() - t0
        f = [x for x in r if x["stage"] == "full" and x["p"] == a.p[0]]
        s = "  ".join(f"{x['method']}:{x['native_2q']}" for x in f)
        print(f"[{k}/{len(tasks)}] N={r[0]['N']} L={r[0]['L']} inst={r[0]['instance']}  "
              f"2Q@p={a.p[0]}  {s}   elapsed {el/60:.1f} min, "
              f"about {el/k*(len(tasks)-k)/60:.1f} min left", flush=True)

    if a.workers > 1:
        with ProcessPoolExecutor(a.workers) as ex:
            futs = [ex.submit(run_task, N, L, i, a) for N, L, i in tasks]
            for k, fu in enumerate(as_completed(futs), 1):
                done(fu.result(), k)
    else:
        for k, (N, L, i) in enumerate(tasks, 1):
            done(run_task(N, L, i, a), k)
    print("wrote", out)


if __name__ == "__main__":
    main()

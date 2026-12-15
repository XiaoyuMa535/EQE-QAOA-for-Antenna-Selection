"""Exp 4: compiled circuit resources of Original QAOA, EQE-QAOA and EQE-RX.

For antenna-selection instances (i.i.d. Rayleigh, K users, 10 dB, pairwise cost)
the three circuits are built exactly as they would be run on hardware and
transpiled for one IBM backend (default FakeQuebec, native 2Q gate ECR):

  Original QAOA  N qubits: Dicke state (Baertschi-Eidenbenz), cost layer RZ/RZZ
                 (pairwise Ising), ring XY mixer as XXPlusYY gates in brickwork form
  EQE-QAOA       m qubits: StatePreparation of the uniform state over M codes,
                 cost layer as Z-string phases (Walsh), mixer V^+ U_M V as a
                 dense m-qubit UnitaryGate (synthesised by the transpiler)
  EQE-RX         m qubits: H on all qubits, same cost layer, RX(2 beta) on all qubits

Transpilation: optimization_level 3, several transpiler seeds, the one with the
fewest native 2Q gates is kept (ties: depth). Dynamical decoupling / twirling off.

Measured for every (N, L, p, method, instance) and every stage:
  stage = full     complete circuit with p layers and final measurement
          init     initial-state preparation only
          cost     one cost layer only
          mixer    one mixer layer only
  logical_2q       2Q gates after optimisation into the backend basis, no
                   coupling map (what the circuit needs before routing)
  native_2q        2Q gates after layout and routing on the backend
  routing_2q       native_2q - logical_2q (SWAP overhead, can be < 0 by chance)
  native_depth, native_2q_depth, native_1q, active_qubits
  esp              estimated success probability = prod (1 - error) over all
                   gates and measurements, from the backend's calibration data
  transpile_s      wall time of the kept transpilation

Circuit angles: by default the ideal optimum found by the same optimiser as in
Exp 1 (EQE-QAOA and Original QAOA share it; EQE-RX is optimised on its own),
so the circuits are the ones Exp 5 would run. `--params random` uses random
angles instead; resource counts barely depend on the angles.

Usage:
  python experiments/exp4_compiled.py OUT_DIR
         [--configs 6,2 8,2 6,3 8,3 10,3 12,3] [--p 1 2 3] [--instances 3]
         [--backend FakeQuebec] [--seeds 11 23 37 53] [--eqe-max-m 8]
         [--params optimized] [--workers 1]
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")
import sys, json, time, argparse
from math import comb
from concurrent.futures import ProcessPoolExecutor, as_completed

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import pandas as pd
import eqe_as as E
from eqe_as import circuits as C

METHODS = ("qaoa", "eqe", "rx")
STAGES = ("full", "init", "cost", "mixer")
SKIP_OPS = {"barrier", "delay", "reset"}


# ------------------------------------------------------------------ backend
def get_backend(name):
    if name.lower().startswith("fake"):
        import qiskit_ibm_runtime.fake_provider as fp
        return getattr(fp, name)()
    from qiskit_ibm_runtime import QiskitRuntimeService     # real backend: only its target is used
    return QiskitRuntimeService().backend(name)


def basis_gates(backend):
    return [g for g in backend.operation_names
            if g not in ("measure", "delay", "reset", "barrier", "if_else", "for_loop",
                         "switch_case", "while_loop", "box")]


def esp(t, target):
    """Estimated success probability of a transpiled circuit."""
    p, qidx = 1.0, {q: i for i, q in enumerate(t.qubits)}
    for ins in t.data:
        name = ins.operation.name
        if name in SKIP_OPS or name not in target:
            continue
        qargs = tuple(qidx[q] for q in ins.qubits)
        props = target[name].get(qargs)
        if props is not None and props.error is not None:
            p *= 1.0 - props.error
    return p


def count(t):
    two = sum(1 for ins in t.data if ins.operation.num_qubits == 2)
    one = sum(1 for ins in t.data
              if ins.operation.num_qubits == 1 and ins.operation.name not in SKIP_OPS | {"measure"})
    qidx = {q: i for i, q in enumerate(t.qubits)}
    active = {qidx[q] for ins in t.data if ins.operation.name not in SKIP_OPS for q in ins.qubits}
    return dict(native_2q=two, native_1q=one, native_depth=t.depth(),
                native_2q_depth=t.depth(lambda ins: ins.operation.num_qubits == 2),
                active_qubits=len(active))


def compile_once(qc, backend, seeds, basis):
    """Best routed transpilation over seeds + the unrouted 2Q count."""
    from qiskit import transpile
    best = None
    for s in seeds:
        t0 = time.perf_counter()
        t = transpile(qc, backend=backend, optimization_level=3, seed_transpiler=s)
        dt = time.perf_counter() - t0
        c = count(t)
        key = (c["native_2q"], c["native_depth"], s)
        if best is None or key < best[0]:
            best = (key, t, dict(c, seed=s, transpile_s=dt))
    _, t, res = best
    logical = min(sum(1 for ins in transpile(qc, basis_gates=basis, optimization_level=3,
                                             seed_transpiler=s).data
                      if ins.operation.num_qubits == 2) for s in seeds)
    res.update(logical_2q=logical, routing_2q=res["native_2q"] - logical,
               esp=esp(t, backend.target), logical_qubits=qc.num_qubits)
    return res


# ------------------------------------------------------------------ circuits
def stage_circuits(method, sim, N, L, edges, ising, scale, gam, bet):
    """{stage: QuantumCircuit}. 'full' carries p layers and measurement."""
    from qiskit import QuantumCircuit
    from qiskit.circuit.library import StatePreparation, UnitaryGate, XXPlusYYGate
    g0, b0 = float(gam[0]), float(bet[0])
    if method == "qaoa":
        full = C.original_qaoa_circuit(N, L, edges, None, gam, bet, measure=True,
                                       ising=ising, scale=scale)
        init = C.dicke_circuit(N, L)
        const, h, J = ising
        cost = QuantumCircuit(N)
        for i in range(N):
            if abs(h[i]) > 0:
                cost.rz(-2 * g0 * h[i] / scale, i)
        for i in range(N):
            for j in range(i + 1, N):
                if abs(J[i, j]) > 0:
                    cost.rzz(-2 * g0 * J[i, j] / scale, i, j)
        mixer = QuantumCircuit(N)
        for lay in E.brickwork_layers(edges):
            for i, j in lay:
                mixer.append(XXPlusYYGate(2 * b0, 0.0), [i, j])
    else:
        m = sim.m
        full = (C.eqe_qaoa_circuit if method == "eqe" else C.eqe_rx_circuit)(sim, gam, bet, measure=True)
        init = QuantumCircuit(m)
        if method == "eqe":
            init.append(StatePreparation(sim.psi0), range(m))
        else:
            init.h(range(m))
        cost = QuantumCircuit(m)
        C.append_diagonal_phase(cost, range(m), sim.score, g0)
        mixer = QuantumCircuit(m)
        if method == "eqe":
            mixer.append(UnitaryGate(sim.mixer_unitary(b0), check_input=False), range(m))
        else:
            mixer.rx(2 * b0, range(m))
    return dict(full=full, init=init, cost=cost, mixer=mixer)


# ------------------------------------------------------------------ one task
def sample_feasible(N, L, n, rng):
    X = np.zeros((n, N))
    for r in range(n):
        X[r, rng.choice(N, L, replace=False)] = 1
    return X


def run_task(N, L, inst, P_list, a):
    backend = get_backend(a.backend)
    basis = basis_gates(backend)
    rng = np.random.default_rng([2026, 4, N, L, inst])
    G = E.rayleigh_channel(N, a.K, rng)
    snr = E.db2lin(a.snr_db)
    coeffs = E.pairwise_coefficients(G, snr)
    zf = E.feasible_states(N, L)
    f_feas = E.cost_values(G, snr, E.int_to_bits(zf, N), "pairwise", coeffs)
    X = sample_feasible(N, L, 200, rng) if comb(N, L) > 200 else E.int_to_bits(zf, N)
    _, scale = E.cost_scale(E.cost_values(G, snr, X, "pairwise", coeffs))
    edges = E.mixer_edges(N, "ring")
    ising = E.pairwise_ising(*coeffs)
    sims = {"eqe": E.EQEQAOA(N, L, edges, f_feas, scale, "trotter"),
            "rx": E.EQEQAOA_RX(N, L, f_feas, scale, "remap")}
    sims["qaoa"] = sims["eqe"]                    # same angles; circuit built on N qubits
    m, M = sims["eqe"].m, comb(N, L)

    Pmax = max(P_list)
    params = {}
    for meth in ("eqe", "rx"):
        if a.params == "optimized":
            res = E.optimize_layerwise(sims[meth], Pmax, np.random.default_rng([2026, 4, N, L, inst, 1]))
            params[meth] = {P: res[P][0] for P in P_list}
        else:
            r = np.random.default_rng([2026, 4, N, L, inst, 2])
            params[meth] = {P: np.r_[r.uniform(-np.pi, np.pi, P), r.uniform(-np.pi / 2, np.pi / 2, P)]
                            for P in P_list}
    params["qaoa"] = params["eqe"]

    rows = []
    for meth in METHODS:
        if meth == "eqe" and m > a.eqe_max_m:
            continue
        for P in P_list:
            th = params[meth][P]
            circs = stage_circuits(meth, sims[meth], N, L, edges, ising, scale, th[:P], th[P:])
            for st in STAGES:
                if st != "full" and P != P_list[0]:
                    continue                       # per-layer stages do not depend on p
                res = compile_once(circs[st], backend, a.seeds, basis)
                rows.append(dict(N=N, L=L, K=a.K, m=m, M=M, p=P, method=meth, instance=inst,
                                 stage=st, backend=a.backend, params=a.params, **res))
    return rows


def _check_original(N=6, L=2):
    """Built stage circuits compose to the full circuit (sanity check, ideal)."""
    from qiskit.quantum_info import Statevector
    a = argparse.Namespace(K=3, snr_db=10.0)
    rng = np.random.default_rng(0)
    G = E.rayleigh_channel(N, a.K, rng); snr = E.db2lin(a.snr_db)
    coeffs = E.pairwise_coefficients(G, snr); ising = E.pairwise_ising(*coeffs)
    edges = E.mixer_edges(N, "ring")
    f_full = E.cost_values(G, snr, E.int_to_bits(np.arange(1 << N), N), "pairwise", coeffs)
    sim = E.FullQAOA(N, L, edges, f_full, 1.3, "trotter")
    c = stage_circuits("qaoa", None, N, L, edges, ising, 1.3, [0.4], [0.7])
    qc = c["init"].compose(c["cost"]).compose(c["mixer"])
    f = abs(np.vdot(Statevector.from_instruction(qc).data, sim.state(np.r_[0.4, 0.7]))) ** 2
    assert f > 1 - 1e-10, f


# ------------------------------------------------------------------ main
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("out_dir")
    ap.add_argument("--configs", nargs="+", default=["6,2", "8,2", "6,3", "8,3", "10,3", "12,3"])
    ap.add_argument("--p", nargs="+", type=int, default=[1, 2, 3])
    ap.add_argument("--instances", type=int, default=3)
    ap.add_argument("--K", type=int, default=3)
    ap.add_argument("--snr-db", type=float, default=10.0)
    ap.add_argument("--backend", default="FakeQuebec")
    ap.add_argument("--seeds", nargs="+", type=int, default=[11, 23, 37, 53])
    ap.add_argument("--eqe-max-m", type=int, default=8,
                    help="skip EQE-QAOA (dense mixer synthesis) above this many qubits")
    ap.add_argument("--params", choices=["optimized", "random"], default="optimized")
    ap.add_argument("--workers", type=int, default=1)
    a = ap.parse_args(argv)
    a.p = sorted(set(a.p))
    configs = [tuple(int(v) for v in c.split(",")) for c in a.configs]
    os.makedirs(a.out_dir, exist_ok=True)
    _check_original()

    with open(os.path.join(a.out_dir, "exp4_config.json"), "w") as fh:
        json.dump(dict(vars(a), configs=configs, cost="pairwise", mixer="ring XY brickwork",
                       opt_level=3, rx_invalid="remap"), fh, indent=2)
    tasks = [(N, L, i) for N, L in configs for i in range(a.instances)]
    print(f"{len(tasks)} tasks: configs {configs}, p {a.p}, {a.instances} instance(s), "
          f"backend {a.backend}, {a.workers} worker(s)", flush=True)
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
            futs = [ex.submit(run_task, N, L, i, a.p, a) for N, L, i in tasks]
            for k, fu in enumerate(as_completed(futs), 1):
                done(fu.result(), k)
    else:
        for k, (N, L, i) in enumerate(tasks, 1):
            done(run_task(N, L, i, a.p, a), k)
    print("wrote", out)


if __name__ == "__main__":
    main()

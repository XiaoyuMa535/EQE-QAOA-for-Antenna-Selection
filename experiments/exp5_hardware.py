"""Exp 5: Original QAOA, EQE-QAOA and EQE-RX on IBM hardware, from small to large N.

Steps (each is a sub-command; all state lives in OUT_DIR, so any step can be
re-run or resumed):

  prepare   build the instances, optimise the angles in the ideal model, build and
            transpile every circuit for the device (same code as Exp 4), store
            them as QPY plus a manifest, and compute the ideal and random-baseline
            metrics                          -> prepared/, exp5_ideal.csv
  simulate  optional dry run on a local noisy simulator (Aer density matrix with
            the noise model of a fake Heron r2 backend; only circuits with at
            most --max-active routed qubits, i.e. the small (N, L)); no QPU time
                                             -> counts_sim/
  submit    send the circuits to the device with SamplerV2, one job per (N, L);
            --pilot sends only the first instance of the first (N, L) and waits
            for it, then prints the QPU seconds it cost    -> jobs.json
  fetch     download finished jobs (safe to call repeatedly)
                                             -> counts/, usage in jobs.json
  analyze   decode the counts and compute all metrics     -> exp5_results.csv

Methods: Original QAOA (N qubits) and EQE-RX (m qubits) at every (N, L);
EQE-QAOA (dense mapped mixer) only where m <= --eqe-max-m (default 5), since its
compiled circuit grows like 4^m (Exp 4).

Angles: ideal optimum, optimised on m qubits. Original QAOA uses the EQE-QAOA
angles (the two evolutions are exactly equivalent), so no 2^N simulation is
needed even at N = 24. EQE-RX is optimised on its own.

Metrics per (N, L, p, method, channel) and source (ideal / hardware / noisy_sim):
  p_feasible     share of shots that decode to a valid antenna subset
  ratio          E[C] / C*, invalid shots count as capacity 0
  ratio_post     the same over valid shots only (post-selection)
  p_opt          probability of the optimal subset (random selection: 1/M)
  best_ratio     best capacity among the shots / C* (ideal: expected value)
  retention      (E_src - E_rand) / (E_ideal - E_rand): share of the ideal QAOA
                 gain over random selection kept on the device (1 = all, 0 = none)
  retention_post the same with post-selected expectations
Random baseline = uniformly random valid subset (classical random selection).

Usage:
  python experiments/exp5_hardware.py prepare  OUT [--backend ibm_quebec] [--configs ...]
                                              [--p 1 2] [--instances 10] [--workers 4]
  python experiments/exp5_hardware.py simulate OUT [--noise FakeMarrakesh] [--shots 4096]
  python experiments/exp5_hardware.py submit   OUT --pilot
  python experiments/exp5_hardware.py submit   OUT [--configs 6,2 8,2 ...] [--shots 4096]
  python experiments/exp5_hardware.py fetch    OUT
  python experiments/exp5_hardware.py analyze  OUT
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")
import sys, json, time, argparse
from datetime import datetime
from concurrent.futures import ProcessPoolExecutor, as_completed

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import pandas as pd
from eqe_as import hardware as H

DEFAULT_CONFIGS = ["6,2", "8,2", "12,2", "16,2", "20,2", "24,2", "6,3", "8,3", "10,3"]


def key(N, L):
    return f"N{N}_L{L}"


def load_json(path, default):
    if os.path.exists(path):
        with open(path) as fh:
            return json.load(fh)
    return default


def save_json(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(obj, fh, indent=2)
    os.replace(tmp, path)


# ======================================================================= prepare
def prepare_task(N, L, inst, cfg):
    """Angles, ideal metrics and transpiled circuits of one channel."""
    target, _, _ = H.load_target(cfg["backend"], cfg["fractional"], cfg["instance_name"])
    I = H.Instance(N, L, inst, cfg["K"], cfg["snr_db"])
    ang = I.angles(cfg["p"])
    rand = H.random_baseline(I, cfg["shots"])
    circs, rows, ideal = [], [], []
    ideal.append(dict(N=N, L=L, m=I.m, M=I.M, p=0, method="random", instance=inst, source="random",
                      p_feasible=1.0, E_cap=rand["E_cap"], ratio=rand["E_cap"] / I.C_opt,
                      E_cap_post=rand["E_cap"], ratio_post=rand["E_cap"] / I.C_opt,
                      p_opt=rand["p_opt"], best_of_shots=rand["best_of_shots"],
                      best_ratio=rand["best_of_shots"] / I.C_opt, C_opt=I.C_opt))
    for meth in H.METHODS:
        if meth == "eqe" and I.m > cfg["eqe_max_m"]:
            continue
        for P in cfg["p"]:
            th = ang[meth][P]
            pf, pb = I.ideal_distribution(meth, th)
            s = H.summarize(I, pf, pb, cfg["shots"])
            ideal.append(dict(N=N, L=L, m=I.m, M=I.M, p=P, method=meth, instance=inst,
                              source="ideal", C_opt=I.C_opt, **s))
            t, res = H.compile_best(H.build_circuit(meth, I, th), target, cfg["seeds"], logical=False)
            t.name = f"{key(N, L)}_{meth}_p{P}_i{inst}"
            circs.append(t)
            rows.append(dict(N=N, L=L, m=I.m, M=I.M, p=P, method=meth, instance=inst,
                             name=t.name, theta=json.dumps([float(v) for v in th]), **res))
    return N, L, inst, circs, rows, ideal


def cmd_prepare(a):
    from qiskit import qpy
    configs = [tuple(int(v) for v in c.split(",")) for c in a.configs]
    _, _, label = H.load_target(a.backend, a.fractional, a.instance_name)
    cfg = dict(backend=a.backend, backend_label=label, fractional=a.fractional,
               instance_name=a.instance_name, K=a.K, snr_db=a.snr_db, p=sorted(set(a.p)),
               instances=a.instances, eqe_max_m=a.eqe_max_m, seeds=a.seeds, shots=a.shots,
               configs=configs, cost="pairwise", mixer="ring XY brickwork", rx_invalid="remap",
               prepared=datetime.now().isoformat(timespec="seconds"))
    pdir = os.path.join(a.out_dir, "prepared")
    os.makedirs(pdir, exist_ok=True)
    save_json(os.path.join(a.out_dir, "exp5_config.json"), cfg)
    tasks = [(N, L, i) for N, L in configs for i in range(a.instances)]
    print(f"prepare: {len(tasks)} channels, configs {configs}, p {cfg['p']}, target {label}", flush=True)
    by_cfg, man, ideal, t0 = {}, [], [], time.perf_counter()

    def done(res, k):
        N, L, inst, circs, rows, idl = res
        by_cfg.setdefault((N, L), []).append((inst, circs, rows))
        ideal.extend(idl)
        el = time.perf_counter() - t0
        twoq = "  ".join(f"{r['method']}p{r['p']}:{r['native_2q']}" for r in rows)
        print(f"[{k}/{len(tasks)}] N={N} L={L} inst={inst}  2Q {twoq}   "
              f"elapsed {el/60:.1f} min, about {el/k*(len(tasks)-k)/60:.1f} min left", flush=True)

    if a.workers > 1:
        with ProcessPoolExecutor(a.workers) as ex:
            futs = [ex.submit(prepare_task, N, L, i, cfg) for N, L, i in tasks]
            for k, fu in enumerate(as_completed(futs), 1):
                done(fu.result(), k)
    else:
        for k, (N, L, i) in enumerate(tasks, 1):
            done(prepare_task(N, L, i, cfg), k)

    for (N, L), items in sorted(by_cfg.items()):
        circs = []
        for inst, cs, rows in sorted(items, key=lambda t: t[0]):
            for c, r in zip(cs, rows):
                man.append(dict(r, config=key(N, L), index=len(circs)))
                circs.append(c)
        with open(os.path.join(pdir, key(N, L) + ".qpy"), "wb") as fh:
            qpy.dump(circs, fh)
    pd.DataFrame(man).to_csv(os.path.join(pdir, "manifest.csv"), index=False)
    pd.DataFrame(ideal).to_csv(os.path.join(a.out_dir, "exp5_ideal.csv"), index=False)
    M = pd.DataFrame(man)
    print("\nnative 2Q gates / ESP (median over channels):")
    print(M.groupby(["L", "N", "m", "method", "p"])[["native_2q", "esp"]].median().round(3).to_string())
    print(f"\n{len(M)} circuits in {len(by_cfg)} QPY file(s) under {pdir}")


def load_circuits(out_dir, k):
    from qiskit import qpy
    with open(os.path.join(out_dir, "prepared", k + ".qpy"), "rb") as fh:
        return qpy.load(fh)


# ======================================================================= simulate
def cmd_simulate(a):
    """Noisy dry run. Density-matrix simulation of the active qubits, so only small
    circuits (<= --max-active qubits after routing) are simulated; larger ones are skipped."""
    from qiskit_aer import AerSimulator
    from qiskit_aer.noise import NoiseModel
    import qiskit_ibm_runtime.fake_provider as fp
    man = pd.read_csv(os.path.join(a.out_dir, "prepared", "manifest.csv"))
    nm = NoiseModel.from_backend(getattr(fp, a.noise)())
    sim = AerSimulator(method="density_matrix", noise_model=nm, seed_simulator=a.seed,
                       basis_gates=sorted({"cz", "ecr", "rz", "sx", "x", "id", "rzz", "rx"}))
    cdir = os.path.join(a.out_dir, "counts_sim")
    os.makedirs(cdir, exist_ok=True)
    for k in sorted(man.config.unique()):
        if a.configs and k not in {key(*map(int, c.split(","))) for c in a.configs}:
            continue
        circs = load_circuits(a.out_dir, k)
        rows = man[man.config == k]
        idx = [int(i) for i, act in zip(rows["index"], rows.active_qubits) if act <= a.max_active]
        if not idx:
            print(f"{k}: skipped (more than {a.max_active} active qubits)")
            continue
        t0 = time.perf_counter()
        res = sim.run([circs[i] for i in idx], shots=a.shots).result()
        counts = [res.get_counts(j) for j in range(len(idx))]
        save_json(os.path.join(cdir, k + ".json"), dict(config=k, shots=a.shots, noise=a.noise,
                                                        indices=idx, counts=counts))
        print(f"{k}: {len(idx)}/{len(circs)} circuits simulated with {a.noise} noise "
              f"({time.perf_counter()-t0:.0f} s)", flush=True)


# ======================================================================= submit
def _sampler(be, mode, shots):
    from qiskit_ibm_runtime import SamplerV2
    s = SamplerV2(mode=mode)
    s.options.default_shots = shots
    s.options.dynamical_decoupling.enable = False
    s.options.twirling.enable_gates = False
    s.options.twirling.enable_measure = False
    return s


def _usage(job):
    for f in (lambda j: j.usage(), lambda j: j.metrics()["usage"]["quantum_seconds"]):
        try:
            v = f(job)
            if v is not None:
                return float(v)
        except Exception:
            pass
    return None


def cmd_submit(a):
    from qiskit_ibm_runtime import Batch
    cfg = load_json(os.path.join(a.out_dir, "exp5_config.json"), None)
    if cfg is None:
        sys.exit("run `prepare` first")
    if cfg["backend"].startswith("Fake"):
        sys.exit("the circuits were prepared for a fake backend; re-run prepare with --backend ibm_quebec")
    _, be, label = H.load_target(cfg["backend"], cfg["fractional"], cfg["instance_name"])
    man = pd.read_csv(os.path.join(a.out_dir, "prepared", "manifest.csv"))
    jpath = os.path.join(a.out_dir, "jobs.json")
    jobs = load_json(jpath, {})
    keys = sorted(man.config.unique(), key=lambda k: (int(k.split("_L")[1]), int(k[1:].split("_")[0])))
    if a.configs:
        want = {key(*map(int, c.split(","))) for c in a.configs}
        keys = [k for k in keys if k in want]

    if a.pilot:
        k = keys[0]
        circs = load_circuits(a.out_dir, k)
        sel = man[(man.config == k) & (man.instance == man[man.config == k].instance.min())]
        pub = [circs[i] for i in sel["index"]]
        print(f"pilot: {len(pub)} circuits of {k} on {label}, {a.shots} shots each; waiting ...", flush=True)
        with Batch(backend=be) as batch:
            job = _sampler(be, batch, a.shots).run(pub)
        jobs["pilot_" + k] = dict(job_id=job.job_id(), config=k, indices=[int(i) for i in sel["index"]],
                                  shots=a.shots, backend=label, pilot=True,
                                  submitted=datetime.now().isoformat(timespec="seconds"))
        save_json(jpath, jobs)
        job.result()
        q = _usage(job)
        jobs["pilot_" + k]["quantum_seconds"] = q
        save_json(jpath, jobs)
        n_all = len(man)
        print(f"pilot done: job {job.job_id()}, QPU usage {q} s for {len(pub)} circuits")
        if q:
            print(f"-> about {q/len(pub):.2f} s per circuit; all {n_all} circuits: "
                  f"about {q/len(pub)*n_all/60:.1f} min of QPU time")
        print("run `fetch` to store its counts (they are analysed like any other job)")
        return

    with Batch(backend=be) as batch:
        sampler = _sampler(be, batch, a.shots)
        for k in keys:
            if k in jobs and not a.resubmit:
                print(f"{k}: already submitted as {jobs[k]['job_id']} (use --resubmit to send again)")
                continue
            circs = load_circuits(a.out_dir, k)
            job = sampler.run(circs)
            jobs[k] = dict(job_id=job.job_id(), config=k, indices=list(range(len(circs))),
                           shots=a.shots, backend=label, pilot=False,
                           submitted=datetime.now().isoformat(timespec="seconds"))
            save_json(jpath, jobs)
            print(f"{k}: {len(circs)} circuits -> job {job.job_id()}", flush=True)
    print("submitted; run `fetch` later (it can be run any number of times)")


# ======================================================================= fetch
def cmd_fetch(a):
    from qiskit_ibm_runtime import QiskitRuntimeService
    cfg = load_json(os.path.join(a.out_dir, "exp5_config.json"), None)
    service = QiskitRuntimeService(instance=cfg["instance_name"]) if cfg["instance_name"] else QiskitRuntimeService()
    jpath = os.path.join(a.out_dir, "jobs.json")
    jobs = load_json(jpath, {})
    cdir = os.path.join(a.out_dir, "counts")
    os.makedirs(cdir, exist_ok=True)
    total = 0.0
    for name, info in jobs.items():
        out = os.path.join(cdir, name + ".json")
        if os.path.exists(out):
            total += info.get("quantum_seconds") or 0
            print(f"{name}: already fetched")
            continue
        job = service.job(info["job_id"])
        st = str(job.status())
        if "DONE" not in st.upper():
            print(f"{name}: {st}")
            continue
        res = job.result()
        counts = [pub.data.meas.get_counts() for pub in res]
        save_json(out, dict(shots=info["shots"], job_id=info["job_id"], indices=info["indices"],
                            config=info["config"], counts=counts))
        info["quantum_seconds"] = _usage(job)
        info["fetched"] = datetime.now().isoformat(timespec="seconds")
        save_json(jpath, jobs)
        total += info["quantum_seconds"] or 0
        print(f"{name}: {len(counts)} results saved, QPU {info['quantum_seconds']} s")
    print(f"QPU time of the fetched jobs: {total/60:.1f} min")


# ======================================================================= analyze
def _collect(out_dir, sub):
    """{(config, index): counts} from all count files of one source (later files win)."""
    d = os.path.join(out_dir, sub)
    got = {}
    if not os.path.isdir(d):
        return got
    for f in sorted(os.listdir(d), key=lambda f: (not f.startswith("pilot"), f)):
        j = load_json(os.path.join(d, f), {})
        k = j.get("config", f[:-5])
        idx = j.get("indices", list(range(len(j["counts"]))))
        for i, c in zip(idx, j["counts"]):
            got[(k, int(i))] = c
    return got


def cmd_analyze(a):
    cfg = load_json(os.path.join(a.out_dir, "exp5_config.json"), None)
    man = pd.read_csv(os.path.join(a.out_dir, "prepared", "manifest.csv"))
    ideal = pd.read_csv(os.path.join(a.out_dir, "exp5_ideal.csv"))
    sources = {"hardware": _collect(a.out_dir, "counts"), "noisy_sim": _collect(a.out_dir, "counts_sim")}
    if not any(sources.values()):
        sys.exit("no counts yet: run `fetch` (hardware) or `simulate`")
    rows, insts = [], {}
    for _, r in man.iterrows():
        for src, got in sources.items():
            c = got.get((r.config, int(r["index"])))
            if c is None:
                continue
            ik = (int(r.N), int(r.L), int(r.instance))
            if ik not in insts:
                insts[ik] = H.Instance(*ik, cfg["K"], cfg["snr_db"])
            I = insts[ik]
            n, bad = H.decode_counts(r.method, I, c)
            shots = int(n.sum() + bad)
            best = float(I.cap[n > 0].max()) if n.any() else 0.0
            s = H.summarize(I, n / shots, bad / shots, shots, best_observed=best)
            rows.append(dict(N=int(r.N), L=int(r.L), m=int(r.m), M=int(r.M), p=int(r.p),
                             method=r.method, instance=int(r.instance), source=src, shots=shots,
                             C_opt=I.C_opt, native_2q=r.native_2q, esp=r.esp, **s))
    D = pd.concat([ideal, pd.DataFrame(rows)], ignore_index=True)
    rnd = D[D.source == "random"].set_index(["N", "L", "instance"])
    idl = D[D.source == "ideal"].set_index(["N", "L", "instance", "method", "p"])
    ret, retp = [], []
    for _, r in D.iterrows():
        if r.source in ("random",):
            ret.append(np.nan); retp.append(np.nan); continue
        b = rnd.loc[(r.N, r.L, r.instance)]
        i = idl.loc[(r.N, r.L, r.instance, r.method, r.p)]
        ret.append((r.E_cap - b.E_cap) / (i.E_cap - b.E_cap))
        retp.append((r.E_cap_post - b.E_cap) / (i.E_cap_post - b.E_cap))
    D["retention"], D["retention_post"] = ret, retp
    out = os.path.join(a.out_dir, "exp5_results.csv")
    D.to_csv(out, index=False)
    print("wrote", out)
    S = (D[D.source != "random"].groupby(["L", "N", "m", "p", "method", "source"])
         [["p_feasible", "ratio", "ratio_post", "retention", "p_opt"]].mean().round(3))
    print(S.to_string())


# ======================================================================= main
def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    pp = sub.add_parser("prepare")
    pp.add_argument("out_dir")
    pp.add_argument("--configs", nargs="+", default=DEFAULT_CONFIGS)
    pp.add_argument("--p", nargs="+", type=int, default=[1, 2])
    pp.add_argument("--instances", type=int, default=10)
    pp.add_argument("--K", type=int, default=3)
    pp.add_argument("--snr-db", type=float, default=10.0)
    pp.add_argument("--backend", default="ibm_quebec")
    pp.add_argument("--instance-name", default=None)
    pp.add_argument("--no-fractional", dest="fractional", action="store_false")
    pp.add_argument("--eqe-max-m", type=int, default=5)
    pp.add_argument("--seeds", nargs="+", type=int, default=[11, 23, 37, 53])
    pp.add_argument("--shots", type=int, default=4096, help="used for the ideal best-of-shots value")
    pp.add_argument("--workers", type=int, default=1)
    sp = sub.add_parser("simulate")
    sp.add_argument("out_dir")
    sp.add_argument("--noise", default="FakeMarrakesh")
    sp.add_argument("--shots", type=int, default=4096)
    sp.add_argument("--seed", type=int, default=2026)
    sp.add_argument("--max-active", type=int, default=10,
                    help="simulate only circuits with at most this many active qubits")
    sp.add_argument("--configs", nargs="+", default=None)
    up = sub.add_parser("submit")
    up.add_argument("out_dir")
    up.add_argument("--pilot", action="store_true")
    up.add_argument("--shots", type=int, default=4096)
    up.add_argument("--configs", nargs="+", default=None)
    up.add_argument("--resubmit", action="store_true")
    fp_ = sub.add_parser("fetch")
    fp_.add_argument("out_dir")
    an = sub.add_parser("analyze")
    an.add_argument("out_dir")
    a = ap.parse_args(argv)
    os.makedirs(a.out_dir, exist_ok=True)
    {"prepare": cmd_prepare, "simulate": cmd_simulate, "submit": cmd_submit,
     "fetch": cmd_fetch, "analyze": cmd_analyze}[a.cmd](a)


if __name__ == "__main__":
    main()

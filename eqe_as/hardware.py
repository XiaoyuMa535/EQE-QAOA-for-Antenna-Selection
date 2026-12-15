"""Shared pieces of Exp 4 (compiled resources) and Exp 5 (IBM hardware).

Both experiments use the same instances, angles and compilation, so every row
of the Exp 4 table is a circuit that Exp 5 runs.

  load_target     IBM backend target: the real device (via a saved
                  QiskitRuntimeService account, fractional gates RZZ / RX on
                  by default) or a fake backend ("FakeMarrakesh", same Heron r2
                  generation and size as today's ibm_quebec); `fractional` on a
                  fake backend adds RZZ / RX with the CZ / SX error rates
  Instance        one channel, its pairwise cost, exact capacities, optimum
  angles          ideal-optimal QAOA angles; Original QAOA and EQE-QAOA share
                  them (exactly equivalent evolutions, so they are optimised on
                  m qubits), EQE-RX is optimised on its own
  build_circuit   the measured circuit of a method
  compile_best    transpile with several seeds, keep the fewest native 2Q gates
  decode_counts   hardware counts -> feasible index (colex rank) or -1
  summarize       metrics of a distribution over feasible indices
"""
import copy
from math import comb

import numpy as np

from . import circuits as C
from .baselines import exhaustive
from .channel import capacity_batch, db2lin, int_to_bits, rayleigh_channel
from .cost import cost_values, pairwise_coefficients, pairwise_ising
from .mixer import mixer_edges
from .qaoa import EQEQAOA, EQEQAOA_RX, cost_scale, optimize_layerwise
from .subspace import feasible_states, rank_colex

METHODS = ("qaoa", "eqe", "rx")
LABELS = {"qaoa": "Original QAOA", "eqe": "EQE-QAOA", "rx": "EQE-RX"}
SKIP_OPS = {"barrier", "delay", "reset"}
SEED_TAG = 5          # instance and optimiser seeds: [2026, SEED_TAG, N, L, instance, ...]


# ---------------------------------------------------------------- backends
def load_target(name, fractional=True, instance=None):
    """(Target, backend or None, label). Real devices need a saved IBM account."""
    if name.startswith("Fake"):
        import qiskit_ibm_runtime.fake_provider as fp
        be = getattr(fp, name)()
        target = be.target
        if fractional:
            target = add_fractional(target)
        return target, be, name + (" + fractional (emulated)" if fractional else "")
    from qiskit_ibm_runtime import QiskitRuntimeService
    service = QiskitRuntimeService(instance=instance) if instance else QiskitRuntimeService()
    be = service.backend(name, use_fractional_gates=fractional)
    return be.target, be, name + (" + fractional" if fractional else "")


def add_fractional(target):
    """Copy of a CZ target with RZZ(theta), theta in [0, pi/2], and RX(theta) added,
    errors copied from CZ and SX (how IBM Heron devices expose fractional gates)."""
    from qiskit.circuit import Parameter
    from qiskit.circuit.library import RXGate, RZZGate
    from qiskit.transpiler import InstructionProperties
    T = copy.deepcopy(target)
    th = Parameter("theta")
    two = "cz" if "cz" in T else "ecr"
    if "rzz" not in T:
        T.add_instruction(RZZGate(th), {q: InstructionProperties(error=p.error, duration=p.duration)
                                        for q, p in T[two].items()}, angle_bounds=[(0, np.pi / 2)])
    if "rx" not in T:
        T.add_instruction(RXGate(th), {q: InstructionProperties(error=p.error, duration=p.duration)
                                       for q, p in T["sx"].items()})
    return T


def basis_names(target):
    return [g for g in target.operation_names
            if g not in ("measure", "delay", "reset", "barrier", "if_else", "for_loop",
                         "switch_case", "while_loop", "box", "measure_2")]


# ---------------------------------------------------------------- instance
class Instance:
    def __init__(self, N, L, inst, K=3, snr_db=10.0):
        self.N, self.L, self.inst, self.K = N, L, inst, K
        rng = np.random.default_rng([2026, SEED_TAG, N, L, inst])
        self.G = rayleigh_channel(N, K, rng)
        self.snr = db2lin(snr_db)
        self.coeffs = pairwise_coefficients(self.G, self.snr)
        self.ising = pairwise_ising(*self.coeffs)
        self.edges = mixer_edges(N, "ring")
        self.z_feas = feasible_states(N, L)                     # colex order
        X = int_to_bits(self.z_feas, N)
        self.f_feas = cost_values(self.G, self.snr, X, "pairwise", self.coeffs)
        self.cap = capacity_batch(self.G, X, self.snr)          # exact capacity, metrics
        self.M = comb(N, L)
        self.opt = int(np.argmax(self.cap))
        self.C_opt = float(self.cap[self.opt])
        assert abs(self.C_opt - exhaustive(self.G, L, self.snr)[0]) < 1e-9
        if self.M > 200:
            Xs = np.zeros((200, N))
            for r in range(200):
                Xs[r, rng.choice(N, L, replace=False)] = 1
            sample = cost_values(self.G, self.snr, Xs, "pairwise", self.coeffs)
        else:
            sample = self.f_feas
        _, self.scale = cost_scale(sample)
        self.sims = {"eqe": EQEQAOA(N, L, self.edges, self.f_feas, self.scale, "trotter"),
                     "rx": EQEQAOA_RX(N, L, self.f_feas, self.scale, "remap")}
        self.m = self.sims["eqe"].m

    def angles(self, P_list, params="optimized"):
        """{method: {p: theta}}; theta = (gamma_1..p, beta_1..p)."""
        out = {}
        for meth in ("eqe", "rx"):
            tag = {"eqe": 1, "rx": 3}[meth]
            if params == "optimized":
                res = optimize_layerwise(self.sims[meth], max(P_list),
                                         np.random.default_rng([2026, SEED_TAG, self.N, self.L, self.inst, tag]))
                out[meth] = {P: np.asarray(res[P][0]) for P in P_list}
            else:
                r = np.random.default_rng([2026, SEED_TAG, self.N, self.L, self.inst, tag + 10])
                out[meth] = {P: np.r_[r.uniform(-np.pi, np.pi, P), r.uniform(-np.pi / 2, np.pi / 2, P)]
                             for P in P_list}
        out["qaoa"] = out["eqe"]
        return out

    def ideal_distribution(self, method, theta):
        """(prob over feasible indices, prob of an invalid outcome) of the ideal circuit."""
        sim = self.sims["rx" if method == "rx" else "eqe"]
        pr = sim.probs(theta)
        p = np.zeros(self.M)
        if method == "rx":
            np.add.at(p, np.arange(len(pr)) % self.M, pr)
            return p, 0.0
        p += pr[: self.M]                     # Original QAOA == EQE-QAOA (trotter mixer)
        return p, float(pr[self.M:].sum())


# ---------------------------------------------------------------- circuits
def build_circuit(method, I, theta, measure=True):
    P = len(theta) // 2
    gam, bet = theta[:P], theta[P:]
    if method == "qaoa":
        return C.original_qaoa_circuit(I.N, I.L, I.edges, None, gam, bet, measure=measure,
                                       ising=I.ising, scale=I.scale)
    if method == "eqe":
        return C.eqe_qaoa_circuit(I.sims["eqe"], gam, bet, measure=measure)
    return C.eqe_rx_circuit(I.sims["rx"], gam, bet, measure=measure)


def count_ops(t):
    two = sum(1 for ins in t.data if ins.operation.num_qubits == 2)
    one = sum(1 for ins in t.data
              if ins.operation.num_qubits == 1 and ins.operation.name not in SKIP_OPS | {"measure"})
    qidx = {q: i for i, q in enumerate(t.qubits)}
    active = {qidx[q] for ins in t.data if ins.operation.name not in SKIP_OPS for q in ins.qubits}
    return dict(native_2q=two, native_1q=one, native_depth=t.depth(),
                native_2q_depth=t.depth(lambda ins: ins.operation.num_qubits == 2),
                active_qubits=len(active))


def esp(t, target):
    """Estimated success probability: prod (1 - error) over gates and measurements."""
    p, qidx = 1.0, {q: i for i, q in enumerate(t.qubits)}
    for ins in t.data:
        name = ins.operation.name
        if name in SKIP_OPS or name not in target:
            continue
        props = target[name].get(tuple(qidx[q] for q in ins.qubits))
        if props is not None and props.error is not None:
            p *= 1.0 - props.error
    return p


def compile_best(qc, target, seeds=(11, 23, 37, 53), logical=True):
    """Best transpilation over seeds (fewest native 2Q, then depth). (circuit, resources)."""
    import time
    from qiskit import transpile
    best = None
    for s in seeds:
        t0 = time.perf_counter()
        t = transpile(qc, target=target, optimization_level=3, seed_transpiler=s)
        dt = time.perf_counter() - t0
        c = count_ops(t)
        key = (c["native_2q"], c["native_depth"], s)
        if best is None or key < best[0]:
            best = (key, t, dict(c, seed=s, transpile_s=dt))
    _, t, res = best
    res.update(esp=esp(t, target), logical_qubits=qc.num_qubits)
    if logical:
        basis = basis_names(target)
        lg = min(sum(1 for ins in transpile(qc, basis_gates=basis, optimization_level=3,
                                            seed_transpiler=s).data if ins.operation.num_qubits == 2)
                 for s in seeds)
        res.update(logical_2q=lg, routing_2q=res["native_2q"] - lg)
    return t, res


# ---------------------------------------------------------------- decoding
def decode_counts(method, I, counts):
    """{bitstring: n} -> (feasible-index counts of length M, invalid count).

    Qiskit bitstrings put qubit 0 last. Original QAOA: N bits = x; feasible iff
    weight L, index = colex rank. EQE-QAOA: m-bit code r, valid iff r < M.
    EQE-RX (remap): index = r mod M.
    """
    n = np.zeros(I.M, dtype=np.int64)
    bad = 0
    for b, c in counts.items():
        b = b.replace(" ", "")
        z = int(b, 2)
        if method == "qaoa":
            S = [i for i in range(I.N) if (z >> i) & 1]
            if len(S) == I.L:
                n[rank_colex(S)] += c
            else:
                bad += c
        elif method == "eqe":
            if z < I.M:
                n[z] += c
            else:
                bad += c
        else:
            n[z % I.M] += c
    return n, bad


# ---------------------------------------------------------------- metrics
def expected_best_of(p_feas, p_bad, cap, S):
    """E[max capacity of S i.i.d. draws]; invalid draws count as capacity 0."""
    order = np.argsort(cap)
    c, q = cap[order], p_feas[order]
    F = p_bad + np.cumsum(q)                       # P(X <= c_k), invalid -> 0 < all capacities
    F_prev = np.r_[p_bad, F[:-1]]
    return float(np.sum(c * (np.clip(F, 0, 1) ** S - np.clip(F_prev, 0, 1) ** S)))


def random_baseline(I, shots):
    """Uniformly random feasible selection (classical random antenna selection)."""
    u = np.full(I.M, 1.0 / I.M)
    return dict(E_cap=float(I.cap.mean()), p_opt=1.0 / I.M,
                best_of_shots=expected_best_of(u, 0.0, I.cap, shots))


def summarize(I, p_feas, p_bad, shots, best_observed=None):
    """Metrics of a distribution over feasible indices (p_feas sums to 1 - p_bad)."""
    pf = float(p_feas.sum())
    E_raw = float(p_feas @ I.cap)
    best = best_observed if best_observed is not None else expected_best_of(p_feas, p_bad, I.cap, shots)
    return dict(p_feasible=pf, E_cap=E_raw, ratio=E_raw / I.C_opt,
                E_cap_post=E_raw / pf if pf > 0 else np.nan,
                ratio_post=E_raw / pf / I.C_opt if pf > 0 else np.nan,
                p_opt=float(p_feas[I.opt]), best_of_shots=best, best_ratio=best / I.C_opt)

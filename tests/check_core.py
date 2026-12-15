"""Sanity checks for the simulation framework (internal, not for the paper)."""
import os, sys, time
from math import comb
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import eqe_as as E
from eqe_as import circuits as C

rng = np.random.default_rng(2026)
FAIL = []
def ok(c, msg):
    print(("PASS " if c else "FAIL ") + msg)
    if not c:
        FAIL.append(msg)

def sample_feasible(N, L, n, rng):
    X = np.zeros((n, N))
    for r in range(n):
        X[r, rng.choice(N, L, replace=False)] = 1
    return X

def instance(N, L, K, kind, snr_db=10):
    G = E.rayleigh_channel(N, K, rng)
    snr = E.db2lin(snr_db)
    zf = E.feasible_states(N, L)
    f_feas = E.cost_values(G, snr, E.int_to_bits(zf, N), kind)
    _, scale = E.cost_scale(E.cost_values(G, snr, sample_feasible(N, L, 200, rng), kind))
    return G, snr, zf, f_feas, scale

# 1. colex ranking ---------------------------------------------------------
N, L = 9, 4
z = E.feasible_states(N, L)
S = [tuple(np.flatnonzero(E.int_to_bits(t, N))) for t in z]
ok(all(E.rank_colex(s) == r for r, s in enumerate(S)), "colex rank = position")
ok(all(E.unrank_colex(r, N, L) == s for r, s in enumerate(S)), "colex unrank")

# 2. proposed Q ------------------------------------------------------------
for topo in ["ring", "complete"]:
    N = 8
    edges = E.mixer_edges(N, topo)
    A, t = E.proposed_Q(E.xy_transition_vectors(N, edges))
    a = A[:, 0] / A[0, 0]
    q = E.q_labels(a, N)
    G = E.rayleigh_channel(N, 2, rng)
    f = E.cost_values(G, 10.0, E.int_to_bits(np.arange(1 << N), N), "pairwise")
    eC, eM = E.commutator_residuals(q, -f, E.full_xy_mixer(N, edges))
    ok(A.shape[1] == 1 and np.allclose(a, 1),
       f"{topo}: ker(D) = span(1), {t*1e3:.3f} ms, eps_C={eC:.1e}, eps_M={eM:.1e}")

# 3. effective subspace from Q equals feasible set -------------------------
N, L = 8, 3
q = E.q_labels(np.ones(N), N)
Heff = E.effective_subspace_scan(q, E.feasible_states(N, L)[0])
ok(set(Heff) == set(E.feasible_states(N, L)) and len(Heff) == comb(N, L),
   f"H_eff from Q: M={len(Heff)}, m={E.n_reduced_qubits(N, L)}")

# 4. Pauli-basis method (small N) contains the proposed Q -------------------
for N in [3, 4]:
    edges = E.mixer_edges(N, "ring")
    HM = E.full_xy_mixer(N, edges).toarray()
    G = E.rayleigh_channel(N, 2, rng)
    f = E.cost_values(G, 10.0, E.int_to_bits(np.arange(1 << N), N), "pairwise")
    dimc, null, t = E.pauli_basis_Q(-f, HM, N)
    vecQ = np.zeros(4 ** N); vecQ[0] = N / 2
    for i in range(N):
        vecQ[3 * 4 ** i] = -0.5
    resid = np.linalg.norm(vecQ - null @ (null.T @ vecQ)) / np.linalg.norm(vecQ)
    ok(resid < 1e-8, f"Pauli basis N={N}: commutant dim={dimc}, {t:.3f} s, Q in commutant ({resid:.1e})")

# 5. pairwise cost ---------------------------------------------------------
N = 7
G = E.rayleigh_channel(N, 3, rng)
c, Km = E.pairwise_coefficients(G, 10.0)
X2 = E.int_to_bits(E.feasible_states(N, 2), N)
ok(np.allclose(E.pairwise_value(X2, c, Km), E.capacity_batch(G, X2, 10.0)), "pairwise exact for L=2")
const, h, J = E.pairwise_ising(c, Km)
Xall = E.int_to_bits(np.arange(1 << N), N).astype(float)
Zs = 1 - 2 * Xall
ok(np.allclose(const + Zs @ h + np.einsum("bi,ij,bj->b", Zs, J, Zs), E.pairwise_value(Xall, c, Km)),
   "Ising (Z, ZZ) form")

# 6. equivalence full vs EQE, both mixer modes ------------------------------
for (N, L, K, kind) in [(8, 3, 2, "pairwise"), (10, 2, 2, "exact")]:
    G, snr, zf, f_feas, scale = instance(N, L, K, kind)
    edges = E.mixer_edges(N, "ring")
    f_full = E.cost_values(G, snr, E.int_to_bits(np.arange(1 << N), N), kind)
    th = rng.uniform(-1, 1, 6)
    for mode in ["trotter", "exact"]:
        full = E.FullQAOA(N, L, edges, f_full, scale, mode)
        eqe = E.EQEQAOA(N, L, edges, f_feas, scale, mode)
        fid = abs(np.vdot(full.state(th), eqe.embed(eqe.state(th)))) ** 2
        pf = E.feasible_distribution(full.probs(th), full.decode, len(zf))
        pr = E.feasible_distribution(eqe.probs(th), eqe.decode, len(zf))
        ok(1 - fid < 1e-10 and E.tvd(pf, pr) < 1e-10,
           f"equivalence N={N},L={L},{kind},{mode}: {N}->{eqe.m} qubits, 1-F={1-fid:.1e}, TVD={E.tvd(pf,pr):.1e}")

# 7. adjoint gradients vs finite differences --------------------------------
N, L = 7, 3
G, snr, zf, f_feas, scale = instance(N, L, 2, "pairwise")
edges = E.mixer_edges(N, "ring")
f_full = E.cost_values(G, snr, E.int_to_bits(np.arange(1 << N), N), "pairwise")
sims = {"full-trotter": E.FullQAOA(N, L, edges, f_full, scale, "trotter"),
        "full-exact": E.FullQAOA(N, L, edges, f_full, scale, "exact"),
        "eqe-trotter": E.EQEQAOA(N, L, edges, f_feas, scale, "trotter"),
        "eqe-exact": E.EQEQAOA(N, L, edges, f_feas, scale, "exact"),
        "rx-remap": E.EQEQAOA_RX(N, L, f_feas, scale, "remap"),
        "rx-penalty": E.EQEQAOA_RX(N, L, f_feas, scale, "penalty")}
x = rng.uniform(-1, 1, 6)
for name, s in sims.items():
    v, g = s.value_and_grad(x)
    num = np.array([(s.expectation(x + d) - s.expectation(x - d)) / 2e-6 for d in 1e-6 * np.eye(6)])
    ok(abs(v - s.expectation(x)) < 1e-12 and np.allclose(g, num, atol=1e-6),
       f"adjoint gradient {name}: max err {np.abs(g-num).max():.1e}")

# 8. circuits reproduce the simulators --------------------------------------
from qiskit.quantum_info import Statevector
def fid(a, b):
    return abs(np.vdot(a, b)) ** 2 / (np.vdot(a, a).real * np.vdot(b, b).real)

for (N, L) in [(5, 2), (6, 3), (7, 3)]:
    sv = Statevector.from_instruction(C.dicke_circuit(N, L)).data
    ok(fid(sv, E.dicke_state_full(N, L)) > 1 - 1e-12, f"Dicke circuit N={N},L={L}")

N, L = 6, 2
G, snr, zf, f_feas, scale = instance(N, L, 2, "pairwise")
edges = E.mixer_edges(N, "ring")
f_full = E.cost_values(G, snr, E.int_to_bits(np.arange(1 << N), N), "pairwise")
gam, bet = rng.uniform(-1, 1, 2), rng.uniform(-1, 1, 2)
th = np.r_[gam, bet]
full = E.FullQAOA(N, L, edges, f_full, scale, "trotter")
ising = E.pairwise_ising(*E.pairwise_coefficients(G, snr))
for label, kw in [("RZ/RZZ", dict(ising=ising, scale=scale)), ("Walsh", {})]:
    qc = C.original_qaoa_circuit(N, L, edges, full.score, gam, bet, **kw)
    ok(fid(Statevector.from_instruction(qc).data, full.state(th)) > 1 - 1e-10,
       f"original QAOA circuit ({label} cost) = simulator")
eqe = E.EQEQAOA(N, L, edges, f_feas, scale, "trotter")
ok(fid(Statevector.from_instruction(C.eqe_qaoa_circuit(eqe, gam, bet)).data, eqe.state(th)) > 1 - 1e-10,
   "EQE-QAOA circuit = simulator")
for inv in ["remap", "penalty"]:
    rx = E.EQEQAOA_RX(N, L, f_feas, scale, inv)
    ok(fid(Statevector.from_instruction(C.eqe_rx_circuit(rx, gam, bet)).data, rx.state(th)) > 1 - 1e-10,
       f"EQE-RX circuit ({inv}) = simulator")

# 9. compiled resources preview (FakeQuebec, p=1) ---------------------------
from qiskit_ibm_runtime.fake_provider import FakeQuebec
backend = FakeQuebec()
print("\nCompiled resources on FakeQuebec, N=6, L=2, p=1 (opt level 3, best of 4 seeds):")
circs = {"Original QAOA (RZ/RZZ)": C.original_qaoa_circuit(N, L, edges, full.score, gam[:1], bet[:1],
                                                         measure=True, ising=ising, scale=scale),
         "EQE-QAOA": C.eqe_qaoa_circuit(eqe, gam[:1], bet[:1], measure=True),
         "EQE-RX (remap)": C.eqe_rx_circuit(E.EQEQAOA_RX(N, L, f_feas, scale, "remap"),
                                            gam[:1], bet[:1], measure=True)}
for name, qc in circs.items():
    t0 = time.perf_counter()
    _, res = C.compiled_resources(qc, backend)
    print(f"  {name:24s} qubits={res['logical_qubits']:2d}  2Q={res['native_2q_count']:4d}  "
          f"depth={res['native_depth']:4d}  2Q-depth={res['native_2q_depth']:4d}  ({time.perf_counter()-t0:.1f} s)")

# 10. end-to-end optimisation on a few instances ----------------------------
N, L, K, Pmax = 8, 3, 2, 4
print(f"\nOptimised ideal performance, N={N}, L={L}, K={K}, 10 dB, pairwise cost, ring trotter mixer:")
for inst in range(3):
    G, snr, zf, f_feas, scale = instance(N, L, K, "pairwise")
    c_opt, _ = E.exhaustive(G, L, snr)
    c_gr, _ = E.greedy(G, L, snr)
    c_rd = E.random_selection(G, L, snr, rng)
    cap_feas = E.capacity_batch(G, E.int_to_bits(zf, N), snr)
    sims = {"EQE": E.EQEQAOA(N, L, E.mixer_edges(N, "ring"), f_feas, scale, "trotter"),
            "RX-remap": E.EQEQAOA_RX(N, L, f_feas, scale, "remap"),
            "RX-pen": E.EQEQAOA_RX(N, L, f_feas, scale, "penalty")}
    t0 = time.perf_counter()
    res = {n: E.optimize_layerwise(s, Pmax, rng) for n, s in sims.items()}
    print(f" inst {inst}: greedy r={c_gr/c_opt:.3f}, random r={c_rd/c_opt:.3f}  ({time.perf_counter()-t0:.1f} s)")
    for P in range(1, Pmax + 1):
        row = []
        for name, s in sims.items():
            r = E.evaluate(s.probs(res[name][P][0]), s.decode, cap_feas, c_opt)
            row.append(f"{name}: r={r['approx_ratio']:.3f} p_opt={r['p_optimal']:.3f} p_feas={r['p_feasible']:.3f}")
        print(f"   p={P} | " + " | ".join(row))

print("\nALL CHECKS PASSED" if not FAIL else f"\n{len(FAIL)} CHECK(S) FAILED")

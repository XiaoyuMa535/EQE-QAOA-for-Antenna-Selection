"""Sanity checks for the simulation framework (internal, not for the paper)."""
import sys, time
from math import comb
import numpy as np

sys.path.insert(0, __file__.rsplit("/tests", 1)[0])
import eqe_as as E

rng = np.random.default_rng(2026)
ok = lambda c, msg: print(("PASS " if c else "FAIL ") + msg)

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
    a = A[:, 0] * np.sign(A[0, 0])
    q = E.q_labels(a / a[0], N)
    HM = E.full_xy_mixer(N, edges)
    G = E.rayleigh_channel(N, 2, rng)
    f = E.cost_values(G, 10.0, E.int_to_bits(np.arange(1 << N), N), "pairwise")
    eC, eM = E.commutator_residuals(q, -f, HM)
    ok(A.shape[1] == 1 and np.allclose(a / a[0], 1),
       f"{topo}: ker(D) = span(1), {t*1e3:.3f} ms, eps_C={eC:.1e}, eps_M={eM:.1e}")

# 3. effective subspace from Q equals feasible set -------------------------
N, L = 8, 3
q = E.q_labels(np.ones(N), N)
z0 = E.feasible_states(N, L)[0]
Heff = E.effective_subspace_scan(q, z0)
ok(set(Heff) == set(E.feasible_states(N, L)) and len(Heff) == comb(N, L),
   f"H_eff from Q: M={len(Heff)}, m={E.n_reduced_qubits(N, L)}")

# 4. Pauli-basis method (small N) contains the proposed Q -------------------
for N in [3, 4]:
    L = 1
    edges = E.mixer_edges(N, "ring")
    HM = E.full_xy_mixer(N, edges).toarray()
    G = E.rayleigh_channel(N, 2, rng)
    f = E.cost_values(G, 10.0, E.int_to_bits(np.arange(1 << N), N), "pairwise")
    dimc, null, t = E.pauli_basis_Q(-f, HM, N)
    # Q = sum_i (I - Z_i)/2 in Pauli coordinates (index p = sum idx_i 4^i)
    vecQ = np.zeros(4 ** N)
    vecQ[0] = N / 2
    for i in range(N):
        vecQ[3 * 4 ** i] = -0.5
    resid = np.linalg.norm(vecQ - null @ (null.T @ vecQ)) / np.linalg.norm(vecQ)
    ok(resid < 1e-8, f"Pauli basis N={N}: commutant dim={dimc}, "
       f"{t:.3f} s, Q in commutant (resid {resid:.1e})")

# 5. pairwise cost exact for L<=2; Ising form consistent -------------------
N = 7
G = E.rayleigh_channel(N, 3, rng)
c, Km = E.pairwise_coefficients(G, 10.0)
X2 = E.int_to_bits(E.feasible_states(N, 2), N)
ok(np.allclose(E.pairwise_value(X2, c, Km), E.capacity_batch(G, X2, 10.0)),
   "pairwise exact for L=2")
const, h, J = E.pairwise_ising(c, Km)
Xall = E.int_to_bits(np.arange(1 << N), N).astype(float)
Zs = 1 - 2 * Xall
ising = const + Zs @ h + np.einsum("bi,ij,bj->b", Zs, J, Zs)
ok(np.allclose(ising, E.pairwise_value(Xall, c, Km)), "Ising (Z, ZZ) form")

# 6. equivalence: full QAOA vs EQE-QAOA, same random parameters ------------
for (N, L, K, kind) in [(8, 3, 2, "pairwise"), (10, 2, 2, "exact")]:
    G = E.rayleigh_channel(N, K, rng)
    snr = E.db2lin(10)
    edges = E.mixer_edges(N, "ring")
    Xall = E.int_to_bits(np.arange(1 << N), N)
    f_full = E.cost_values(G, snr, Xall, kind)
    zf = E.feasible_states(N, L)
    scale = L * np.max(E.capacity_batch(G, np.eye(N), snr))
    full = E.FullQAOA(N, L, edges, f_full, scale)
    eqe = E.EQEQAOA(N, L, edges, f_full[zf], scale)
    th = rng.uniform(0, np.pi, 6)
    psi_f, psi_r = full.state(th), eqe.state(th)
    fid = abs(np.vdot(psi_f, eqe.embed(psi_r))) ** 2
    pf = E.feasible_distribution(full.probs(th), full.decode, len(zf))
    pr = E.feasible_distribution(eqe.probs(th), eqe.decode, len(zf))
    dE = abs(full.expectation(th) - eqe.expectation(th))
    ok(1 - fid < 1e-10 and E.tvd(pf, pr) < 1e-10,
       f"equivalence N={N},L={L},{kind}: {N}->{eqe.m} qubits, "
       f"1-F={1-fid:.1e}, TVD={E.tvd(pf, pr):.1e}, |dE|={dE:.1e}")

# 7. end-to-end on a few instances ---------------------------------------
def sample_feasible(N, L, n, rng):
    X = np.zeros((n, N))
    for r in range(n):
        X[r, rng.choice(N, L, replace=False)] = 1
    return X

N, L, K, Pmax = 8, 3, 2, 4
for inst in range(3):
    G = E.rayleigh_channel(N, K, rng)
    snr = E.db2lin(10)
    c_opt, _ = E.exhaustive(G, L, snr)
    c_gr, _ = E.greedy(G, L, snr)
    c_rd = E.random_selection(G, L, snr, rng)
    zf = E.feasible_states(N, L)
    cap_feas = E.capacity_batch(G, E.int_to_bits(zf, N), snr)
    print(f"\ninst {inst}: N={N},L={L},K={K},10dB  greedy r={c_gr/c_opt:.3f}  random r={c_rd/c_opt:.3f}")
    for kind in ["exact", "pairwise"]:
        f_feas = E.cost_values(G, snr, E.int_to_bits(zf, N), kind)
        _, scale = E.cost_scale(E.cost_values(G, snr, sample_feasible(N, L, 200, rng), kind))
        sims = {"EQE": E.EQEQAOA(N, L, E.mixer_edges(N, "ring"), f_feas, scale),
                "RX-pen": E.EQEQAOA_RX(N, L, f_feas, scale, "penalty"),
                "RX-remap": E.EQEQAOA_RX(N, L, f_feas, scale, "remap")}
        res = {n: E.optimize_layerwise(s, Pmax, rng, restarts=3) for n, s in sims.items()}
        for P in range(1, Pmax + 1):
            row = []
            for name, sim in sims.items():
                r = E.evaluate(sim.probs(res[name][P][0]), sim.decode, cap_feas, c_opt)
                row.append(f"{name}: r={r['approx_ratio']:.3f} p_opt={r['p_optimal']:.3f} p_feas={r['p_feasible']:.3f}")
            print(f"  {kind:8s} p={P} | " + " | ".join(row))

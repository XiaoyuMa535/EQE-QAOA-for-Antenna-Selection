"""Feasibility check: how much exact (hidden) symmetry do UAV topology QUBOs have?

Problem (Zhang, Emu, Dobre, ICC 2026, arXiv:2601.19724): one binary variable per
candidate link (i, j) of N UAVs,
    min f(x) = -alpha * sum_e C_e x_e + beta * sum_k ( sum_{j} C_kj x_kj )^2 .
With the standard X mixer and |+>^n, every permutation of the link variables that
leaves f unchanged commutes with H_C and H_M and fixes the initial state, so the
QAOA state stays in the subspace symmetric under that group G. Its dimension is
the number of G-orbits on the 2^n bitstrings (Burnside), which needs
    m = ceil(log2(#orbits))   qubits instead of n
(an upper bound on what EQE-QAOA can reach through permutation symmetry).

For every random network snapshot the script computes two groups:
  G_node  relabellings of the UAVs that preserve the link-rate matrix C
          (UAVs that play the same role; the symmetry one could see by eye)
  G_qubo  permutations of the link variables that preserve the QUBO matrix
          (diagonal and off-diagonal coefficients), G_node <= G_qubo; anything
          beyond G_node is symmetry hidden in the coefficients
Both are exact automorphism groups of a coloured weighted graph, found with a
stabiliser chain (individualise a vertex, find its orbit with VF2 isomorphism
tests): |G| is exact, and the coset representatives give every group element
as a unique product, used to count orbits exactly (|G| <= --enum-cap) or to
estimate the count from uniform samples of G (larger groups).

Scenarios (positions in metres, one altitude layer of about 100 m):
  random         uniform in a 400 m x 400 m square, altitude 80-120 m
  grid           near-square formation, 60 m spacing
  ring           circle of radius 80 m
  twin_clusters  two copies of one random cluster, 200 m apart
Formations get Gaussian position jitter sigma (metres) on every coordinate.
Channel: free-space path loss at 2.4 GHz, 20 dBm, 20 MHz, NF 7 dB, optional
log-normal shadowing. Link rate models:
  shannon   B log2(1 + SNR / Gamma), Gamma = 2 (continuous, as in the paper)
  mcs12     12-level 802.11ax-like MCS table (20 MHz, 1 stream; illustrative
            thresholds), links below the lowest threshold do not exist
  mcs4      a coarse 4-level table
Rates are integers in kb/s and the QUBO is built in exact integer arithmetic
(alpha = 1, beta = 1/100 scaled by 100), so "equal" means exactly equal.

Usage:
  python feasibility/uav_hidden_symmetry.py OUT_DIR [--N 6 8 10]
         [--scenarios random grid ring twin_clusters] [--rates shannon mcs12 mcs4]
         [--jitter 0 0.5 2 5] [--snapshots 50] [--shadowing-db 0] [--workers 4]
  python feasibility/uav_hidden_symmetry.py OUT_DIR --plot-only
"""
import os, sys, json, time, argparse, itertools, zlib
from math import ceil, log2
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd

# ------------------------------------------------------------------ channel / rates
MCS12 = [(5, 8600), (8, 17200), (11, 25800), (14, 34400), (17, 51600), (21, 68800),
         (23, 77400), (25, 86000), (29, 103200), (31, 114700), (34, 129000), (36, 143400)]
MCS4 = [(5, 8600), (14, 34400), (23, 77400), (31, 114700)]


def positions(scenario, N, sigma, rng):
    if scenario == "random":
        return np.c_[rng.uniform(0, 400, (N, 2)), rng.uniform(80, 120, N)]
    if scenario == "grid":
        c = int(np.ceil(np.sqrt(N)))
        P = np.array([(60.0 * (i % c), 60.0 * (i // c), 100.0) for i in range(N)])
    elif scenario == "ring":
        t = 2 * np.pi * np.arange(N) / N
        P = np.c_[80 * np.cos(t), 80 * np.sin(t), np.full(N, 100.0)]
    elif scenario == "twin_clusters":
        h = N // 2
        base = np.c_[rng.uniform(0, 120, (h, 2)), np.full(h, 100.0)]
        P = np.r_[base, base + [200.0, 0, 0]]
        if N % 2:
            P = np.r_[P, [[100.0, 200.0, 100.0]]]
    else:
        raise ValueError(scenario)
    return P + rng.normal(0, sigma, P.shape) if sigma > 0 else P


def snr_db(P, shadow_db, rng, fc=2.4e9, pt_dbm=20.0, bw=20e6, nf_db=7.0):
    d = np.linalg.norm(P[:, None] - P[None], axis=-1)
    np.fill_diagonal(d, 1.0)
    fspl = 20 * np.log10(d) + 20 * np.log10(fc) - 147.55
    s = pt_dbm - fspl - (-174 + 10 * np.log10(bw) + nf_db)
    if shadow_db > 0:
        sh = rng.normal(0, shadow_db, s.shape)
        s = s + np.triu(sh, 1) + np.triu(sh, 1).T
    return s


def rates_kbps(S, model, bw=20e6, gamma=2.0):
    """Integer link rates in kb/s (0 = no link)."""
    if model == "shannon":
        R = bw * np.log2(1 + 10 ** (S / 10) / gamma) / 1e3
        return np.rint(R).astype(np.int64)
    table = MCS12 if model == "mcs12" else MCS4
    R = np.zeros(S.shape, dtype=np.int64)
    for th, r in table:
        R[S >= th] = r
    return R


# ------------------------------------------------------------------ QUBO
def qubo(C):
    """Links, integer diagonal and off-diagonal QUBO coefficients (alpha=1, beta=1/100, x100).

    sum_k (sum_j C_kj x_kj)^2 = sum_e 2 C_e^2 x_e + sum_k sum_{e != e' at k} C_e C_e' x_e x_e'
    """
    N = len(C)
    links = [(i, j) for i in range(N) for j in range(i + 1, N) if C[i, j] > 0]
    idx = {e: t for t, e in enumerate(links)}
    diag = [int(-100 * C[e] + 2 * C[e] ** 2) for e in links]
    off = {}
    for k in range(N):
        inc = [(min(k, j), max(k, j)) for j in range(N) if j != k and C[k, j] > 0]
        for a, b in itertools.combinations(inc, 2):
            off[(idx[a], idx[b])] = int(2 * C[a] * C[b])
    return links, diag, off


# ------------------------------------------------------------------ automorphisms
def _refine(adj, colors):
    """Colour refinement (1-WL) with edge weights; equal final colours are necessary
    for two vertices to be in the same orbit. Labels are canonical for the given input."""
    col = list(colors)
    while True:
        sig = [(col[v], tuple(sorted((w, col[u]) for u, w in adj[v].items()))) for v in range(len(adj))]
        lab = {k: t for t, k in enumerate(sorted(set(sig)))}
        new = [lab[x] for x in sig]
        if len(set(new)) == len(set(col)):
            return new
        col = new


def automorphism_chain(n, colors, edges):
    """Stabiliser chain of the automorphism group of a vertex-coloured, edge-weighted graph.

    Level i individualises vertex v_i; its orbit under the pointwise stabiliser of
    v_0..v_{i-1} is found with colour refinement (to prune) and VF2 isomorphism tests
    on the disjoint union (so refined labels are comparable). Returns
    (|G|, transversals); every element is t_0 o t_1 o ... with t_i from transversals[i].
    """
    import networkx as nx
    from networkx.algorithms.isomorphism import GraphMatcher
    adj = [dict() for _ in range(n)]
    for (x, y), w in edges.items():
        adj[x][y] = w
        adj[y][x] = w
    uadj = [{u + off: w for u, w in adj[v % n].items()} for off in (0, n) for v in range(off, off + n)]
    G = nx.Graph()
    G.add_nodes_from(range(n))
    for (x, y), w in edges.items():
        G.add_edge(x, y, w=w)
    em = lambda p, q: p["w"] == q["w"]
    order, trans, fixed = 1, [], []
    ident = tuple(range(n))
    cdict = {c: t for t, c in enumerate(sorted(set(colors), key=repr))}
    base0 = [cdict[c] for c in colors]
    for v in range(n):
        base = [(base0[u], fixed.index(u) if u in fixed else -1) for u in range(n)]
        ref = _refine(adj, base)
        if len(set(ref)) == n:               # discrete partition: only the identity is left
            break
        cand = [u for u in range(n) if u != v and u not in fixed and ref[u] == ref[v]]
        reps, orbit = [ident], {v}
        for u in cand:
            if u in orbit:
                continue
            lab = _refine(uadj, [(b, x == v) for x, b in enumerate(base)] +
                                [(b, x == u) for x, b in enumerate(base)])
            if sorted(lab[:n]) != sorted(lab[n:]):
                continue
            G1, G2 = G.copy(), G.copy()
            nx.set_node_attributes(G1, {x: lab[x] for x in range(n)}, "k")
            nx.set_node_attributes(G2, {x: lab[n + x] for x in range(n)}, "k")
            gm = GraphMatcher(G1, G2, node_match=lambda p, q: p["k"] == q["k"], edge_match=em)
            if gm.is_isomorphic():
                perm = tuple(gm.mapping[x] for x in range(n))
                reps.append(perm)
                # close the orbit under the representatives found so far
                frontier = [perm[v]]
                orbit.add(perm[v])
                while frontier:
                    y = frontier.pop()
                    for r in reps[1:]:
                        z = r[y]
                        if z not in orbit:
                            orbit.add(z); frontier.append(z)
        # one coset representative per orbit point
        if len(orbit) > len(reps):
            reps = _coset_reps(v, orbit, reps)
        order *= len(orbit)
        if len(orbit) > 1:
            trans.append(reps)
        fixed.append(v)
    return order, trans


def _coset_reps(v, orbit, gens):
    """A representative mapping v -> u for every u in the orbit (Schreier tree)."""
    rep = {v: tuple(range(len(gens[0])))}
    frontier = [v]
    while frontier:
        y = frontier.pop()
        for g in gens[1:]:
            z = g[y]
            if z not in rep:
                rep[z] = compose(g, rep[y])
                frontier.append(z)
    assert set(rep) == orbit
    return [rep[u] for u in sorted(rep)]


def compose(p, q):
    """(p o q)(x) = p[q[x]]."""
    return tuple(p[i] for i in q)


def n_cycles(p):
    seen, c = [False] * len(p), 0
    for i in range(len(p)):
        if not seen[i]:
            c += 1
            j = i
            while not seen[j]:
                seen[j] = True
                j = p[j]
    return c


def orbit_count(n, order, trans, cap, samples, rng):
    """#orbits of G on {0,1}^n by Burnside: exact if |G| <= cap, else a uniform-sample estimate."""
    if order == 1:
        return float(2 ** n), True
    if order <= cap:
        tot = 0
        for combo in itertools.product(*trans):
            g = combo[0]
            for t in combo[1:]:
                g = compose(g, t)
            tot += 2 ** n_cycles(g)
        return tot / order, True
    acc = 0.0
    for _ in range(samples):
        g = trans[0][rng.integers(len(trans[0]))]
        for T in trans[1:]:
            g = compose(g, T[rng.integers(len(T))])
        acc += 2.0 ** n_cycles(g)
    return acc / samples, False


# ------------------------------------------------------------------ one snapshot
def snapshot(N, scenario, rate, sigma, s, a):
    rng = np.random.default_rng([2026, 7, N, zlib.crc32(scenario.encode()), zlib.crc32(rate.encode()),
                                 int(round(sigma * 100)), s])
    P = positions(scenario, N, sigma, rng)
    C = rates_kbps(snr_db(P, a.shadowing_db, rng), rate)
    np.fill_diagonal(C, 0)
    links, diag, off = qubo(C)
    n = len(links)
    t0 = time.perf_counter()
    # node-level group: UAV relabellings preserving C (link rate as edge weight)
    node_edges = {(i, j): int(C[i, j]) for i in range(N) for j in range(i + 1, N) if C[i, j] > 0}
    g_node, _ = automorphism_chain(N, [0] * N, node_edges)
    g_qubo, trans = automorphism_chain(n, diag, off)
    orbits, exact = orbit_count(n, g_qubo, trans, a.enum_cap, a.samples, rng)
    m = ceil(log2(orbits)) if orbits > 1 else 0
    return dict(N=N, scenario=scenario, rate=rate, jitter_m=sigma, snapshot=s, n_links=n,
                distinct_rates=int(len(np.unique(C[C > 0]))), G_node=g_node, G_qubo=g_qubo,
                log2_G_qubo=log2(g_qubo), hidden_beyond_node=g_qubo > g_node,
                orbits=orbits, orbits_exact=exact, m=m, qubits_saved=n - m,
                seconds=time.perf_counter() - t0)


# ------------------------------------------------------------------ plots
def plot(out_dir, main_N, main_jitter):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    D = pd.read_csv(os.path.join(out_dir, "uav_symmetry_results.csv"))
    plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9,
                         "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "legend.frameon": False, "savefig.dpi": 400, "savefig.bbox": "tight",
                         "axes.titlelocation": "left"})
    style = {"shannon": ("#6B6B6B", "o", "-"), "mcs12": ("#0072B2", "s", "--"),
             "mcs4": ("#D55E00", "^", "-")}
    label = {"shannon": "Shannon rate (continuous)", "mcs12": "12-level MCS", "mcs4": "4-level MCS"}
    S = (D.groupby(["scenario", "rate", "jitter_m", "N"])
         .agg(frac_sym=("qubits_saved", lambda v: (v > 0).mean()), saved=("qubits_saved", "mean"),
              n_links=("n_links", "mean"), n=("snapshot", "count"),
              frac_hidden=("hidden_beyond_node", "mean")).reset_index())
    S.to_csv(os.path.join(out_dir, "uav_symmetry_summary.csv"), index=False)
    for sc in [s for s in ("grid", "ring", "twin_clusters") if s in set(D.scenario)]:
        d = S[(S.scenario == sc) & (S.N == main_N)]
        if d.jitter_m.nunique() < 2:
            continue
        fig, ax = plt.subplots(figsize=(3.5, 2.8))
        for r, (col, mk, ls) in style.items():
            q = d[d.rate == r].sort_values("jitter_m")
            if not q.empty:
                ax.plot(q.jitter_m.astype(str), q.saved, color=col, marker=mk, ls=ls, label=label[r])
        ax.set(xlabel="Position jitter (m)", ylabel="Qubits saved (mean)",
               title=f"{sc} formation, N={main_N} UAVs ({int(d.n_links.max())} links max), "
                     f"{int(d.n.iloc[0])} snapshots")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=2)
        fig.savefig(os.path.join(out_dir, f"uav_saved_vs_jitter_{sc}.png")); plt.close(fig)
    d = S[(S.jitter_m == main_jitter) | (S.scenario == "random")]
    for r in [r for r in style if r in set(D.rate)]:
        fig, ax = plt.subplots(figsize=(3.5, 2.8))
        for sc, (col, mk) in zip(("random", "grid", "ring", "twin_clusters"),
                                 (("#6B6B6B", "o"), ("#0072B2", "s"), ("#009E73", "^"), ("#D55E00", "D"))):
            q = d[(d.rate == r) & (d.scenario == sc)].sort_values("N")
            if not q.empty:
                ax.plot(q.N, q.saved, color=col, marker=mk, label=sc)
        ax.set(xlabel="UAVs N", ylabel="Qubits saved (mean)",
               title=f"{label[r]}, formation jitter {main_jitter} m")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=4)
        fig.savefig(os.path.join(out_dir, f"uav_saved_vs_N_{r}.png")); plt.close(fig)
    print(S.round(3).to_string(index=False))


# ------------------------------------------------------------------ main
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("out_dir")
    ap.add_argument("--N", nargs="+", type=int, default=[6, 8, 10])
    ap.add_argument("--scenarios", nargs="+", default=["random", "grid", "ring", "twin_clusters"])
    ap.add_argument("--rates", nargs="+", default=["shannon", "mcs12", "mcs4"])
    ap.add_argument("--jitter", nargs="+", type=float, default=[0, 0.5, 2, 5])
    ap.add_argument("--snapshots", type=int, default=50)
    ap.add_argument("--shadowing-db", type=float, default=0.0)
    ap.add_argument("--enum-cap", type=int, default=20000, help="count orbits exactly up to this |G|")
    ap.add_argument("--samples", type=int, default=5000, help="group samples for larger |G|")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--plot-only", action="store_true")
    ap.add_argument("--main-N", type=int, default=8)
    ap.add_argument("--main-jitter", type=float, default=2.0)
    a = ap.parse_args(argv)
    os.makedirs(a.out_dir, exist_ok=True)
    if not a.plot_only:
        tasks = [(N, sc, r, (0.0 if sc == "random" else j), s)
                 for N in a.N for sc in a.scenarios for r in a.rates
                 for j in (a.jitter if sc != "random" else [0.0]) for s in range(a.snapshots)]
        with open(os.path.join(a.out_dir, "uav_symmetry_config.json"), "w") as fh:
            json.dump(vars(a), fh, indent=2)
        print(f"{len(tasks)} snapshots", flush=True)
        rows, t0 = [], time.perf_counter()
        out = os.path.join(a.out_dir, "uav_symmetry_results.csv")
        step = max(1, len(tasks) // 20)

        def done(r, k):
            rows.append(r)
            if k % step == 0 or k == len(tasks):
                pd.DataFrame(rows).to_csv(out, index=False)
                el = time.perf_counter() - t0
                print(f"{k}/{len(tasks)}  elapsed {el/60:.1f} min, about "
                      f"{el/k*(len(tasks)-k)/60:.1f} min left", flush=True)

        if a.workers > 1:
            with ProcessPoolExecutor(a.workers) as ex:
                futs = [ex.submit(snapshot, *t, a) for t in tasks]
                for k, fu in enumerate(as_completed(futs), 1):
                    done(fu.result(), k)
        else:
            for k, t in enumerate(tasks, 1):
                done(snapshot(*t, a), k)
    plot(a.out_dir, a.main_N, a.main_jitter)


if __name__ == "__main__":
    main()

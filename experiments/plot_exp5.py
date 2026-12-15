"""Figures and summary for Exp 5, from exp5_results.csv written by `exp5_hardware.py analyze`.

Usage:  python experiments/plot_exp5.py RESULTS_DIR [--L 2] [--p 1] [--source hardware]
Writes into RESULTS_DIR (separate figures, no panel letters; file names carry L and p):
  exp5_retention_L{L}_p{p}.png  share of the ideal gain over random selection kept on
                                the device, vs N (1 = ideal, 0 = random selection)
  exp5_feasible_L{L}_p{p}.png   share of shots that are valid antenna subsets, vs N
  exp5_ratio_L{L}_p{p}.png      approximation ratio E[C]/C* on the device (solid) and
                                in the ideal model (dashed), random selection (grey)
  exp5_popt_L{L}_p{p}.png       probability of the optimal subset relative to random
                                selection (p_opt * M), vs N
  exp5_summary.csv              mean, 95% CI and n of every metric per
                                (L, N, p, method, source)
--source noisy_sim plots the local noisy-simulation dry run instead of hardware.
"""
import os, argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

METHODS = [("qaoa", "Original QAOA", "#E69F00", "o", "-"),
           ("eqe", "EQE-QAOA", "#0072B2", "^", "--"),
           ("rx", "EQE-RX", "#009E73", "s", "-")]
RC = {"font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "legend.fontsize": 7,
      "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False,
      "axes.spines.right": False, "legend.frameon": False, "savefig.dpi": 400,
      "savefig.bbox": "tight", "axes.titlelocation": "left"}
METRICS = ["p_feasible", "ratio", "ratio_post", "p_opt", "best_ratio", "retention",
           "retention_post", "native_2q", "esp"]


def ci(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 2:
        return (x.mean() if n else np.nan), 0.0, n
    return x.mean(), stats.t.ppf(0.975, n - 1) * x.std(ddof=1) / np.sqrt(n), n


def save(fig, path):
    fig.savefig(path)
    plt.close(fig)
    print("wrote", path)


def lines(ax, D, metric, src, ideal=False, scale=None):
    for m, lab, col, mk, ls in METHODS:
        d = D[(D.method == m) & (D.source == src)]
        if d.empty:
            continue
        g = []
        for N, q in d.groupby("N"):
            v = q[metric] * (q.M if scale == "M" else 1)
            mu, h, n = ci(v)
            g.append((N, mu, h))
        g = np.array(g)
        ax.errorbar(g[:, 0], g[:, 1], yerr=g[:, 2], color=col, marker=mk, ls=ls, ms=4, lw=1.3,
                    capsize=2, label=lab + (" (device)" if ideal else ""))
        if ideal:
            di = D[(D.method == m) & (D.source == "ideal")].groupby("N")[metric].mean()
            ax.plot(di.index, di.values, color=col, ls=":", lw=1.0, marker=mk, ms=3, mfc="none",
                    label=lab + " (ideal)")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("res_dir")
    ap.add_argument("--L", type=int, default=2)
    ap.add_argument("--p", type=int, default=1)
    ap.add_argument("--source", default="hardware", choices=["hardware", "noisy_sim"])
    a = ap.parse_args(argv)
    plt.rcParams.update(RC)
    D = pd.read_csv(os.path.join(a.res_dir, "exp5_results.csv"))

    rows = []
    for (L, N, p, m, s), q in D.groupby(["L", "N", "p", "method", "source"]):
        r = dict(L=L, N=N, m=int(q.m.iloc[0]), M=int(q.M.iloc[0]), p=p, method=m, source=s)
        for k in METRICS:
            if k in q and q[k].notna().any():
                mu, h, n = ci(q[k])
                r.update({f"{k}_mean": mu, f"{k}_ci95": h})
                r["n"] = n
        rows.append(r)
    pd.DataFrame(rows).to_csv(os.path.join(a.res_dir, "exp5_summary.csv"), index=False)
    print("wrote", os.path.join(a.res_dir, "exp5_summary.csv"))

    S = D[(D.L == a.L) & ((D.p == a.p) | (D.source == "random"))]
    if S[S.source == a.source].empty:
        print(f"no {a.source} results for L={a.L}, p={a.p}")
        return
    n = S[S.source == a.source].instance.nunique()
    Ns = sorted(S[S.source == a.source].N.unique())
    ms = S.drop_duplicates("N").set_index("N").m
    dev = "IBM device" if a.source == "hardware" else "noisy simulation"
    sub = f"L={a.L}, p={a.p}, {dev}, mean ± 95% CI over {n} channels"
    tag = f"L{a.L}_p{a.p}"

    def xaxis(ax):
        ax.set_xticks(Ns, [f"{N}\n(m={ms[N]})" for N in Ns])
        ax.set_xlabel("Receive antennas N (EQE qubits m)")
        ax.margins(x=0.05)

    fig, ax = plt.subplots(figsize=(3.5, 2.9))
    ax.axhline(1, color="#6B6B6B", lw=0.8, ls=":")
    ax.axhline(0, color="#6B6B6B", lw=0.8)
    ax.text(Ns[-1], 1.02, "ideal", ha="right", va="bottom", fontsize=7, color="#6B6B6B")
    ax.text(Ns[-1], 0.02, "random selection", ha="right", va="bottom", fontsize=7, color="#6B6B6B")
    lines(ax, S, "retention", a.source)
    xaxis(ax)
    ax.set(ylabel="Retained gain over random", title=f"Gain over random selection retained\n{sub}")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.32), ncol=3)
    save(fig, os.path.join(a.res_dir, f"exp5_retention_{tag}.png"))

    fig, ax = plt.subplots(figsize=(3.5, 2.9))
    lines(ax, S, "p_feasible", a.source)
    xaxis(ax)
    ax.set_ylim(-0.03, 1.08)
    ax.set(ylabel="Valid antenna subsets (share of shots)", title=f"Valid outputs\n{sub}")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.32), ncol=3)
    save(fig, os.path.join(a.res_dir, f"exp5_feasible_{tag}.png"))

    fig, ax = plt.subplots(figsize=(3.5, 3.1))
    rnd = S[S.source == "random"].groupby("N").ratio.mean()
    ax.plot(rnd.index, rnd.values, color="#6B6B6B", lw=1.2, label="Random selection")
    lines(ax, S, "ratio", a.source, ideal=True)
    xaxis(ax)
    ax.set(ylabel=r"Approximation ratio $E[C]/C^*$",
           title=f"Solution quality (invalid shots count as 0)\n{sub}")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.32), ncol=2)
    save(fig, os.path.join(a.res_dir, f"exp5_ratio_{tag}.png"))

    fig, ax = plt.subplots(figsize=(3.5, 2.9))
    ax.axhline(1, color="#6B6B6B", lw=0.8)
    ax.text(Ns[0], 1.08, "random selection", ha="left", va="bottom", fontsize=7, color="#6B6B6B")
    lines(ax, S, "p_opt", a.source, scale="M")
    ax.set_yscale("log")
    xaxis(ax)
    ax.set(ylabel=r"$P(\mathrm{optimal\ subset}) \times M$",
           title=f"Optimal subset vs random selection\n{sub}")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.32), ncol=3)
    save(fig, os.path.join(a.res_dir, f"exp5_popt_{tag}.png"))


if __name__ == "__main__":
    main()

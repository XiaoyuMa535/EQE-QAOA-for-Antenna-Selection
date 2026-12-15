"""Figure and summary table for Exp 1, from the CSVs written by exp1_performance.py.

Usage:  python experiments/plot_exp1.py RESULTS_DIR [P]
  RESULTS_DIR  folder holding exp1_A_snr.csv, exp1_B_N.csv, exp1_C_L.csv, exp1_D_p.csv
  P            QAOA depth shown in panels (a)-(c) (default: the depth they were run to)
Fixed parameters in the panel titles are read from the data.
Writes into RESULTS_DIR:
  exp1_performance.png   (a) SNR, (b) N, (c) L -> mean sum capacity; (d) p -> approx. ratio
  exp1_summary.csv       mean, std, n, 95 % CI for every method and x value
Error bars: 95 % t-interval of the mean over channel realisations.
"""
import os, sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

METHODS = [  # key, label, colour, marker, linestyle
    ("exhaustive", "Exhaustive (optimal)", "#222222", None, "--"),
    ("greedy", "Greedy", "#7F7F7F", "s", ":"),
    ("qaoa", "Original QAOA", "#D55E00", "o", "-"),
    ("eqe", "EQE-QAOA", "#0072B2", "^", "--"),
    ("rx_remap", "EQE-RX", "#009E73", "^", "-"),
    ("rx_penalty", "EQE-RX (penalty)", "#56B4E9", "v", "--"),
    ("random", "Random", "#A0A0A0", "x", "-."),
]
SHOWN = ("exhaustive", "greedy", "qaoa", "eqe", "random")   # add "rx_remap" / "rx_penalty" if they were run
CLASSICAL = ("exhaustive", "greedy", "random")


def summarise(df, xcol, value, P=None):
    """Mean, std, n and 95 % t-interval per (method, x). Quantum rows at depth P only."""
    q = df if P is None else df[df.method.isin(CLASSICAL) | (df.p == P)]
    out = q.groupby(["method", xcol])[value].agg(["mean", "std", "count"]).reset_index()
    out["ci95"] = stats.t.ppf(0.975, out["count"] - 1) * out["std"] / np.sqrt(out["count"])
    return out


def draw(ax, s, xcol, shown=SHOWN):
    for key, label, col, mk, ls in METHODS:
        d = s[s.method == key].sort_values(xcol)
        if key not in shown or d.empty:
            continue
        quantum = key in ("qaoa", "eqe")
        ax.errorbar(d[xcol], d["mean"], yerr=d["ci95"], color=col, marker=mk, ls=ls,
                    ms=6 if key == "qaoa" else 4, lw=1.6 if quantum else 1.0, capsize=2, label=label,
                    mfc="none" if key == "qaoa" else col, zorder=3 if key == "eqe" else 2)
    ax.margins(x=0.04)


def fixed(df, cols):
    """'N=12, L=3, ...' for the columns that take a single value in df."""
    parts = []
    for c, fmt in cols:
        v = df[c].unique()
        if len(v) == 1:
            parts.append(fmt.format(v[0]))
    return ", ".join(parts)


COLS = [("N", "N={}"), ("L", "L={}"), ("K", "K={}"), ("snr_db", "{:g} dB")]


def main(res_dir, P=None):
    D = {k: pd.read_csv(os.path.join(res_dir, f"exp1_{k}.csv")) for k in ("A_snr", "B_N", "C_L", "D_p")}
    n = D["A_snr"].instance.nunique()
    if P is None:
        P = int(D["A_snr"].p.max())

    plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9,
                         "legend.fontsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "legend.frameon": False, "savefig.dpi": 400, "savefig.bbox": "tight",
                         "axes.titlelocation": "left"})
    fig, axs = plt.subplots(2, 2, figsize=(7.2, 5.4))
    tables = []

    s = summarise(D["A_snr"], "snr_db", "E_cap", P); tables.append(s.assign(sweep="A_snr", metric="E_cap"))
    draw(axs[0, 0], s, "snr_db")
    axs[0, 0].set(xlabel="SNR ρ (dB)", ylabel="Sum capacity (nats/s/Hz)",
                  title=f"Capacity vs SNR ({fixed(D['A_snr'], COLS)}, p={P})")

    s = summarise(D["B_N"], "N", "E_cap", P); tables.append(s.assign(sweep="B_N", metric="E_cap"))
    draw(axs[0, 1], s, "N")
    axs[0, 1].set(xlabel="Receive antennas N", ylabel="Sum capacity (nats/s/Hz)",
                  title=f"Capacity vs N ({fixed(D['B_N'], COLS)}, p={P})")

    s = summarise(D["C_L"], "L", "E_cap", P); tables.append(s.assign(sweep="C_L", metric="E_cap"))
    draw(axs[1, 0], s, "L")
    axs[1, 0].set(xlabel="RF chains L", ylabel="Sum capacity (nats/s/Hz)",
                  title=f"Capacity vs L ({fixed(D['C_L'], COLS)}, p={P})")
    axs[1, 0].set_xticks(sorted(D["C_L"].L.unique()))

    s = summarise(D["D_p"], "p", "approx_ratio"); tables.append(s.assign(sweep="D_p", metric="approx_ratio"))
    pmax = int(D["D_p"].p.max())
    flat = s[s.method.isin(CLASSICAL)]
    s = pd.concat([s[~s.method.isin(CLASSICAL)]] +
                  [flat.assign(p=p) for p in range(1, pmax + 1)])    # classical: flat reference lines
    draw(axs[1, 1], s, "p")
    axs[1, 1].set(xlabel="QAOA depth p", ylabel="Approximation ratio E[C]/C*",
                  title=f"Ratio vs depth ({fixed(D['D_p'], COLS)})")
    axs[1, 1].set_xticks(range(1, pmax + 1))

    for ax, letter in zip(axs.flat, "abcd"):
        ax.text(-0.16, 1.04, letter, transform=ax.transAxes, fontweight="bold", fontsize=10)
    h, l = axs[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=len(l), bbox_to_anchor=(0.5, 0.0))
    fig.text(0.99, 0.0, f"n = {n} channels per point; bars: 95 % CI", ha="right", va="top",
             fontsize=7, color="#6B6B6B")
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    out = os.path.join(res_dir, "exp1_performance.png")
    fig.savefig(out)
    plt.close(fig)
    pd.concat(tables).to_csv(os.path.join(res_dir, "exp1_summary.csv"), index=False)
    print("wrote", out, "and exp1_summary.csv")


if __name__ == "__main__":
    a = sys.argv[1:]
    main(a[0], int(a[1]) if len(a) > 1 else None)

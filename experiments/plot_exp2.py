"""Figure for Exp 2 (qubits and memory), from exp2_resources.py output.

Usage:  python experiments/plot_exp2.py RESULTS_DIR [--L 3] [--N-bars 6 8 12 16 20 24 32]
Writes into RESULTS_DIR:
  exp2_resources.png       (a) qubits vs N (grouped bars, L fixed)
                           (b) EQE qubits vs L at N = N_fixed (bars; original QAOA = N, dashed)
                           (c) measured peak memory vs N (log scale, points)
  exp2_memory_summary.csv  median measured peak memory per (method, N)
"""
import os, argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter

ORIG, EQE = "#D55E00", "#0072B2"


def fmt_bytes(v, _=None):
    for unit, s in (("GB", 1e9), ("MB", 1e6), ("kB", 1e3)):
        if v >= s:
            return f"{v/s:g} {unit}"
    return f"{v:g} B"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("res_dir")
    ap.add_argument("--L", type=int, default=3, help="L for panels (a) and (c)")
    ap.add_argument("--N-bars", type=int, nargs="+", default=[6, 8, 12, 16, 20, 24, 32])
    a = ap.parse_args(argv)

    A = pd.read_csv(os.path.join(a.res_dir, "exp2_A_qubits_memory.csv"))
    B = pd.read_csv(os.path.join(a.res_dir, "exp2_B_memory.csv"))

    plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9,
                         "legend.fontsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "legend.frameon": False, "savefig.dpi": 400, "savefig.bbox": "tight",
                         "axes.titlelocation": "left"})
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 3.0), gridspec_kw={"width_ratios": [1.15, 1.65, 0.95]})

    # (a) qubits vs N, grouped bars
    ax = axs[0]
    q = A[(A.table == "qubits_vs_N") & (A.L == a.L) & (A.N.isin(a.N_bars))].sort_values("N")
    x = np.arange(len(q)); w = 0.38
    b1 = ax.bar(x - w / 2, q.n_orig, w, color=ORIG)
    b2 = ax.bar(x + w / 2, q.m_eqe, w, color=EQE)
    ax.bar_label(b1, fontsize=7, padding=1.5)
    ax.bar_label(b2, fontsize=7, padding=1.5)
    ax.set_xticks(x, q.N.astype(int))
    ax.set(xlabel="Receive antennas N", ylabel="Qubits", title=f"Qubits vs N (L={a.L})",
           ylim=(0, q.n_orig.max() * 1.15))

    # (b) EQE qubits vs L, bars; original = N_fixed
    ax = axs[1]
    ql = A[A.table == "qubits_vs_L"].sort_values("L")
    Nf = int(ql.N.iloc[0])
    b = ax.bar(ql.L, ql.m_eqe, 0.72, color=EQE)
    ax.bar_label(b, fontsize=7, padding=1.5)
    ax.axhline(Nf, color=ORIG, ls="--", lw=1.4)
    ax.text(ql.L.max() + 0.4, Nf + 0.4, f"{Nf}", color=ORIG, fontsize=7, ha="right", va="bottom")
    ax.set_xticks(ql.L.astype(int))
    ax.set(xlabel="RF chains L", ylabel="Qubits", title=f"Qubits vs L (N={Nf})", ylim=(0, Nf * 1.15))

    # (c) measured peak memory
    ax = axs[2]
    pk = B[B.L == a.L].groupby(["method", "N"]).peak_bytes.median().reset_index()
    pk.to_csv(os.path.join(a.res_dir, "exp2_memory_summary.csv"), index=False)
    for m, col, mk in (("qaoa", ORIG, "o"), ("eqe", EQE, "^")):
        d = pk[pk.method == m].sort_values("N")
        ax.plot(d.N, d.peak_bytes, color=col, marker=mk, ms=4, lw=1.2)
    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(FuncFormatter(fmt_bytes))
    p = int(B.p.iloc[0])
    ax.set(xlabel="Receive antennas N", ylabel="Peak memory (measured)",
           title=f"Memory vs N (L={a.L}, p={p})")
    ax.margins(x=0.05)

    for ax, letter in zip(axs, "abc"):
        ax.text(-0.2, 1.05, letter, transform=ax.transAxes, fontweight="bold", fontsize=10)
    fig.legend([Patch(color=ORIG), Patch(color=EQE)], ["Original QAOA", "EQE-QAOA"],
               loc="lower center", ncol=2, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    out = os.path.join(a.res_dir, "exp2_resources.png")
    fig.savefig(out)
    plt.close(fig)
    print("wrote", out)


if __name__ == "__main__":
    main()

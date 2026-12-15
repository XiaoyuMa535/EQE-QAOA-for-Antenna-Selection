"""Figures for Exp 2 (qubits and memory), from exp2_resources.py output.

Usage:  python experiments/plot_exp2.py RESULTS_DIR [--L 3] [--N-bars 6 8 12 16 20 24 32]
Writes into RESULTS_DIR:
  exp2_qubits_vs_N.png     qubits vs N, grouped bars (L fixed)
  exp2_qubits_vs_L.png     EQE-QAOA qubits vs L at N = N_fixed (original QAOA = N, dashed)
  exp2_memory_vs_N.png     measured peak memory vs N (log scale)
  exp2_resources.png       the three panels side by side, lettered a-c
  exp2_memory_summary.csv  median measured peak memory per (method, N)
"""
import os, argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter

ORIG, EQE = "#D55E00", "#0072B2"
RC = {"font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "legend.fontsize": 8,
      "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False,
      "axes.spines.right": False, "legend.frameon": False, "savefig.dpi": 400,
      "savefig.bbox": "tight", "axes.titlelocation": "left"}


def fmt_bytes(v, _=None):
    for unit, s in (("GB", 1e9), ("MB", 1e6), ("kB", 1e3)):
        if v >= s:
            return f"{v/s:g} {unit}"
    return f"{v:g} B"


def draw_qubits_vs_N(ax, A, L, N_bars, legend=True):
    q = A[(A.table == "qubits_vs_N") & (A.L == L) & (A.N.isin(N_bars))].sort_values("N")
    x = np.arange(len(q)); w = 0.38
    b1 = ax.bar(x - w / 2, q.n_orig, w, color=ORIG, label="Original QAOA")
    b2 = ax.bar(x + w / 2, q.m_eqe, w, color=EQE, label="EQE-QAOA")
    ax.bar_label(b1, fontsize=7, padding=1.5)
    ax.bar_label(b2, fontsize=7, padding=1.5)
    ax.set_xticks(x, q.N.astype(int))
    ax.set(xlabel="Receive antennas N", ylabel="Qubits", title=f"Qubits vs N (L={L})",
           ylim=(0, q.n_orig.max() * 1.15))
    if legend:
        ax.legend(loc="upper left")


def draw_qubits_vs_L(ax, A, legend=True):
    ql = A[A.table == "qubits_vs_L"].sort_values("L")
    Nf = int(ql.N.iloc[0])
    b = ax.bar(ql.L, ql.m_eqe, 0.72, color=EQE)
    ax.bar_label(b, fontsize=7, padding=1.5)
    ax.axhline(Nf, color=ORIG, ls="--", lw=1.4)
    ax.set_xticks(ql.L.astype(int))
    ax.set(xlabel="RF chains L", ylabel="Qubits", title=f"Qubits vs L (N={Nf})",
           ylim=(0, Nf * (1.42 if legend else 1.15)))
    if legend:
        ax.legend([Line2D([], [], color=ORIG, ls="--", lw=1.4), Patch(color=EQE)],
                  [f"Original QAOA ({Nf})", "EQE-QAOA"], loc="upper center", ncol=2)
    else:
        ax.text(ql.L.max() + 0.4, Nf + 0.4, f"{Nf}", color=ORIG, fontsize=7, ha="right", va="bottom")


def draw_memory_vs_N(ax, B, L, legend=True):
    pk = B[B.L == L].groupby(["method", "N"]).peak_bytes.median().reset_index()
    for m, col, mk, lab in (("qaoa", ORIG, "o", "Original QAOA"), ("eqe", EQE, "^", "EQE-QAOA")):
        d = pk[pk.method == m].sort_values("N")
        ax.plot(d.N, d.peak_bytes, color=col, marker=mk, ms=4, lw=1.2, label=lab)
    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(FuncFormatter(fmt_bytes))
    p = int(B.p.iloc[0])
    ax.set(xlabel="Receive antennas N", ylabel="Peak memory (measured)",
           title=f"Memory vs N (L={L}, p={p})")
    ax.margins(x=0.05)
    if legend:
        ax.legend(loc="lower right")
    return pk


def save(fig, path):
    fig.savefig(path)
    plt.close(fig)
    print("wrote", path)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("res_dir")
    ap.add_argument("--L", type=int, default=3, help="L for the qubits-vs-N and memory figures")
    ap.add_argument("--N-bars", type=int, nargs="+", default=[6, 8, 12, 16, 20, 24, 32])
    a = ap.parse_args(argv)

    A = pd.read_csv(os.path.join(a.res_dir, "exp2_A_qubits_memory.csv"))
    B = pd.read_csv(os.path.join(a.res_dir, "exp2_B_memory.csv"))
    plt.rcParams.update(RC)

    # three separate figures, no panel letters
    fig, ax = plt.subplots(figsize=(3.5, 2.8))
    draw_qubits_vs_N(ax, A, a.L, a.N_bars)
    save(fig, os.path.join(a.res_dir, "exp2_qubits_vs_N.png"))

    fig, ax = plt.subplots(figsize=(3.5, 2.8))
    draw_qubits_vs_L(ax, A)
    save(fig, os.path.join(a.res_dir, "exp2_qubits_vs_L.png"))

    fig, ax = plt.subplots(figsize=(3.5, 2.8))
    pk = draw_memory_vs_N(ax, B, a.L)
    save(fig, os.path.join(a.res_dir, "exp2_memory_vs_N.png"))
    pk.to_csv(os.path.join(a.res_dir, "exp2_memory_summary.csv"), index=False)

    # combined three-panel figure
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 3.0), gridspec_kw={"width_ratios": [1.15, 1.65, 0.95]})
    draw_qubits_vs_N(axs[0], A, a.L, a.N_bars, legend=False)
    draw_qubits_vs_L(axs[1], A, legend=False)
    draw_memory_vs_N(axs[2], B, a.L, legend=False)
    for ax, letter in zip(axs, "abc"):
        ax.text(-0.2, 1.05, letter, transform=ax.transAxes, fontweight="bold", fontsize=10)
    fig.legend([Patch(color=ORIG), Patch(color=EQE)], ["Original QAOA", "EQE-QAOA"],
               loc="lower center", ncol=2, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    save(fig, os.path.join(a.res_dir, "exp2_resources.png"))


if __name__ == "__main__":
    main()

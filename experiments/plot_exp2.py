"""Figure and table for Exp 2 (qubits and memory), from exp2_resources.py output.

Usage:  python experiments/plot_exp2.py RESULTS_DIR [--L 3]
Writes into RESULTS_DIR:
  exp2_resources.png      (a) qubits vs N, (b) qubits vs L, (c) memory vs N
  exp2_memory_summary.csv median measured peak memory per (method, N)
Panel (c) adds the measured peaks when exp2_B_memory.csv exists.
"""
import os, argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

ORIG, EQE = "#D55E00", "#0072B2"
L_COLORS = {2: "#56B4E9", 3: "#0072B2", 4: "#003F6B"}


def fmt_bytes(v, _=None):
    for unit, s in (("GB", 1e9), ("MB", 1e6), ("kB", 1e3)):
        if v >= s:
            return f"{v/s:g} {unit}"
    return f"{v:g} B"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("res_dir")
    ap.add_argument("--L", type=int, default=3, help="L for the memory panel")
    a = ap.parse_args(argv)

    A = pd.read_csv(os.path.join(a.res_dir, "exp2_A_qubits_memory.csv"))
    bpath = os.path.join(a.res_dir, "exp2_B_memory.csv")
    B = pd.read_csv(bpath) if os.path.exists(bpath) else None

    plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9,
                         "legend.fontsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "legend.frameon": False, "savefig.dpi": 400, "savefig.bbox": "tight",
                         "axes.titlelocation": "left"})
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 3.3))

    # (a) qubits vs N
    ax = axs[0]
    qn = A[A.table == "qubits_vs_N"]
    Ns = np.sort(qn.N.unique())
    ax.plot(Ns, Ns, color=ORIG, ls="--", lw=1.4, label="Original QAOA")
    for L, d in qn.groupby("L"):
        ax.plot(d.N, d.m_eqe, color=L_COLORS.get(L, EQE), lw=1.4, label=f"EQE-QAOA, L={L}")
    ax.set(xlabel="Receive antennas N", ylabel="Qubits", title="Qubits vs N")
    handles, labels = ax.get_legend_handles_labels()

    # (b) qubits vs L
    ax = axs[1]
    ql = A[A.table == "qubits_vs_L"].sort_values("L")
    Nf = int(ql.N.iloc[0])
    ax.plot(ql.L, ql.n_orig, color=ORIG, ls="--", lw=1.4, label="Original QAOA")
    ax.plot(ql.L, ql.m_eqe, color=EQE, marker="o", ms=3, lw=1.4, label="EQE-QAOA")
    ax.set(xlabel="RF chains L", ylabel="Qubits", title=f"Qubits vs L (N={Nf})", ylim=(0, Nf + 2))
    ax.legend(loc="lower center", fontsize=7)

    # (c) memory vs N
    ax = axs[2]
    d = qn[qn.L == a.L].sort_values("N")
    d = d[d.N <= (B.N.max() if B is not None else 32)]
    ax.plot(d.N, d.mem_orig_bytes, color=ORIG, ls="--", lw=1.4)      # state vector, 16 * 2^N
    ax.plot(d.N, d.mem_eqe_bytes, color=L_COLORS.get(a.L, EQE), lw=1.4)  # state vector, 16 * 2^m
    if B is not None:
        pk = B.groupby(["method", "N"]).peak_bytes.median().reset_index()
        pk.to_csv(os.path.join(a.res_dir, "exp2_memory_summary.csv"), index=False)
        for m, col, mk in (("qaoa", ORIG, "o"), ("eqe", EQE, "^")):
            q = pk[pk.method == m]
            ax.plot(q.N, q.peak_bytes, ls="none", marker=mk, ms=4, color=col,
                    mfc="none" if m == "qaoa" else col,
                    label=("Original QAOA" if m == "qaoa" else f"EQE-QAOA (L={a.L})") + ", measured peak")
    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(FuncFormatter(fmt_bytes))
    ax.set(xlabel="Receive antennas N", ylabel="Memory (lines: state vector)",
           title=f"Memory vs N (L={a.L})")
    h, l = ax.get_legend_handles_labels()
    handles += h; labels += l

    for ax, letter in zip(axs, "abc"):
        ax.text(-0.22, 1.04, letter, transform=ax.transAxes, fontweight="bold", fontsize=10)
    fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=7, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.17, 1, 1))
    out = os.path.join(a.res_dir, "exp2_resources.png")
    fig.savefig(out)
    plt.close(fig)
    print("wrote", out)


if __name__ == "__main__":
    main()

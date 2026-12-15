"""Figure and tables for Exp 2, from the CSVs written by exp2_resources.py.

Usage:  python experiments/plot_exp2.py RESULTS_DIR [--L 3] [--N-table 12]
Writes into RESULTS_DIR:
  exp2_resources.png        (a) qubits vs N, (b) qubits vs L, (c) state memory vs N,
                            (d) time per expectation+gradient evaluation vs N
  exp2_preprocessing.csv    median time of every preprocessing step at N = --N-table
  exp2_timing_summary.csv   median / min / max per (method, N)
Panels (c)-(d) need exp2_B_timing.csv; without it only (a)-(b) are drawn.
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


def fmt_time(v, _=None):
    if v >= 1:
        return f"{v:g} s"
    if v >= 1e-3:
        return f"{v*1e3:g} ms"
    return f"{v*1e6:g} µs"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("res_dir")
    ap.add_argument("--L", type=int, default=3, help="L for the memory panel")
    ap.add_argument("--N-table", type=int, default=12)
    a = ap.parse_args(argv)

    A = pd.read_csv(os.path.join(a.res_dir, "exp2_A_qubits_memory.csv"))
    bpath = os.path.join(a.res_dir, "exp2_B_timing.csv")
    B = pd.read_csv(bpath) if os.path.exists(bpath) else None

    plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9,
                         "legend.fontsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "legend.frameon": False, "savefig.dpi": 400, "savefig.bbox": "tight",
                         "axes.titlelocation": "left"})
    fig, axs = plt.subplots(2, 2, figsize=(7.2, 5.4))

    # (a) qubits vs N
    ax = axs[0, 0]
    qn = A[A.table == "qubits_vs_N"]
    Ns = np.sort(qn.N.unique())
    ax.plot(Ns, Ns, color=ORIG, ls="--", lw=1.4, label="Original QAOA (N)")
    for L, d in qn.groupby("L"):
        ax.plot(d.N, d.m_eqe, color=L_COLORS.get(L, EQE), lw=1.4, label=f"EQE-QAOA, L={L}")
    ax.set(xlabel="Receive antennas N", ylabel="Qubits", title="Qubits vs N")
    ax.legend(loc="upper left")

    # (b) qubits vs L
    ax = axs[0, 1]
    ql = A[A.table == "qubits_vs_L"].sort_values("L")
    Nf = int(ql.N.iloc[0])
    ax.plot(ql.L, ql.n_orig, color=ORIG, ls="--", lw=1.4, label="Original QAOA")
    ax.plot(ql.L, ql.m_eqe, color=EQE, marker="o", ms=3.5, lw=1.4, label="EQE-QAOA")
    ax.set(xlabel="RF chains L", ylabel="Qubits", title=f"Qubits vs L (N={Nf})", ylim=(0, Nf + 2))
    ax.legend(loc="lower center")

    # (c) state memory vs N
    ax = axs[1, 0]
    d = qn[qn.L == a.L].sort_values("N")
    if B is not None:
        d = d[d.N <= max(B.N.max(), 32)]
    ax.plot(d.N, d.mem_orig_bytes, color=ORIG, ls="--", lw=1.4, label="Original QAOA, state vector")
    ax.plot(d.N, d.mem_eqe_bytes, color=EQE, lw=1.4, label="EQE-QAOA, state vector")
    if B is not None:
        pk = B.groupby(["method", "N"]).peak_bytes.median().reset_index()
        for m, col, mk in (("qaoa", ORIG, "o"), ("eqe", EQE, "^")):
            q = pk[pk.method == m]
            ax.plot(q.N, q.peak_bytes, ls="none", marker=mk, ms=4, color=col,
                    mfc="none" if m == "qaoa" else col,
                    label=("Original" if m == "qaoa" else "EQE") + ", measured peak")
    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(FuncFormatter(fmt_bytes))
    ax.set(xlabel="Receive antennas N", ylabel="Memory", title=f"Memory vs N (L={a.L}, complex128)")
    ax.legend(loc="lower right", fontsize=7)

    # (d) time per evaluation vs N
    ax = axs[1, 1]
    if B is not None:
        s = B.groupby(["method", "N"]).t_eval.agg(["median", "min", "max"]).reset_index()
        for m, col, mk, ls, lab in (("qaoa", ORIG, "o", "--", "Original QAOA"),
                                    ("eqe", EQE, "^", "-", "EQE-QAOA")):
            q = s[s.method == m]
            ax.errorbar(q.N, q["median"], yerr=[q["median"] - q["min"], q["max"] - q["median"]],
                        color=col, marker=mk, ls=ls, lw=1.4, ms=4, capsize=2, label=lab,
                        mfc="none" if m == "qaoa" else col)
        ax.set_yscale("log")
        ax.yaxis.set_major_formatter(FuncFormatter(fmt_time))
        p = int(B.p.iloc[0]); n = B.instance.nunique()
        ax.set(xlabel="Receive antennas N", ylabel="Time per evaluation",
               title=f"Value + gradient time (L={a.L}, p={p})")
        ax.legend(loc="upper left")
        fig.text(0.99, 0.0, f"(d): median over {n} channels, bars min-max; one CPU thread",
                 ha="right", va="top", fontsize=7, color="#6B6B6B")
        s.to_csv(os.path.join(a.res_dir, "exp2_timing_summary.csv"), index=False)
        t = B[B.N == a.N_table]
        if not t.empty:
            cols = ["t_Q", "t_Heff", "t_V", "t_HC", "t_HM", "t_pre", "t_eval"]
            tab = t.groupby("method")[cols + ["qubits", "M", "peak_bytes"]].median()
            tab.to_csv(os.path.join(a.res_dir, "exp2_preprocessing.csv"))
            print(tab.to_string())
    else:
        ax.axis("off")
        ax.text(0.5, 0.5, "Part B (timing) not run yet", ha="center", va="center", color="#6B6B6B")

    for ax, letter in zip(axs.flat, "abcd"):
        ax.text(-0.16, 1.04, letter, transform=ax.transAxes, fontweight="bold", fontsize=10)
    fig.tight_layout()
    out = os.path.join(a.res_dir, "exp2_resources.png")
    fig.savefig(out)
    plt.close(fig)
    print("wrote", out)


if __name__ == "__main__":
    main()

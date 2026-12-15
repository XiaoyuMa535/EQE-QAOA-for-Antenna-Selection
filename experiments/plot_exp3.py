"""Figures and table for Exp 3, from exp3_results.csv written by exp3_conserved.py.

Usage:  python experiments/plot_exp3.py RESULTS_DIR
Writes into RESULTS_DIR:
  exp3_time.png          time to compute Q vs N (log), Pauli-basis vs proposed, per mixer
  exp3_memory.png        peak memory of computing Q vs N (log)
  exp3_unknowns.png      number of unknown coefficients, 4^N vs N (log)
  exp3_correctness.csv   per (N, mixer): eps_C, eps_M, H_eff check, Pauli commutant
                         dimension, distance of the proposed Q from the Pauli solution space
If exp3_end_to_end.csv (from exp3_end_to_end.py) is present, also:
  exp3_e2e_breakdown.png stacked bars: Q / reduction / optimisation time per method,
                         for the N where all three methods ran
  exp3_e2e_total.png     total classical-simulation time vs N (log), three methods
  exp3_e2e_summary.csv   median time of every stage per (N, method)
"""
import os, argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
from matplotlib.patches import Patch

PAULI, PROP = "#D55E00", "#0072B2"
STYLE = {"ring": dict(ls="-", marker="o"), "complete": dict(ls="--", marker="s"),
         "chain": dict(ls=":", marker="^")}
LABEL = {"pauli": "Pauli-basis method", "proposed": "Proposed method"}
RC = {"font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "legend.fontsize": 7,
      "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False,
      "axes.spines.right": False, "legend.frameon": False, "savefig.dpi": 400,
      "savefig.bbox": "tight", "axes.titlelocation": "left"}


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


def _sig2(x):
    from math import floor, log10
    r = round(x, -int(floor(log10(abs(x)))) + 1) if x else 0.0
    return f"{r:g}" if abs(r) < 1e5 else f"{r:.2g}"


def fmt_time2(v):
    """Two significant figures, plain decimals, for labels printed on marks."""
    if v >= 1:
        return f"{_sig2(v)} s"
    if v >= 1e-3:
        return f"{_sig2(v*1e3)} ms"
    return f"{_sig2(v*1e6)} µs"


def fmt_pow10(v, _=None):
    e = int(round(np.log10(v))) if v > 0 else 0
    return f"$10^{{{e}}}$" if abs(np.log10(v) - e) < 1e-9 else ""


def series(ax, D, value, mixers):
    s = D.groupby(["method", "mixer", "N"])[value].agg(["median", "min", "max"]).reset_index()
    for method, col in (("pauli", PAULI), ("proposed", PROP)):
        for mixer in mixers:
            d = s[(s.method == method) & (s.mixer == mixer)].sort_values("N")
            if d.empty:
                continue
            st = STYLE[mixer]
            ax.errorbar(d.N, d["median"], yerr=[d["median"] - d["min"], d["max"] - d["median"]],
                        color=col, ls=st["ls"], marker=st["marker"], ms=4, lw=1.3, capsize=2,
                        mfc="none" if mixer == "complete" else col,
                        label=f"{LABEL[method]}, {mixer} XY")
    ax.set_yscale("log")
    return s


METHODS_E2E = [("qaoa", "Original\nQAOA", ORIG_E2E := "#999999"),
               ("eqe_original", "EQE\n(Pauli Q)", PAULI),
               ("eqe_improved", "EQE\n(proposed Q)", PROP)]
STAGES = [("t_Q", "Q computation", "#D55E00"), ("t_reduce", "Reduction / setup", "#E6C17A"),
          ("t_opt", "QAOA optimisation", "#5B9BD5")]


def end_to_end(res_dir):
    path = os.path.join(res_dir, "exp3_end_to_end.csv")
    if not os.path.exists(path):
        return
    D = pd.read_csv(path)
    D["t_total"] = D.t_Q + D.t_reduce + D.t_opt
    S = D.groupby(["N", "method"])[["t_Q", "t_reduce", "t_opt", "t_total"]].median().reset_index()
    S.to_csv(os.path.join(res_dir, "exp3_e2e_summary.csv"), index=False)
    p = int(D.p.iloc[0]); n = D.instance.nunique()

    # stacked breakdown (share of total time) where all three methods exist
    Ns = sorted(N for N in S.N.unique() if set(S[S.N == N].method) >= {m for m, _, _ in METHODS_E2E})
    if Ns:
        fig, ax = plt.subplots(figsize=(3.5, 3.2))
        w, xs, labels = 0.8, [], []
        short = {"qaoa": "Original QAOA", "eqe_original": "EQE, Pauli Q", "eqe_improved": "EQE, proposed Q"}
        for g, N in enumerate(Ns):
            for k, (m, _, _) in enumerate(METHODS_E2E):
                x = g * (len(METHODS_E2E) + 1) + k
                r = S[(S.N == N) & (S.method == m)].iloc[0]
                bottom = 0.0
                for key, _, col in STAGES:
                    frac = 100 * r[key] / r["t_total"]
                    ax.bar(x, frac, w, bottom=bottom, color=col, edgecolor="white", lw=0.4)
                    bottom += frac
                ax.text(x, 101.5, fmt_time2(r["t_total"]), ha="center", va="bottom", fontsize=7,
                        rotation=90)
                xs.append(x); labels.append(short[m])
            ax.text(g * (len(METHODS_E2E) + 1) + 1, 1.0, f"N={N}", transform=ax.get_xaxis_transform(),
                    ha="center", va="bottom", fontsize=8)
        ax.set_xticks(xs, labels, fontsize=7, rotation=50, ha="right", rotation_mode="anchor")
        ax.set(ylabel="Share of total time (%)", ylim=(0, 140), yticks=[0, 25, 50, 75, 100])
        ax.set_title(f"End-to-end time breakdown (p={p}); labels: total time", pad=16)
        ax.legend([Patch(color=c) for _, _, c in STAGES], [l for _, l, _ in STAGES],
                  loc="upper center", bbox_to_anchor=(0.5, -0.42), ncol=2, fontsize=7)
        save(fig, os.path.join(res_dir, "exp3_e2e_breakdown.png"))

    # total vs N
    fig, ax = plt.subplots(figsize=(3.5, 2.8))
    for (m, lab, col), (ls, mk) in zip(METHODS_E2E, (("-", "o"), ("--", "s"), ("-", "^"))):
        q = D[D.method == m].groupby("N").t_total.agg(["median", "min", "max"]).reset_index()
        ax.errorbar(q.N, q["median"], yerr=[q["median"] - q["min"], q["max"] - q["median"]],
                    color=col, ls=ls, marker=mk, ms=4, lw=1.3, capsize=2,
                    label=lab.replace("\n", " "), mfc="none" if m == "eqe_original" else col)
    po = D[D.method == "eqe_original"]
    if not po.empty:
        Nmax = int(po.N.max()); y = po[po.N == Nmax].t_total.median()
        ax.text(Nmax + 0.4, y, f"N ≥ {Nmax+1}: Pauli Q\nout of memory", ha="left", va="center",
                fontsize=7, color=PAULI)
    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(FuncFormatter(fmt_time))
    ax.set(xlabel="Receive antennas N", ylabel="Classical simulation time",
           title=f"End-to-end time (p={p}, median of {n})")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=3, fontsize=7)
    save(fig, os.path.join(res_dir, "exp3_e2e_total.png"))
    print(S.round(4).to_string(index=False))


def save(fig, path):
    fig.savefig(path)
    plt.close(fig)
    print("wrote", path)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("res_dir")
    a = ap.parse_args(argv)
    D = pd.read_csv(os.path.join(a.res_dir, "exp3_results.csv"))
    mixers = [m for m in ("ring", "complete", "chain") if m in set(D.mixer)]
    n = D.instance.nunique()
    plt.rcParams.update(RC)

    fig, ax = plt.subplots(figsize=(3.5, 2.8))
    series(ax, D, "time_s", mixers)
    ax.yaxis.set_major_formatter(FuncFormatter(fmt_time))
    ax.set(xlabel="Receive antennas N (qubits)", ylabel="Time to compute Q",
           title="Q computation time")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=2, fontsize=7)
    save(fig, os.path.join(a.res_dir, "exp3_time.png"))

    fig, ax = plt.subplots(figsize=(3.5, 2.8))
    series(ax, D, "peak_bytes", mixers)
    ax.yaxis.set_major_formatter(FuncFormatter(fmt_bytes))
    ax.set(xlabel="Receive antennas N (qubits)", ylabel="Peak memory (measured)",
           title="Q computation memory")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=2, fontsize=7)
    save(fig, os.path.join(a.res_dir, "exp3_memory.png"))

    fig, ax = plt.subplots(figsize=(3.5, 2.8))
    Ns = np.arange(int(D.N.min()), int(D.N.max()) + 1)
    ax.plot(Ns, 4.0 ** Ns, color=PAULI, lw=1.4, label=r"Pauli-basis method ($4^N$)")
    ax.plot(Ns, Ns, color=PROP, lw=1.4, ls="--", label=r"Proposed method ($N$)")
    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(FuncFormatter(fmt_pow10))
    ax.set(xlabel="Receive antennas N (qubits)", ylabel="Unknown coefficients",
           title="Unknowns in the Q computation")
    ax.legend(loc="upper left")
    save(fig, os.path.join(a.res_dir, "exp3_unknowns.png"))

    agg = {"eps_C": "max", "eps_M": "max", "heff_ok": "min", "commutant_dim": "first",
           "q_in_commutant": "max", "time_s": "median", "peak_bytes": "median", "unknowns": "first"}
    cols = {k: v for k, v in agg.items() if k in D.columns}
    tab = D.groupby(["N", "mixer", "method"]).agg(cols).reset_index()
    tab.to_csv(os.path.join(a.res_dir, "exp3_correctness.csv"), index=False)
    print(f"{n} channel(s) per point; correctness table:")
    print(tab.to_string(index=False))
    end_to_end(a.res_dir)


if __name__ == "__main__":
    main()

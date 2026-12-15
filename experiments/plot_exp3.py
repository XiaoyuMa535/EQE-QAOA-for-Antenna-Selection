"""Figures and table for Exp 3, from exp3_results.csv written by exp3_conserved.py.

Usage:  python experiments/plot_exp3.py RESULTS_DIR
Writes into RESULTS_DIR:
  exp3_time.png          time to compute Q vs N (log), Pauli-basis vs proposed, per mixer
  exp3_memory.png        peak memory of computing Q vs N (log)
  exp3_unknowns.png      number of unknown coefficients, 4^N vs N (log)
  exp3_correctness.csv   per (N, mixer): eps_C, eps_M, H_eff check, Pauli commutant
                         dimension, distance of the proposed Q from the Pauli solution space
"""
import os, argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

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


if __name__ == "__main__":
    main()

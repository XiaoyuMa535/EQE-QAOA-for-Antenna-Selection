"""Figures and summary for Exp 4, from exp4_results.csv written by exp4_compiled.py.

Usage:  python experiments/plot_exp4.py RESULTS_DIR [--p 1] [--main 6,2]
Writes into RESULTS_DIR (separate figures, no panel letters):
  exp4_2q_count.png   native 2Q gates of the full circuit per (N, L), depth p (log)
  exp4_depth.png      native circuit depth per (N, L), depth p (log)
  exp4_esp.png        estimated success probability per (N, L), depth p (log)
  exp4_2q_vs_p.png    native 2Q gates vs QAOA depth p for the main (N, L)
  exp4_breakdown.png  native 2Q gates of the initial state, one cost layer and one
                      mixer layer, each compiled on its own, for the main (N, L)
  exp4_summary.csv    median (min, max over instances) of every metric
"""
import os, argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

METHODS = [("qaoa", "Original QAOA", "#E69F00", "o", "-"),
           ("eqe", "EQE-QAOA", "#0072B2", "^", "--"),
           ("rx", "EQE-RX", "#009E73", "s", "-")]
HATCH = {"qaoa": "", "eqe": "//", "rx": ".."}
RC = {"font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "legend.fontsize": 7,
      "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False,
      "axes.spines.right": False, "legend.frameon": False, "savefig.dpi": 400,
      "savefig.bbox": "tight", "axes.titlelocation": "left", "hatch.linewidth": 0.6}
METRICS = ["logical_2q", "native_2q", "routing_2q", "native_1q", "native_depth",
           "native_2q_depth", "active_qubits", "esp", "transpile_s"]


def short(v):
    """Two significant figures with k suffix, for labels on bars."""
    if v >= 1e3:
        r = float(f"{v/1e3:.2g}")
        return f"{r:g}k"
    return f"{float(f'{v:.2g}'):g}"


def fmt_count(v, _=None):
    return short(v) if v >= 1 else ""


def save(fig, path):
    fig.savefig(path)
    plt.close(fig)
    print("wrote", path)


ESP_FLOOR = 1e-6


def grouped_bars(ax, S, configs, metric, label_fmt, floor=None):
    w = 0.26
    for k, (m, lab, col, _, _) in enumerate(METHODS):
        for g, (N, L) in enumerate(configs):
            r = S[(S.N == N) & (S.L == L) & (S.method == m)]
            x = g + (k - 1) * w
            if r.empty:
                ax.text(x, 0.02, "n.d.", transform=ax.get_xaxis_transform(), ha="center",
                        va="bottom", fontsize=6, rotation=90, color="#6B6B6B")
                continue
            r = r.iloc[0]
            y, lo, hi = r[(metric, "median")], r[(metric, "min")], r[(metric, "max")]
            if floor is not None and y < floor:          # below the axis floor: stub + label
                ax.bar(x, floor * 1.6, w, bottom=floor, color=col, hatch=HATCH[m],
                       edgecolor="black" if HATCH[m] else "white", lw=0.3,
                       label=lab if g == 0 else None)
                ax.text(x, floor * 3, f"<{floor:.0e}".replace("e-0", "e-"), ha="center",
                        va="bottom", fontsize=6, rotation=90)
                continue
            lo, hi = max(lo, floor or lo), max(hi, floor or hi)
            ax.bar(x, y, w, color=col, hatch=HATCH[m], edgecolor="white" if not HATCH[m] else "black",
                   lw=0.3, label=lab if g == 0 else None)
            if hi > lo:
                ax.errorbar(x, y, yerr=[[y - lo], [hi - y]], color="black", lw=0.6, capsize=1.5)
            ax.text(x, hi * 1.08, label_fmt(y), ha="center", va="bottom", fontsize=6, rotation=90)
    ms = {(int(N), int(L)): int(m) for N, L, m in zip(S.N, S.L, S.m)}
    ax.set_xticks(range(len(configs)),
                  [f"N={N}, L={L}\n(m={int(ms[(N, L)])})" for N, L in configs], fontsize=7)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("res_dir")
    ap.add_argument("--p", type=int, default=1, help="QAOA depth shown in the per-(N, L) figures")
    ap.add_argument("--main", default="6,2", help="(N, L) of the depth and breakdown figures")
    a = ap.parse_args(argv)
    plt.rcParams.update(RC)
    D = pd.read_csv(os.path.join(a.res_dir, "exp4_results.csv"))
    backend = D.backend.iloc[0]
    n = D.instance.nunique()
    S = (D.groupby(["N", "L", "m", "M", "p", "method", "stage"])[METRICS]
         .agg(["median", "min", "max"]).reset_index())
    flat = S.copy()
    flat.columns = ["_".join(c).rstrip("_") if c[1] else c[0] for c in flat.columns]
    flat.to_csv(os.path.join(a.res_dir, "exp4_summary.csv"), index=False)

    F = S[(S.stage == "full") & (S.p == a.p)]
    configs = sorted({(int(N), int(L)) for N, L in zip(F.N, F.L)}, key=lambda t: (t[1], t[0]))
    width = max(3.5, 0.75 * len(configs) + 1.2)
    note = f"{backend}, p={a.p}, median of {n} channel(s); bars: min to max"

    for metric, ylab, title, fname, fmt in [
            ("native_2q", "Native two-qubit gates", "Two-qubit gates after compilation",
             "exp4_2q_count.png", short),
            ("native_depth", "Native circuit depth", "Circuit depth after compilation",
             "exp4_depth.png", short),
            ("esp", "Estimated success probability", "Estimated success probability (higher = better)",
             "exp4_esp.png", lambda v: f"{v:.2g}")]:
        fig, ax = plt.subplots(figsize=(width, 2.9))
        grouped_bars(ax, F, configs, metric, fmt, floor=ESP_FLOOR if metric == "esp" else None)
        ax.set_yscale("log")
        if metric != "esp":
            ax.yaxis.set_major_formatter(FuncFormatter(fmt_count)); ax.yaxis.set_minor_formatter(FuncFormatter(lambda v, _: ''))
            ax.set_ylim(top=ax.get_ylim()[1] * 4)
        else:
            ax.set_ylim(ESP_FLOOR, 30)
            ax.set_yticks([1e-6, 1e-4, 1e-2, 1])
        ax.set(ylabel=ylab, title=f"{title}\n{note}")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.25), ncol=3)
        save(fig, os.path.join(a.res_dir, fname))

    Nm, Lm = (int(v) for v in a.main.split(","))
    G = S[(S.N == Nm) & (S.L == Lm) & (S.stage == "full")]
    if not G.empty:
        fig, ax = plt.subplots(figsize=(3.5, 2.8))
        for m, lab, col, mk, ls in METHODS:
            d = G[G.method == m].sort_values("p")
            if d.empty:
                continue
            y = d[("native_2q", "median")]
            ax.errorbar(d.p, y, yerr=[y - d[("native_2q", "min")], d[("native_2q", "max")] - y],
                        color=col, marker=mk, ls=ls, ms=4, lw=1.3, capsize=2, label=lab)
        ax.set_yscale("log")
        ax.yaxis.set_major_formatter(FuncFormatter(fmt_count)); ax.yaxis.set_minor_formatter(FuncFormatter(lambda v, _: ''))
        ax.set_xticks(sorted(G.p.unique()))
        mm = int(G.m.iloc[0])
        ax.set(xlabel="QAOA depth p", ylabel="Native two-qubit gates",
               title=f"Gate count vs depth\nN={Nm}, L={Lm}, m={mm}, {backend}")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=3)
        save(fig, os.path.join(a.res_dir, "exp4_2q_vs_p.png"))

    B = S[(S.N == Nm) & (S.L == Lm) & (S.stage != "full")]
    if not B.empty:
        stages = [("init", "Initial state", "#8C8C8C"), ("cost", "Cost layer", "#D55E00"),
                  ("mixer", "Mixer layer", "#56B4E9")]
        fig, ax = plt.subplots(figsize=(3.5, 2.8))
        w = 0.26
        labels = [lab for m, lab, *_ in METHODS if m in set(B.method)]
        for k, (st, slab, col) in enumerate(stages):
            xs, ys = [], []
            for g, (m, *_r) in enumerate([t for t in METHODS if t[0] in set(B.method)]):
                r = B[(B.method == m) & (B.stage == st)]
                y = r[("native_2q", "median")].iloc[0] if not r.empty else np.nan
                xs.append(g + (k - 1) * w); ys.append(y)
            yb = [max(v, 0.6) for v in ys]           # zero shown as a stub on the log axis
            ax.bar(xs, yb, w, color=col, label=slab, edgecolor="white", lw=0.3)
            for x, y in zip(xs, ys):
                ax.text(x, max(y, 0.6) * 1.1, short(y) if y >= 1 else "0", ha="center",
                        va="bottom", fontsize=6)
        ax.set_yscale("log")
        ax.set_ylim(0.5, ax.get_ylim()[1] * 3)
        ax.yaxis.set_major_formatter(FuncFormatter(fmt_count)); ax.yaxis.set_minor_formatter(FuncFormatter(lambda v, _: ''))
        ax.set_xticks(range(len(labels)), labels)
        mm = int(B.m.iloc[0])
        ax.set(ylabel="Native two-qubit gates",
               title=f"Two-qubit gates per component, compiled separately\nN={Nm}, L={Lm}, m={mm}, {backend}")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=3)
        save(fig, os.path.join(a.res_dir, "exp4_breakdown.png"))

    cols = ["N", "L", "m", "p", "method"]
    show = flat[(flat.stage == "full")][cols + ["logical_2q_median", "native_2q_median",
                                                 "native_depth_median", "esp_median"]]
    print(show.sort_values(cols).round(4).to_string(index=False))


if __name__ == "__main__":
    main()

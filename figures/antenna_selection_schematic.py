"""Antenna selection schematic for slides (N=8, L=3, K=3).

Run:  python figures/antenna_selection_schematic.py
Writes antenna_selection_schematic.png next to this script (12 in wide, 300 dpi).
Change N, L, K, `sel` (0-based selected antennas) and the y positions to redraw.
"""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle, Polygon, Circle

plt.rcParams.update({"font.size": 20, "savefig.bbox": "tight", "mathtext.fontset": "dejavusans"})
SEL, GREY, DARK, LIGHT = "#0072B2", "#9A9A9A", "#333333", "#DCEAF5"

N, K, L = 8, 3, 3
sel = [1, 4, 6]                       # selected antennas -> x = (0,1,0,0,1,0,1,0)
ant_y = np.linspace(5.20, 0.95, N)
rf_y = [4.25, 3.08, 1.91]
user_y = [4.55, 3.08, 1.61]

fig, ax = plt.subplots(figsize=(12, 7.2))
ax.set_xlim(0, 12); ax.set_ylim(-1.0, 7.0); ax.axis("off")

ax.add_patch(FancyBboxPatch((4.05, 0.40), 7.85, 5.95, boxstyle="round,pad=0.02,rounding_size=0.15",
                            fill=False, ec=DARK, lw=1.4, ls=(0, (5, 3))))
ax.text(4.10, 6.70, "Base station", ha="left", va="center", fontsize=20, color=DARK)
ax.text(2.15, 6.70, r"Channel $\mathbf{G}\in\mathbb{C}^{N\times K}$", ha="center", va="center", fontsize=20)
ax.text(4.58, 5.95, "Antennas", ha="center", va="center", fontsize=18, color=DARK)
ax.text(5.62, 5.95, r"$x_i$", ha="center", va="center", fontsize=20)
ax.text(6.70, 5.95, "RF switch", ha="center", va="center", fontsize=18, color=DARK)
ax.text(8.75, 5.95, "RF chains", ha="center", va="center", fontsize=18, color=DARK)

for k, y in enumerate(user_y):                       # users (phones)
    ax.add_patch(FancyBboxPatch((0.95, y - 0.42), 0.48, 0.84, boxstyle="round,pad=0.02,rounding_size=0.08",
                                fc="white", ec=DARK, lw=1.6))
    ax.add_patch(Rectangle((1.02, y - 0.28), 0.34, 0.52, fc=LIGHT, ec="none"))
    ax.plot([1.30, 1.30], [y + 0.44, y + 0.70], color=DARK, lw=1.6)
    ax.text(0.80, y, f"User {k+1}", ha="right", va="center", fontsize=20)

for uy in user_y:                                     # channel lines
    for i, y in enumerate(ant_y):
        ax.plot([1.30, 4.40], [uy + 0.70, y], color=SEL if i in sel else GREY,
                lw=0.9, alpha=0.55 if i in sel else 0.35, zorder=0)

for i, y in enumerate(ant_y):                         # antennas and x_i
    on = i in sel
    col = SEL if on else GREY
    ax.add_patch(Polygon([(4.40, y + 0.20), (4.40, y - 0.20), (4.78, y)], closed=True,
                         fc=col if on else "white", ec=col, lw=1.6, zorder=3))
    ax.plot([4.78, 6.10], [y, y], color=col, lw=1.6, zorder=2)
    ax.text(5.62, y + 0.13, "1" if on else "0", ha="center", va="bottom", fontsize=18,
            color=SEL if on else "#6B6B6B", fontweight="bold" if on else "normal")

ax.add_patch(Rectangle((6.10, 0.65), 1.20, 4.85, fc="#F4F4F4", ec=DARK, lw=1.4, zorder=1))   # RF switch
for i, y in enumerate(ant_y):
    if i in sel:
        j = sel.index(i)
        ax.plot([6.10, 6.45, 6.95, 7.30], [y, y, rf_y[j], rf_y[j]], color=SEL, lw=2.2, zorder=3)
    else:
        ax.plot([6.10, 6.40], [y, y], color=GREY, lw=1.6, zorder=3)
        ax.plot([6.40, 6.70], [y, y + 0.16], color=GREY, lw=1.6, zorder=3)
        ax.add_patch(Circle((6.40, y), 0.045, fc="white", ec=GREY, lw=1.4, zorder=4))

for j, y in enumerate(rf_y):                          # RF chains
    ax.add_patch(FancyBboxPatch((7.75, y - 0.38), 2.00, 0.76, boxstyle="round,pad=0.02,rounding_size=0.08",
                                fc=LIGHT, ec=SEL, lw=1.8, zorder=3))
    ax.text(8.75, y, f"RF chain {j+1}", ha="center", va="center", fontsize=18, zorder=4)
    ax.plot([7.30, 7.75], [y, y], color=SEL, lw=2.2, zorder=2)
    ax.annotate("", xy=(10.12, y), xytext=(9.77, y),
                arrowprops=dict(arrowstyle="-|>", color=SEL, lw=2.0, mutation_scale=16), zorder=2)

ax.add_patch(FancyBboxPatch((10.12, 1.30), 1.62, 3.55, boxstyle="round,pad=0.02,rounding_size=0.12",
                            fc="white", ec=DARK, lw=1.6, zorder=3))
ax.text(10.93, 3.08, "Baseband\nprocessing\n(joint\ndecoding)", ha="center", va="center",
        fontsize=18, linespacing=1.25, zorder=4)

ax.text(6.0, -0.15,
        r"Select $L$ of $N$ antennas:  $\max_{\mathbf{x}}\ \ln\det\!\left(\mathbf{I}_K+\frac{\rho}{K}\mathbf{G}^H"
        r"\mathrm{diag}(\mathbf{x})\mathbf{G}\right)$  s.t.  $x_i\in\{0,1\},\ \sum_i x_i=L$",
        ha="center", va="center", fontsize=20)
ax.text(6.0, -0.80, f"Example: N = {N} antennas, L = {L} RF chains, K = {K} users",
        ha="center", va="center", fontsize=18, color="#6B6B6B")

out = Path(__file__).with_name("antenna_selection_schematic.png")
fig.savefig(out, dpi=300)
plt.close(fig)
print("wrote", out)

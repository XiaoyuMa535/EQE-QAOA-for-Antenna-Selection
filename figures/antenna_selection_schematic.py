"""Text-free antenna selection schematic for slides (N=8, L=3, K=3).

Run:  python figures/antenna_selection_schematic.py
Writes antenna_selection_schematic.png next to this script (about 8 in wide, 300 dpi).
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

fig, ax = plt.subplots(figsize=(10, 5.4))
ax.set_xlim(0.7, 11.0); ax.set_ylim(0.3, 6.1); ax.axis("off")

ax.add_patch(FancyBboxPatch((4.05, 0.50), 6.75, 5.35, boxstyle="round,pad=0.02,rounding_size=0.15",
                            fill=False, ec=DARK, lw=1.4, ls=(0, (5, 3))))       # base station

for y in user_y:                                       # users
    ax.add_patch(FancyBboxPatch((0.95, y - 0.42), 0.48, 0.84, boxstyle="round,pad=0.02,rounding_size=0.08",
                                fc="white", ec=DARK, lw=1.6))
    ax.add_patch(Rectangle((1.02, y - 0.28), 0.34, 0.52, fc=LIGHT, ec="none"))
    ax.plot([1.30, 1.30], [y + 0.44, y + 0.70], color=DARK, lw=1.6)

for uy in user_y:                                      # channels
    for i, y in enumerate(ant_y):
        ax.plot([1.30, 4.40], [uy + 0.70, y], color=SEL if i in sel else GREY,
                lw=0.9, alpha=0.55 if i in sel else 0.35, zorder=0)

for i, y in enumerate(ant_y):                          # antennas
    on = i in sel
    col = SEL if on else GREY
    ax.add_patch(Polygon([(4.40, y + 0.20), (4.40, y - 0.20), (4.78, y)], closed=True,
                         fc=col if on else "white", ec=col, lw=1.6, zorder=3))
    ax.plot([4.78, 5.60], [y, y], color=col, lw=1.6, zorder=2)

ax.add_patch(Rectangle((5.60, 0.65), 1.20, 4.85, fc="#F4F4F4", ec=DARK, lw=1.4, zorder=1))   # switch
for i, y in enumerate(ant_y):
    if i in sel:
        j = sel.index(i)
        ax.plot([5.60, 5.95, 6.45, 6.80], [y, y, rf_y[j], rf_y[j]], color=SEL, lw=2.2, zorder=3)
    else:
        ax.plot([5.60, 5.90], [y, y], color=GREY, lw=1.6, zorder=3)
        ax.plot([5.90, 6.20], [y, y + 0.16], color=GREY, lw=1.6, zorder=3)
        ax.add_patch(Circle((5.90, y), 0.045, fc="white", ec=GREY, lw=1.4, zorder=4))

for y in rf_y:                                          # RF chains
    ax.add_patch(FancyBboxPatch((7.25, y - 0.32), 1.20, 0.64, boxstyle="round,pad=0.02,rounding_size=0.08",
                                fc=LIGHT, ec=SEL, lw=1.8, zorder=3))
    ax.plot([6.80, 7.25], [y, y], color=SEL, lw=2.2, zorder=2)
    ax.annotate("", xy=(9.00, y), xytext=(8.47, y),
                arrowprops=dict(arrowstyle="-|>", color=SEL, lw=2.0, mutation_scale=16), zorder=2)

ax.add_patch(FancyBboxPatch((9.00, 1.45), 1.40, 3.25, boxstyle="round,pad=0.02,rounding_size=0.12",
                            fc="white", ec=DARK, lw=1.6, zorder=3))   # baseband

out = Path(__file__).with_name("antenna_selection_schematic.png")
fig.savefig(out, dpi=300)
plt.close(fig)
print("wrote", out)

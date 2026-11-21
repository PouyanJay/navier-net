"""Draw the drain's size against time for two saves, frames 1 to 10.

usage: drain_in_time_fig.py <json from drain_in_time.py> <out.png> <label A> <legend A> <label B> <legend B>
Label A is drawn in blue, label B in orange.
"""
import json
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

src, out, label_a, legend_a, label_b, legend_b = sys.argv[1:7]
runs = json.load(open(src))
INK, MUTED, BLUE, ORANGE, GRID = "#1c2430", "#5b6675", "#2f6fb5", "#d9631e", "#e3e7ec"
LAST_MS = 4.5  # frame 10
plt.rcParams.update({"font.family": "Helvetica Neue", "font.size": 11, "text.color": INK, "axes.labelcolor": MUTED,
                     "xtick.color": MUTED, "ytick.color": MUTED})

fig, ax = plt.subplots(figsize=(10, 4.6), dpi=160)
ends = []
for label, legend, colour in ((label_a, legend_a, BLUE), (label_b, legend_b, ORANGE)):
    t, d = np.array(runs[label]["t_ms"]), np.array(runs[label]["drain_Pa"])
    shown = t <= LAST_MS + 1e-6
    ax.plot(t[shown], d[shown], color=colour, lw=2, label=legend, solid_capstyle="round")
    ends.append((d[shown][-1], legend.split(":")[0], colour))
# the two lines end close together: keep their end labels apart
ends.sort()
low, high = ends[0][0], max(ends[1][0], ends[0][0] + 1.3)
for (value, name, colour), y in zip(ends, (low, high)):
    ax.plot([LAST_MS + 0.06], [y], marker="o", ms=5, color=colour, clip_on=False)
    ax.text(LAST_MS + 0.13, y, f"{name}  {value:.1f} Pa", va="center", ha="left", color=INK, fontsize=10.5)

ax.set_xlim(0, LAST_MS)
ax.set_ylim(0, None)
ax.set_xticks([0.5 * k for k in range(10)])
ax.set_xticklabels([f"{k + 1}" for k in range(10)])
ax.set_xlabel("frame  (0.5 ms apart)")
ax.set_ylabel("drain D  (Pa)")
ax.grid(axis="y", color=GRID, lw=0.8)
ax.set_axisbelow(True)
for side in ("top", "right", "left"):
    ax.spines[side].set_visible(False)
ax.spines["bottom"].set_color(GRID)
ax.tick_params(length=0)
ax.legend(loc="upper left", frameon=False, handlelength=1.6)
fig.suptitle("The drain already changes with time", x=0.07, ha="left", fontsize=14, fontweight="bold", y=0.99)
fig.text(0.07, 0.905, "Third dimension's share at each instant, tolerance 5 µm. It is worked out again at every instant, so it is free to change from frame to frame.",
         ha="left", fontsize=10, color=MUTED)
fig.subplots_adjust(top=0.84, right=0.84, left=0.07, bottom=0.13)
fig.savefig(out, facecolor="white")

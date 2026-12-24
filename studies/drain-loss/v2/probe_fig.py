"""Draw the outlines two saves' edge forces rebuild, over the real bubble, frames 1 to 11.

usage: probe_fig.py <shapes.pkl from probe_shapes.py> <out.png> <label A> <legend A> <label B> <legend B> <title> [subtitle]
Label A is drawn in blue, label B in orange; "label:drain" draws that save with its drained part taken out. Same layout as ../shapes_fig.py.
FRAMES=10 in the environment draws frames 1 to 10 only (the default is all 11).
"""
import os
import pickle
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

pkl, out, label_a, legend_a, label_b, legend_b, title = sys.argv[1:8]
SUB = sys.argv[8] if len(sys.argv) > 8 else ""
shapes = pickle.load(open(pkl, "rb"))
N = int(os.environ.get("FRAMES", "11"))  # how many frames to draw, from frame 1
ROWS = N // 2 + 1  # the frames fill two columns; the key takes the cell (or the row) left over
# a label may name which outline to draw: "arm:none" (nothing drained, the default) or "arm:drain" (drained part taken out)
(label_a, key_a), (label_b, key_b) = ((l.split(":") + ["none"])[:2] for l in (label_a, label_b))
A = {k: dict(r, shown=r[key_a]) for k, r in shapes[label_a]["frames"].items() if k <= N}
B = {k: dict(r, shown=r[key_b]) for k, r in shapes[label_b]["frames"].items() if k <= N}
KEY = "shown"
INK, MUTED, BLUE, ORANGE, FILL = "#1c2430", "#5b6675", "#2f6fb5", "#d9631e", "#d5dae1"
plt.rcParams.update({"font.family": "Helvetica Neue", "font.size": 10.5, "text.color": INK})
BOX = dict(facecolor="white", edgecolor="none", pad=1.5, alpha=0.9)

xmax = max(max(r["real"][0].max(), r[KEY][0].max()) for D in (A, B) for r in D.values()) + 110  # room for the numbers beside the longest outline
xmin = min(r["real"][0].min() for r in A.values()) - 60
ymax = max(np.abs(r[KEY][1]).max() for D in (A, B) for r in D.values())
ymax = min(max(ymax, 150) + 15, 260)
height = ROWS * 14 / 2 * (2 * ymax) / (xmax - xmin) + 1.3
fig, axes = plt.subplots(ROWS, 2, squeeze=False, figsize=(14, height), dpi=150, gridspec_kw=dict(wspace=0.03, hspace=0.05))
frame_axes = axes.T.ravel() if N % 2 else axes[:-1].T.ravel()
for k, ax in zip(range(1, N + 1), frame_axes):
    x, h = A[k]["real"]
    ax.fill(np.r_[x, x[::-1]], np.r_[h, -h[::-1]], color=FILL, lw=0)
    for D, col in ((A, BLUE), (B, ORANGE)):
        X, Y, _ = D[k][KEY]
        ax.plot(np.r_[X[::-1], X], np.r_[Y[::-1], -Y], color=col, lw=1.8, solid_joinstyle="round")
    ax.text(xmin + 12, ymax - 12, f"frame {k}", va="top", ha="left", fontsize=11, fontweight="bold", bbox=BOX, zorder=5)
    ax.text(xmax - 12, ymax - 12, f"{A[k][KEY][2]:.2f}", va="top", ha="right", fontsize=10.5, color=BLUE, fontweight="bold", bbox=BOX, zorder=5)
    ax.text(xmax - 12, ymax - 62, f"{B[k][KEY][2]:.2f}", va="top", ha="right", fontsize=10.5, color=ORANGE, fontweight="bold", bbox=BOX, zorder=5)
for ax in axes.ravel():
    ax.set_xlim(xmin, xmax)
    ax.set_ylim(-ymax, ymax)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_color("#e3e7ec")

lg = axes[-1, 1] if N % 2 else axes[-1, 0]
for blank in ([lg] if N % 2 else axes[-1]):
    for spine in blank.spines.values():
        spine.set_visible(False)
x0 = xmin + 40
r1, r2, r3, r4 = (ymax * f for f in (0.73, 0.42, 0.12, -0.19))  # the key's four lines
lg.fill([x0, x0 + 90, x0 + 90, x0], [r1 + 20, r1 + 20, r1 - 20, r1 - 20], color=FILL, lw=0)
lg.text(x0 + 110, r1, "real bubble (from the images)", va="center")
lg.plot([x0, x0 + 90], [r2] * 2, color=BLUE, lw=2)
lg.text(x0 + 110, r2, legend_a, va="center")
lg.plot([x0, x0 + 90], [r3] * 2, color=ORANGE, lw=2)
lg.text(x0 + 110, r3, legend_b, va="center")
lg.text(x0, r4, "numbers: overlap with the real bubble (1 = same shape)", va="center", color=MUTED)
lg.plot([x0, x0 + 400], [-ymax + 30] * 2, color=MUTED, lw=1.2)
lg.text(x0 + 200, -ymax + 42, "400 µm", ha="center", va="bottom", color=MUTED, fontsize=9.5)
fig.suptitle(title, x=0.125, ha="left", fontsize=13.5, fontweight="bold", y=0.925)
if SUB:
    fig.text(0.125, 0.925 - 0.42 / height, SUB, ha="left", fontsize=10.5, color=MUTED)
fig.savefig(out, facecolor="white", bbox_inches="tight")
print("overlap", label_a, " ".join(f"{A[k][KEY][2]:.2f}" for k in range(1, N + 1)))
print("overlap", label_b, " ".join(f"{B[k][KEY][2]:.2f}" for k in range(1, N + 1)))

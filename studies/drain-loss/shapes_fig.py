import pickle, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
S, key, out, title = sys.argv[1:5]
SUB = sys.argv[5] if len(sys.argv) > 5 else "Each outline is walked from the nose tip to the root tip, turning at every step by the curvature its edge force asks for. Fixed inflow."
A = pickle.load(open(f"{S}/shapes_ghost11.pkl", "rb")); B = pickle.load(open(f"{S}/shapes_ghost13-step8000.pkl", "rb"))
INK, MUTED, BLUE, ORANGE, FILL = "#1c2430", "#5b6675", "#2f6fb5", "#d9631e", "#d5dae1"
plt.rcParams.update({"font.family": "Helvetica Neue", "font.size": 10.5, "text.color": INK})
BOX = dict(facecolor="white", edgecolor="none", pad=1.5, alpha=0.9)
xmax = max(max(r["real"][0].max(), r[key][0].max()) for D in (A, B) for r in D.values()) + 40
xmin = min(r["real"][0].min() for r in A.values()) - 60
ymax = max(np.abs(r[key][1]).max() for D in (A, B) for r in D.values()); ymax = min(max(ymax, 150) + 15, 260)
fig, axes = plt.subplots(6, 2, figsize=(14, 6 * 14 / 2 * (2 * ymax) / (xmax - xmin) + 1.3), dpi=150, gridspec_kw=dict(wspace=0.03, hspace=0.05))
for k, ax in zip(range(1, 12), axes.T.ravel()):
    x, h = A[k]["real"]
    ax.fill(np.r_[x, x[::-1]], np.r_[h, -h[::-1]], color=FILL, lw=0)
    for D, col in ((A, BLUE), (B, ORANGE)):
        X, Y, _ = D[k][key]
        ax.plot(np.r_[X[::-1], X], np.r_[Y[::-1], -Y], color=col, lw=1.8, solid_joinstyle="round")
    ax.text(xmin + 12, ymax - 12, f"frame {k}", va="top", ha="left", fontsize=11, fontweight="bold", bbox=BOX, zorder=5)
    ax.text(xmax - 12, ymax - 12, f"{A[k][key][2]:.2f}", va="top", ha="right", fontsize=10.5, color=BLUE, fontweight="bold", bbox=BOX, zorder=5)
    ax.text(xmax - 12, ymax - 62, f"{B[k][key][2]:.2f}", va="top", ha="right", fontsize=10.5, color=ORANGE, fontweight="bold", bbox=BOX, zorder=5)
for ax in axes.ravel():
    ax.set_xlim(xmin, xmax); ax.set_ylim(-ymax, ymax); ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values(): sp.set_color("#e3e7ec")
lg = axes[5, 1]
for sp in lg.spines.values(): sp.set_visible(False)
x0 = xmin + 40
lg.fill([x0, x0 + 90, x0 + 90, x0], [ymax - 50, ymax - 50, ymax - 90, ymax - 90], color=FILL, lw=0); lg.text(x0 + 110, ymax - 70, "real bubble (from the images)", va="center")
lg.plot([x0, x0 + 90], [ymax - 150] * 2, color=BLUE, lw=2); lg.text(x0 + 110, ymax - 150, "rebuilt from ghost11's forces (old loss)", va="center")
lg.plot([x0, x0 + 90], [ymax - 230] * 2, color=ORANGE, lw=2); lg.text(x0 + 110, ymax - 230, "rebuilt from ghost13's forces (new loss, step 8,000)", va="center")
lg.text(x0, ymax - 310, "numbers: overlap with the real bubble (1 = same shape)", va="center", color=MUTED)
lg.plot([x0, x0 + 400], [-ymax + 30] * 2, color=MUTED, lw=1.2); lg.text(x0 + 200, -ymax + 42, "400 µm", ha="center", va="bottom", color=MUTED, fontsize=9.5)
fig.suptitle(title, x=0.125, ha="left", fontsize=13.5, fontweight="bold", y=0.925)
fig.text(0.125, 0.898, SUB, ha="left", fontsize=10.5, color=MUTED)
fig.savefig(f"{S}/{out}", facecolor="white", bbox_inches="tight")
print(xmin, xmax, ymax)

"""Draw the forecasts of forecast.py: frames 8 to 11, each from the frames before it. usage: forecast_fig.py <forecast.pkl> <out.png>"""
import pickle, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.path import Path

rows = pickle.load(open(sys.argv[1], "rb"))
INK, MUTED, BLUE, ORANGE, FILL = "#1c2430", "#5b6675", "#2f6fb5", "#d9631e", "#d5dae1"
plt.rcParams.update({"font.family": "Helvetica Neue", "font.size": 10.5, "text.color": INK})
BOX = dict(facecolor="white", edgecolor="none", pad=1.5, alpha=0.9)
FR = (8, 9, 10, 11)
xmin, xmax, ymax = 170, 1960, 150
fig, axes = plt.subplots(len(FR) + 1, 1, figsize=(11, 8.6), dpi=150, gridspec_kw=dict(hspace=0.05))
close = lambda P: np.r_[P, P[:1]]
for k, ax in zip(FR, axes):
    r = rows[k]; real = r["real"]
    ax.fill(real[:, 0], real[:, 1], color=FILL, lw=0)
    ax.plot(*close(r["hold"][0]).T, color=BLUE, lw=1.3)
    ax.plot(*close(r["speed"][0]).T, color=ORANGE, lw=1.9, solid_joinstyle="round")
    label = f"frame {k}, forecast from frames 1 to {k - 1}"
    ax.text(xmin + 12, ymax - 12, label, va="top", ha="left", fontsize=11, fontweight="bold", bbox=BOX, zorder=5)
    ax.text(xmax - 12, ymax - 12, f"{r['hold'][1]:.2f}", va="top", ha="right", color=BLUE, fontweight="bold", bbox=BOX, zorder=5)
    ax.text(xmax - 12, ymax - 62, f"{r['speed'][1]:.2f}", va="top", ha="right", color=ORANGE, fontweight="bold", bbox=BOX, zorder=5)
    if r["view"] < 1e8:
        ax.plot([r["view"]] * 2, [-ymax + 8, ymax - 8], color=MUTED, lw=1, ls=(0, (4, 3)))
        ax.text(1775, -20, "clean image\nends at the\ndashed line", va="top", ha="left", color=MUTED, fontsize=9)
for ax in axes:
    ax.set_xlim(xmin, xmax); ax.set_ylim(-ymax, ymax); ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values(): s.set_color("#e3e7ec")
lg = axes[-1]
for s in lg.spines.values(): s.set_visible(False)
x0 = xmin + 40
lg.fill([x0, x0 + 90, x0 + 90, x0], [110, 110, 70, 70], color=FILL, lw=0); lg.text(x0 + 110, 90, "real bubble (cleaned outline from the images)", va="center")
lg.plot([x0, x0 + 90], [40] * 2, color=BLUE, lw=1.6); lg.text(x0 + 110, 40, "the frame before, unchanged (no forecast)", va="center")
lg.plot([x0, x0 + 90], [-10] * 2, color=ORANGE, lw=2); lg.text(x0 + 110, -10, "forecast: the frame before, moved on at the speed its history gives", va="center")
lg.text(x0, -60, "numbers: overlap with the real bubble (1 = same shape)", va="center", color=MUTED)
lg.plot([xmax - 460, xmax - 60], [-60] * 2, color=MUTED, lw=1.2); lg.text(xmax - 260, -48, "400 µm", ha="center", va="bottom", color=MUTED, fontsize=9.5)
fig.suptitle("Forecasting the next frame from the outlines before it", x=0.125, ha="left", fontsize=13.5, fontweight="bold", y=0.955)
fig.text(0.125, 0.915, "Each frame is forecast without being read, then compared with its own cleaned outline", ha="left", color=MUTED)
fig.savefig(sys.argv[2], facecolor="white", bbox_inches="tight")
# frame 11 against the whole traced outline, nose tip included (the tip is outside the picture and completed by the tracing)
X, Y = np.meshgrid(np.arange(150, 2000, 2.0), np.arange(-200, 200, 2.0)); q = np.c_[X.ravel(), Y.ravel()]
A, B = Path(rows[11]["speed"][0]).contains_points(q), Path(rows[11]["real"]).contains_points(q)
print("frame 11, whole traced outline:", round(float((A & B).sum() / (A | B).sum()), 3))

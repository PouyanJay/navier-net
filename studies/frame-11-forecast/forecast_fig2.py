"""Forecast against the real frame, with the history it was made from. usage: forecast_fig2.py <outline.npz> <forecast.pkl> <out.png>
Grey: the earlier frames (history). Blue: the real frame being predicted. Red dashed: the forecast. Right column: the nose, enlarged."""
import pickle, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

arc = np.load(sys.argv[1]); L = 300.0; axis = float(arc["axis_star"])
S = np.stack([arc["stations"][..., 0] * L, (arc["stations"][..., 1] - axis) * L], -1)
rows = pickle.load(open(sys.argv[2], "rb"))
INK, MUTED, BLUE, RED, GREY = "#1c2430", "#5b6675", "#2f6fb5", "#d1343f", "#b3bac4"
plt.rcParams.update({"font.family": "Helvetica Neue", "font.size": 10.5, "text.color": INK})
BOX = dict(facecolor="white", edgecolor="none", pad=1.5, alpha=0.9)
FR = (8, 9, 10, 11)
xmin, xmax, ymax = 170, 1970, 150
ZW, ZH = 80.0, 40.0  # the enlarged window: 80 um square
fig, axes = plt.subplots(len(FR) + 1, 2, figsize=(12.6, 9.6), dpi=150,
                         gridspec_kw=dict(hspace=0.06, wspace=0.03, width_ratios=[(xmax - xmin) / (2 * ymax), ZW / (2 * ZH)]))
close = lambda P: np.r_[P, P[:1]]
for k, (ax, zm) in zip(FR, axes):
    r = rows[k]; real = r["real"]; fc, ov, gap, nose = r["speed"]
    tip = real[:, 0].max()
    x0 = tip - 0.75 * ZW
    for a in (ax, zm):
        for j in range(k - 1):
            a.plot(*close(S[j]).T, color=GREY, lw=1.0, zorder=1)
        a.plot(*close(real).T, color=BLUE, lw=2.0, zorder=2, solid_joinstyle="round")
        a.plot(*close(fc).T, color=RED, lw=1.6, ls=(0, (4, 2.5)), zorder=3)
        if r["view"] < 1e8:
            a.plot([r["view"]] * 2, [-ymax + 8, ymax - 8], color=MUTED, lw=1, ls=(0, (1, 2)), zorder=0)
    ax.text(xmin + 12, ymax - 12, f"frame {k}, forecast from frames 1 to {k - 1}", va="top", ha="left", fontsize=11, fontweight="bold", bbox=BOX, zorder=5)
    ax.text(xmin + 12, -ymax + 12, f"overlap {ov:.2f}   edge {gap:.1f} µm apart on average   nose {abs(nose):.0f} µm {'ahead' if nose > 0 else 'behind'}",
            va="bottom", ha="left", color=MUTED, bbox=BOX, zorder=5)
    ax.plot([x0, x0 + ZW, x0 + ZW, x0, x0], [-ZH, -ZH, ZH, ZH, -ZH], color=MUTED, lw=0.8, zorder=4)
    ax.set_xlim(xmin, xmax); ax.set_ylim(-ymax, ymax)
    zm.set_xlim(x0, x0 + ZW); zm.set_ylim(-ZH, ZH)
    zm.plot([x0 + 6, x0 + 16], [-ZH + 8] * 2, color=INK, lw=1.4, zorder=6)
    zm.text(x0 + 5, -ZH + 11, "10 µm", ha="left", va="bottom", fontsize=9, bbox=BOX, zorder=6)
    zm.text(x0 + 4, ZH - 4, "nose,\nenlarged", va="top", ha="left", fontsize=9.5, color=MUTED, bbox=BOX, zorder=6)
for a in axes.ravel():
    a.set_aspect("equal"); a.set_xticks([]); a.set_yticks([])
    for s in a.spines.values(): s.set_color("#e3e7ec")
lg, blank = axes[-1]
for a in (lg, blank):
    for s in a.spines.values(): s.set_visible(False)
lg.set_xlim(xmin, xmax); lg.set_ylim(-ymax, ymax)
x0 = xmin + 40
lg.plot([x0, x0 + 90], [95] * 2, color=GREY, lw=1.4); lg.text(x0 + 110, 95, "earlier frames: the history the forecast is made from", va="center")
lg.plot([x0, x0 + 90], [45] * 2, color=BLUE, lw=2.2); lg.text(x0 + 110, 45, "the real frame being predicted (cleaned outline, not used by the forecast)", va="center")
lg.plot([x0, x0 + 90], [-5] * 2, color=RED, lw=1.8, ls=(0, (4, 2.5))); lg.text(x0 + 110, -5, "the forecast", va="center")
lg.text(x0, -55, "small box on the left: the part enlarged on the right", va="center", color=MUTED)
lg.text(x0, -100, "dotted line in frame 11: the clean image ends there; the real tip beyond it was completed by the tracing", va="center", color=MUTED)
lg.plot([xmax - 460, xmax - 60], [-55] * 2, color=MUTED, lw=1.2); lg.text(xmax - 260, -43, "400 µm", ha="center", va="bottom", color=MUTED, fontsize=9.5)
fig.suptitle("Forecast of the next frame against the real one", x=0.125, ha="left", fontsize=13.5, fontweight="bold", y=0.945)
fig.text(0.125, 0.905, "Each frame is forecast from the earlier frames only, then compared with its own cleaned outline", ha="left", color=MUTED)
fig.savefig(sys.argv[3], facecolor="white", bbox_inches="tight")

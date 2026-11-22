"""Frames 1 to 10 of one run: the bubble its edge forces rebuild without and with the 3D drain (left), and the edge error behind each (right).

usage: summary_fig.py <shapes.pkl> <split.json> <label> <out.png> <title> <subtitle>
"""
import json, pickle, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

pkl, split_json, label, out, title, sub = sys.argv[1:7]
frames = pickle.load(open(pkl, "rb"))[label]["frames"]
split = json.load(open(split_json))[label]
INK, MUTED, BLUE, ORANGE, PURPLE, FILL, RULE = "#1c2430", "#5b6675", "#2f6fb5", "#d9631e", "#7a4fb0", "#d5dae1", "#e3e7ec"
plt.rcParams.update({"font.family": "Helvetica Neue", "font.size": 10.5, "text.color": INK})
BOX = dict(facecolor="white", edgecolor="none", pad=1.5, alpha=0.9)
N = 10
xmin = min(frames[k]["real"][0].min() for k in range(1, N + 1)) - 60
xmax = max(max(frames[k]["real"][0].max(), frames[k]["none"][0].max(), frames[k]["drain"][0].max()) for k in range(1, N + 1)) + 110
ymax = max(max(np.abs(frames[k]["none"][1]).max(), np.abs(frames[k]["drain"][1]).max()) for k in range(1, N + 1))
ymax = min(max(ymax, 150) + 15, 260)
PA_MAX = 21.0
W_LEFT, W_RIGHT = 9.2, 3.9
row_h = W_LEFT * (2 * ymax) / (xmax - xmin)
fig = plt.figure(figsize=(W_LEFT + W_RIGHT + 0.9, N * row_h * 1.05 + 2.6), dpi=140)
gs = fig.add_gridspec(N + 1, 2, width_ratios=[W_LEFT, W_RIGHT], height_ratios=[1] * N + [1.3], hspace=0.06, wspace=0.05)
for k in range(1, N + 1):
    ax = fig.add_subplot(gs[k - 1, 0]); r = frames[k]; s = split[str(k)]
    x, h = r["real"]
    ax.fill(np.r_[x, x[::-1]], np.r_[h, -h[::-1]], color=FILL, lw=0)
    for key, col in (("none", BLUE), ("drain", ORANGE)):
        X, Y, _ = r[key]
        ax.plot(np.r_[X[::-1], X], np.r_[Y[::-1], -Y], color=col, lw=1.8, solid_joinstyle="round")
    ax.text(xmin + 12, ymax - 12, f"frame {k}", va="top", ha="left", fontsize=11, fontweight="bold", bbox=BOX, zorder=5)
    ax.text(xmax - 12, ymax - 12, f"{r['none'][2]:.2f}", va="top", ha="right", color=BLUE, fontweight="bold", bbox=BOX, zorder=5)
    ax.text(xmax - 12, ymax - 62, f"{r['drain'][2]:.2f}", va="top", ha="right", color=ORANGE, fontweight="bold", bbox=BOX, zorder=5)
    same = abs(s["move_before_um"] - s["move_after_um"]) < 0.05
    note = f"edge {s['move_before_um']:.0f} µm off, nothing needs draining" if same else f"edge {s['move_before_um']:.0f} µm off without the drain, {s['move_after_um']:.0f} µm with it"
    ax.text(xmin + 12, -ymax + 12, note, va="bottom", ha="left", color=MUTED, fontsize=9.5, bbox=BOX, zorder=5)
    ax.set_xlim(xmin, xmax); ax.set_ylim(-ymax, ymax); ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values(): sp.set_color(RULE)

    b = fig.add_subplot(gs[k - 1, 1])
    vals = ((s["body_before_Pa"], BLUE), (s["body_kept_Pa"], ORANGE), (s["needed_Pa"], PURPLE))
    for g in (5, 10, 15, 20):
        b.plot([g, g], [-0.6, 2.6], color=RULE, lw=0.8, zorder=0)
    for y, (v, col) in zip((2, 1, 0), vals):
        b.barh(y, v, height=0.62, color=col, lw=0, zorder=2)
        b.text(max(v, 0) + 0.35, y, f"{v:.1f}" if v >= 0.05 else "0", va="center", ha="left", fontsize=9.5, zorder=3)
    b.set_xlim(0, PA_MAX); b.set_ylim(-0.75, 2.75); b.set_yticks([])
    for side in ("top", "right", "bottom"): b.spines[side].set_visible(False)
    b.spines["left"].set_color(MUTED)
    if k == N:
        b.set_xticks([0, 5, 10, 15, 20]); b.tick_params(axis="x", length=0, labelsize=9.5, labelcolor=MUTED); b.set_xlabel("Pa", color=MUTED, fontsize=9.5, labelpad=2)
    else:
        b.set_xticks([])
    if k == 1:
        b.set_title("Edge error behind each bubble, Pa", loc="left", fontsize=11, fontweight="bold", pad=8)

lg = fig.add_subplot(gs[N, 0]); kb = fig.add_subplot(gs[N, 1])
for a in (lg, kb):
    a.set_xticks([]); a.set_yticks([]); a.patch.set_alpha(0); a.set_zorder(-1)
    for sp in a.spines.values(): sp.set_visible(False)
lg.set_xlim(xmin, xmax); lg.set_ylim(-ymax * 1.15, ymax * 1.15)
x0 = xmin + 40
r1, r2, r3, r4 = (ymax * f for f in (0.62, 0.30, -0.02, -0.36))
lg.fill([x0, x0 + 90, x0 + 90, x0], [r1 + 18, r1 + 18, r1 - 18, r1 - 18], color=FILL, lw=0); lg.text(x0 + 110, r1, "real bubble (from the images)", va="center")
lg.plot([x0, x0 + 90], [r2] * 2, color=BLUE, lw=2); lg.text(x0 + 110, r2, "bubble from the edge forces, without the 3D drain", va="center")
lg.plot([x0, x0 + 90], [r3] * 2, color=ORANGE, lw=2); lg.text(x0 + 110, r3, "bubble from the edge forces, with the 3D drain", va="center")
lg.text(x0, r4, "numbers at the right of each bubble: overlap with the real bubble (1 = same shape)", va="center", color=MUTED)
lg.plot([x0, x0 + 400], [-ymax * 0.85] * 2, color=MUTED, lw=1.2); lg.text(x0 + 200, -ymax * 0.85 + 12, "400 µm", ha="center", va="bottom", color=MUTED, fontsize=9.5)
kb.set_xlim(0, 1); kb.set_ylim(0, 1)
for y, col, text in ((0.62, BLUE, "without the drain: all of it stays in 2D"), (0.44, ORANGE, "with the drain: the part left in 2D"), (0.26, PURPLE, "with the drain: the part moved to 3D")):
    kb.fill([0.0, 0.07, 0.07, 0.0], [y - 0.05, y - 0.05, y + 0.05, y + 0.05], color=col, lw=0); kb.text(0.10, y, text, va="center")
kb.text(0.0, 0.07, "sizes are averages along the edge, so the two\nparts do not add up exactly to the first bar", va="center", color=MUTED, fontsize=9.5)
fig.suptitle(title, x=0.125, ha="left", fontsize=14, fontweight="bold", y=0.905)
fig.text(0.125, 0.892, sub, ha="left", color=MUTED, va="top")
fig.savefig(out, facecolor="white", bbox_inches="tight")

"""Compact figures of the article: camera frames, reconstructed fields, rebuilt outlines and backflow threshold (ghost15, step 12,000).

The frames figure shows all twelve camera frames with their times and a scale bar. The other two show the same data as
fig_fields_all and fig_rebuild of the full report, for four frames only.
"""
import json
import pickle

import numpy as np
from matplotlib import patheffects
from matplotlib.colors import Normalize, TwoSlopeNorm
from PIL import Image

from style import *

FRAMES = (2, 5, 8, 10)
L, U, P = 300.0, 0.2, 1601.6 * 0.2 ** 2          # um, m/s, Pa
RAW = "./data/raw/Series-1-w300"
UM = 1.6853932584269662
ROI = (472, 645)
ARC = np.load("./data/processed/Series-1-w300/outline.npz")
DL = "./studies/drain-loss/ghost15/step12000"
STROKE = [patheffects.withStroke(linewidth=1.6, foreground=INK)]
THIN_STROKE = [patheffects.withStroke(linewidth=1.3, foreground=INK)]


def outline(k):
    st = ARC["stations"][k - 1] * L
    return st[:, 0], st[:, 1]


def closed(a):
    return np.r_[a, a[:1]]


# ---- (1) camera frames with the traced outline
ALL_FRAMES, TRACED = range(1, 13), range(1, 12)      # frame 12 belongs to the next cycle and has no outline
BAR = (1050.0, 1550.0)                               # um: a scale bar of 500 um in the free channel of frame 1
fig, axes = plt.subplots(6, 2, figsize=(6.5, 3.62), gridspec_kw=dict(hspace=0.06, wspace=0.03, left=0.005, right=0.995, top=0.995, bottom=0.05))
for k in ALL_FRAMES:
    ax = axes[(k - 1) % 6, (k - 1) // 6]
    grey = np.asarray(Image.open(f"{RAW}/{k}.tif").convert("L"))[ROI[0]:ROI[1], ::-1]
    ax.imshow(grey, cmap="gray", vmin=20, vmax=255, extent=[0, grey.shape[1] * UM, grey.shape[0] * UM, 0], interpolation="bilinear")
    ax.text(16, 14, f"{k}", color="white", fontsize=9, ha="left", va="top", fontweight="bold", path_effects=STROKE)
    ax.text(82 if k < 10 else 122, 19, f"{frame_time_ms(k):.1f} ms", color="white", fontsize=7.5, ha="left", va="top", path_effects=THIN_STROKE)
    ax.set_xticks([]); ax.set_yticks([]); ax.set_xlim(0, 1024 * UM); ax.set_ylim(173 * UM, 0)
    for s in ax.spines.values(): s.set_visible(False)
    if k in TRACED:
        ox, oy = outline(k)
        ax.plot(closed(ox), closed(oy), color=ORANGE, lw=0.8)
    if k == 1:
        ax.plot(BAR, [246, 246], color="white", lw=2.2, solid_capstyle="butt", path_effects=[patheffects.withStroke(linewidth=3.6, foreground=INK)])
        ax.text(0.5 * sum(BAR), 228, r"500 $\mathrm{\mu m}$", color="white", fontsize=7.5, ha="center", va="bottom", path_effects=THIN_STROKE)
    if k == 8:
        yc = 0.5 * (oy.min() + oy.max())
        for label, xt in (("root", ox.min() + 62), ("neck", 800), ("head", ox[np.argmax(oy)]), ("nose", ox.max() + 90)):
            ax.text(xt, yc, label, color="white", fontsize=7, ha="center", va="center", path_effects=STROKE)
lg = fig.add_axes([0.005, 0.0, 0.99, 0.045]); lg.axis("off"); lg.set_xlim(0, 2 * 1024 * UM * 1.015); lg.set_ylim(0, 1)
lg.annotate("", xy=(390, 0.5), xytext=(40, 0.5), arrowprops=dict(arrowstyle="-|>", color=INK, lw=0.9))
lg.text(420, 0.5, "flow direction (images mirrored so that the flow runs left to right)", ha="left", va="center", fontsize=8)
save(fig, "fig_a_frames")

# ---- (2) reconstructed fields in the same four frames
z = np.load(f"{EVID}/fields_ghost15_12k.npz")
xs, ys = z["xs"] * L, z["ys"] * L
ylo, yhi = float(z["y_lo"]) * L, float(z["y_hi"]) * L


def liquid(k, name):
    f = z[f"{k}/{name}"].astype(float).copy(); f[z[f"{k}/alpha"] > 0.5] = np.nan
    return f


PN, UN, TN = Normalize(-240, -60), TwoSlopeNorm(vmin=-300, vcenter=0, vmax=420), Normalize(0, 1.4)
titles = [r"liquid pressure $p_l-p_v$ (Pa)", r"axial velocity $u$ (mm/s), streamlines", r"superheat $T-T_\mathrm{sat}$ (K)"]
fig = plt.figure(figsize=(6.5, 2.42))
gs = fig.add_gridspec(6, 3, height_ratios=[1] * 4 + [0.5, 0.17], hspace=0.1, wspace=0.035, left=0.052, right=0.995, top=0.925, bottom=0.075)
ims = [None] * 3
for r, k in enumerate(FRAMES):
    ox, oy = outline(k)
    for c in range(3):
        ax = fig.add_subplot(gs[r, c])
        if c == 0:
            ims[0] = ax.pcolormesh(xs, ys, liquid(k, "p_liq") * P - float(z[f"{k}/p_vap"]) * P, cmap=SEQ_BLUE.reversed(), norm=PN, shading="auto", rasterized=True)
        elif c == 1:
            u, v = liquid(k, "u") * U * 1e3, liquid(k, "v") * U * 1e3
            ims[1] = ax.pcolormesh(xs, ys, u, cmap=DIVERGING, norm=UN, shading="auto", rasterized=True)
            ax.streamplot(xs, ys, np.nan_to_num(u), np.nan_to_num(v) * (~np.isnan(u)), density=(1.6, 0.5), color=INK, linewidth=0.3, arrowsize=0.35, broken_streamlines=True)
        else:
            ims[2] = ax.pcolormesh(xs, ys, liquid(k, "T"), cmap=SEQ_WARM, norm=TN, shading="auto", rasterized=True)
        ax.fill(ox, oy, color="white", lw=0, zorder=3)
        ax.plot(closed(ox), closed(oy), color=INK, lw=0.6, zorder=4)
        ax.set_xlim(0, 1725); ax.set_ylim(ylo, yhi); ax.set_aspect("equal"); ax.set_yticks([])
        if r == len(FRAMES) - 1:
            ax.set_xticks([0, 500, 1000, 1500]); ax.tick_params(axis="x", labelsize=6.5, length=2, pad=1.5)
            if c == 0: ax.set_xlabel(r"$x$ ($\mathrm{\mu m}$)", fontsize=7, labelpad=0.5, loc="right")
        else:
            ax.set_xticks([])
        for s in ax.spines.values(): s.set_visible(True); s.set_color(MUTED); s.set_linewidth(0.5)
        if r == 0: ax.set_title(titles[c], fontsize=8.5, pad=3)
        if c == 0: ax.set_ylabel(f"{k}", rotation=0, labelpad=6, va="center", fontsize=8.5)
fig.text(0.001, 0.6, "frame", rotation=90, va="center", fontsize=8.5)
for c in range(3):
    cax = fig.add_subplot(gs[5, c]); box = cax.get_position(); cax.set_position([box.x0 + 0.035, box.y0, box.width - 0.07, box.height])
    cb = fig.colorbar(ims[c], cax=cax, orientation="horizontal"); cb.outline.set_linewidth(0.4); cb.ax.tick_params(labelsize=7, length=2)
save(fig, "fig_a_fields")

# ---- (3) outlines rebuilt from the edge forces, and what had to be drained
shapes = pickle.load(open(f"{DL}/shapes_tol5.pkl", "rb"))["ghost15_12k"]["frames"]
split = json.load(open(f"{DL}/summary/split.json"))["ghost15_12k"]
ks = np.arange(1, 11)
xmin = min(shapes[k]["real"][0].min() for k in FRAMES) - 40
xmax = max(max(shapes[k][key][0].max() for key in ("real", "none", "drain")) for k in FRAMES) + 40
ymax = 170
fig = plt.figure(figsize=(6.5, 2.05))
left = fig.add_gridspec(4, 1, hspace=0.07, left=0.045, right=0.375, top=0.9, bottom=0.2)
right = fig.add_gridspec(1, 2, wspace=0.36, left=0.455, right=0.995, top=0.9, bottom=0.2)
for r, k in enumerate(FRAMES):
    ax = fig.add_subplot(left[r, 0]); sh = shapes[k]
    x, h = sh["real"]; ax.fill(np.r_[x, x[::-1]], np.r_[h, -h[::-1]], color=FILL, lw=0)
    X, Y, _ = sh["none"]; ax.plot(np.r_[X[::-1], X], np.r_[Y[::-1], -Y], color=BLUE, lw=0.8)
    X, Y, _ = sh["drain"]; ax.plot(np.r_[X[::-1], X], np.r_[Y[::-1], -Y], color=ORANGE, lw=1.2)
    ax.set_ylabel(f"{k}", rotation=0, labelpad=6, va="center", fontsize=8.5)
    ax.set_xlim(xmin, xmax); ax.set_ylim(-ymax, ymax); ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values(): s.set_visible(True); s.set_color(RULE)
    if r == 0: ax.set_title("(a) outline rebuilt from the edge pressure", loc="left", fontsize=8.5, pad=3)
fig.text(0.045, 0.55, "frame", rotation=90, va="center", fontsize=8.5)
lg = fig.add_axes([0.005, 0.0, 0.42, 0.17]); lg.axis("off"); lg.set_xlim(0, 1); lg.set_ylim(0, 1)
lg.fill([0.0, 0.06, 0.06, 0.0], [0.7, 0.7, 0.92, 0.92], color=FILL, lw=0); lg.text(0.08, 0.81, "measured bubble", va="center", fontsize=7.3)
lg.plot([0.0, 0.06], [0.5, 0.5], color=ORANGE, lw=1.5); lg.text(0.08, 0.5, "rebuilt, drained part taken out", va="center", fontsize=7.3)
lg.plot([0.0, 0.06], [0.19, 0.19], color=BLUE, lw=1.0); lg.text(0.08, 0.19, "rebuilt, nothing drained", va="center", fontsize=7.3)

ax = fig.add_subplot(right[0, 0])
ax.plot(ks, [shapes[k]["drain"][2] for k in ks], "-o", color=ORANGE, ms=3.4, lw=1.3, label="drained part taken out")
ax.plot(ks, [shapes[k]["none"][2] for k in ks], "-o", color=BLUE, ms=2.8, lw=0.9, mfc="white", mew=0.8, label="nothing drained")
ax.set_ylim(0.7, 1.0); ax.set_xlim(0.5, 10.5); ax.set_xticks(ks); ax.tick_params(axis="x", labelsize=7); ax.set_xlabel("frame", labelpad=1); ax.set_ylabel("overlap", labelpad=2)
ax.legend(fontsize=7, loc="lower left", handlelength=1.6, borderaxespad=0.2)
ax.set_title("(b) overlap", loc="left", fontsize=8.5, pad=3)
ax = fig.add_subplot(right[0, 1])
drained = [split[str(k)]["needed_Pa"] for k in ks]
ax.bar(ks, drained, width=0.6, color=PURPLE, lw=0)
for k, v in zip(ks, drained):
    if v >= 0.45: ax.text(k, v + 0.25, f"{v:.1f}", ha="center", va="bottom", fontsize=7)
ax.set_ylim(0, 10); ax.set_xlim(0.5, 10.5); ax.set_xticks(ks); ax.tick_params(axis="x", labelsize=7); ax.set_xlabel("frame", labelpad=1); ax.set_ylabel("drained part (Pa)", labelpad=2)
ax.set_title("(c) drained part (r.m.s.)", loc="left", fontsize=8.5, pad=3)
save(fig, "fig_a_forces")

# ---- (4) threshold of the backflow: the critical inflow and the backflow number (panels (a) and (c) of fig_backflow_threshold)
C = json.load(open(f"{EVID}/backflow_criterion.json")); J = json.load(open(f"{EVID}/backflow.json"))
INF = json.load(open("./studies/drain-loss/ghost15/step12000/inflow.json"))
tt, q_c = np.array(C["t_ms"]), np.array(C["D_max"])
fig, axes = plt.subplots(1, 2, figsize=(5.4, 2.45), gridspec_kw=dict(wspace=0.36, width_ratios=[1.25, 1], left=0.09, right=0.965, top=0.9, bottom=0.17))
ax = axes[0]
ax.fill_between(tt, 0, q_c, color="#f6d9c6", lw=0); ax.fill_between(tt, q_c, 30, color="#dbe7f5", lw=0)
ax.plot(tt, q_c, color=INK, lw=1.6)
pairs = J["pairs"][:9]
ax.plot([p["t_ms"] for p in pairs], [p["max_drain_mL_h"] for p in pairs], "o", ms=3.6, mfc="white", mec=INK, mew=0.9, zorder=5)
ax.axhspan(14, 16, color=PURPLE, alpha=0.16, lw=0); ax.plot([0, 4.5], [20, 20], color=PURPLE, lw=0.8, ls=(0, (3, 2)))
ti, qi = np.linspace(0, 5.0, 200), np.array(INF["window_mL_h"])
ax.plot(ti[ti <= 4.5], qi[ti <= 4.5], color=PURPLE, lw=1.5)
onset = json.load(open(f"{EVID}/backflow_onset_learned.json"))
ax.plot([C["onset_ms"]["20"], onset["onset_learned_ms"]], [20, onset["inflow_at_onset"]], "o", ms=4.2, color=RED, zorder=7, ls="none")
ax.text(0.12, 29.3, "no backflow", fontsize=7.8, va="top", color="#1d4f8c")
ax.text(4.42, 1.2, "backflow beside the head", fontsize=7.8, va="bottom", ha="right", color="#8c3209")
ax.text(0.1, 16.9, "inflow of the reconstruction\n(band 14 to 16)", fontsize=7.2, color=PURPLE, va="bottom", linespacing=0.95)
ax.text(0.1, 20.4, "upper end of the range: 20", fontsize=7.2, color=PURPLE, va="bottom")
ax.set_xlim(0, 4.5); ax.set_ylim(0, 30); ax.set_xlabel("time after frame 1 (ms)", labelpad=1); ax.set_ylabel(r"inlet flow rate $Q_\mathrm{in}$ (mL/h)", labelpad=2)
ax.set_title(r"(a) critical inflow $Q_c$", loc="left", fontsize=9, pad=3)
ax = axes[1]
growth = np.array(C["Vdot"])
for q, colour in ((14, "#a487d3"), (15, PURPLE), (16, "#432368"), (20, MUTED)):
    lam = (np.array(C["D_head"]) + growth) / (q + growth)
    ax.plot(tt, lam, color=colour, lw=1.3)
    ax.text(4.58, lam[-1] + (0.035 if q == 14 else -0.035 if q == 16 else 0), f"{q}", fontsize=7.5, color=colour, va="center")
ax.axhline(1.0, color=INK, lw=0.8, ls=(0, (4, 2))); ax.text(0.1, 1.02, r"$\Lambda=1$", fontsize=8, va="bottom")
ax.text(4.45, 0.46, r"labels: $Q_\mathrm{in}$ in mL/h", fontsize=7.5, va="bottom", ha="right", color=MUTED)
ax.set_xlim(0, 4.5); ax.set_ylim(0.4, 1.6); ax.set_xlabel("time after frame 1 (ms)", labelpad=1); ax.set_ylabel(r"backflow number $\Lambda$", labelpad=2)
ax.set_title("(b) backflow number", loc="left", fontsize=9, pad=3)
save(fig, "fig_a_threshold")

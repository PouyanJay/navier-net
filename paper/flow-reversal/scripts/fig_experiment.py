"""Experiment figures: the twelve camera frames with the traced outlines, and the measured kinematics."""
import json
import numpy as np
from PIL import Image
from matplotlib import patheffects
from style import *

RAW = "./data/raw/Series-1-w300"; UM = 1.6853932584269662; ROI = (472, 645); L = 300.0
arc = np.load("./data/processed/Series-1-w300/outline.npz")
J = json.load(open(f"{EVID}/backflow.json")); z = np.load(f"{EVID}/backflow.npz"); C = json.load(open(f"{EVID}/backflow_criterion.json"))

fig, axes = plt.subplots(6, 2, figsize=(6.5, 3.75), gridspec_kw=dict(hspace=0.06, wspace=0.03, left=0.005, right=0.995, top=0.995, bottom=0.075))
for n in range(1, 13):
    ax = axes[(n - 1) % 6, (n - 1) // 6]
    grey = np.asarray(Image.open(f"{RAW}/{n}.tif").convert("L"))[ROI[0]:ROI[1], ::-1]
    ax.imshow(grey, cmap="gray", vmin=20, vmax=255, extent=[0, grey.shape[1] * UM, grey.shape[0] * UM, 0], interpolation="bilinear")
    if n <= 11:
        st = arc["stations"][n - 1] * L; ax.plot(np.r_[st[:, 0], st[:1, 0]], np.r_[st[:, 1], st[:1, 1]], color=ORANGE, lw=0.8)
    ax.text(16, 16, f"{n}", color="white", fontsize=9, ha="left", va="top", fontweight="bold", path_effects=[patheffects.withStroke(linewidth=1.6, foreground=INK)])
    ax.set_xticks([]); ax.set_yticks([]); ax.set_xlim(0, 1024 * UM); ax.set_ylim(173 * UM, 0)
    for s in ax.spines.values(): s.set_visible(False)
lg = fig.add_axes([0.005, 0.0, 0.99, 0.06]); lg.axis("off"); lg.set_xlim(0, 2 * 1024 * UM * 1.015); lg.set_ylim(0, 1)
lg.plot([40, 540], [0.75, 0.75], color=INK, lw=1.2); lg.text(580, 0.75, r"500 $\mathrm{\mu m}$", ha="left", va="center", fontsize=8)
lg.annotate("", xy=(1300, 0.75), xytext=(950, 0.75), arrowprops=dict(arrowstyle="-|>", color=INK, lw=0.9)); lg.text(1330, 0.75, "flow direction (images mirrored so that the flow runs left to right)", ha="left", va="center", fontsize=8)
save(fig, "fig_frames")

rows = J["rows"]; t = np.array([r["t_ms"] for r in rows]); pairs = J["pairs"]
fig = plt.figure(figsize=(6.5, 5.2)); gs = fig.add_gridspec(3, 2, height_ratios=[0.8, 1, 1], hspace=0.6, wspace=0.42, left=0.085, right=0.93, top=0.955, bottom=0.08)
ax = fig.add_subplot(gs[0, :])
cols = plt.cm.viridis(np.linspace(0.92, 0.05, 10))
for k in range(1, 11):
    st = arc["stations"][k - 1] * L; ax.plot(np.r_[st[:, 0], st[:1, 0]], np.r_[st[:, 1], st[:1, 1]] + 150.0 - float(arc["axis_star"]) * L, color=cols[k - 1], lw=0.9)
ax.axhline(300, color=INK, lw=1.0); ax.axhline(0, color=INK, lw=1.0)
ax.set_xlim(150, 1725); ax.set_ylim(-5, 305); ax.set_aspect("equal"); ax.set_xlabel(r"$x$ ($\mathrm{\mu m}$)", labelpad=1); ax.set_ylabel(r"$y$ ($\mathrm{\mu m}$)"); ax.set_yticks([0, 150, 300])
ax.set_title("(a) traced outlines, frames 1 (light) to 10 (dark), between the channel walls", loc="left")
ax = fig.add_subplot(gs[1, 0])
ax.plot(t, [r["nose_um"] for r in rows], color=BLUE, label="nose"); ax.plot(t, [r["head_x_um"] for r in rows], color=ORANGE, label="widest section"); ax.plot(t, [r["root_um"] for r in rows], color=MUTED, label="root")
ax.set_ylabel(r"position $x$ ($\mathrm{\mu m}$)"); ax.set_xlabel("time after frame 1 (ms)"); ax.legend(fontsize=7.5, loc="upper left", handlelength=1.4); ax.set_title("(b) positions", loc="left"); ax.set_xlim(0, 4.5)
ax = fig.add_subplot(gs[1, 1])
ax.plot(t, [r["nose_speed_mm_s"] for r in rows], color=BLUE, label="time spline"); ax.plot([p["t_ms"] for p in pairs[:9]], [p["nose_speed_mm_s"] for p in pairs[:9]], "o", ms=3.6, mfc="white", mec=BLUE, mew=0.9, label="frame to frame")
ax.axhline(92.6, color=MUTED, lw=0.7, ls=(0, (4, 2))); ax.text(4.45, 96, "mean inlet speed at 15 mL/h", fontsize=7.5, ha="right", color=MUTED)
ax.set_ylabel(r"nose speed $U_\mathrm{n}$ (mm/s)"); ax.set_xlabel("time after frame 1 (ms)"); ax.set_ylim(80, 250); ax.set_xlim(0, 4.5); ax.legend(fontsize=7.5, loc="upper left", handlelength=1.4); ax.set_title("(c) nose speed", loc="left")
ax = fig.add_subplot(gs[2, 0])
ax.plot(t, [r["volume_nL"] for r in rows], color=BLUE); ax.set_ylabel("vapour volume $V$ (nL)", color=BLUE); ax.set_xlabel("time after frame 1 (ms)"); ax.set_xlim(0, 4.5); ax.set_ylim(10, 30)
a2 = ax.twinx(); a2.plot(t, [r["growth_mL_h"] for r in rows], color=ORANGE); a2.plot([p["t_ms"] for p in pairs[:9]], [p["growth_mL_h"] for p in pairs[:9]], "o", ms=3.6, mfc="white", mec=ORANGE, mew=0.9)
a2.set_ylabel(r"growth rate $\dot V$ (mL/h)", color=ORANGE); a2.spines["right"].set_visible(True); a2.set_ylim(0, 16); ax.set_title("(d) volume (full-depth slab) and growth", loc="left")
ax = fig.add_subplot(gs[2, 1])
HW = z["HW"]; XG = z["XG"]; neck = []
for i, r in enumerate(rows):
    m = (XG > r["root_um"] + 150) & (XG < r["head_x_um"]); x = XG[m]; w = 2 * HW[i][m]
    k0 = int(np.argmax(w[x < r["root_um"] + 0.4 * (r["nose_um"] - r["root_um"])])); j = k0 + int(np.argmin(w[k0:]))
    neck.append(w[j] if (j > k0 and w[k0] - w[j] >= 2.0) else np.nan)
ax.plot(t, [2 * r["head_halfwidth_um"] for r in rows], color=ORANGE, label="head (widest)"); ax.plot(t, neck, color=BLUE, label="neck")
ax.plot(t, np.array(C["bbar"]) * 300, color=MUTED, label="length-averaged")
ax.set_ylabel(r"width ($\mathrm{\mu m}$)"); ax.set_xlabel("time after frame 1 (ms)"); ax.set_xlim(0, 4.5); ax.set_ylim(0, 260); ax.legend(fontsize=7.5, loc="lower left", handlelength=1.4, ncol=1, bbox_to_anchor=(0.0, 0.0)); ax.set_title("(e) widths", loc="left")
save(fig, "fig_kinematics")
print("neck width frames 1..10:", [round(neck[int(round((k - 1) * 0.5 / 0.025))], 1) for k in range(1, 11)])

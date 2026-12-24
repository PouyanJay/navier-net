"""Interface force balance: (1) pressure balance along the edge for four frames; (2) bubbles rebuilt from the edge forces with and without the third-dimension share, frames 1 to 10, with the edge error behind each."""
import json, pickle
import numpy as np
from style import *

E = np.load(f"{EVID}/edge_ghost15_12k.npz"); ES = json.load(open(f"{EVID}/edge_ghost15_12k.json"))
DL = "./studies/drain-loss/ghost15/step12000"
frames = pickle.load(open(f"{DL}/shapes_tol5.pkl", "rb"))["ghost15_12k"]["frames"]; split = json.load(open(f"{DL}/summary/split.json"))["ghost15_12k"]
BOX = dict(facecolor="white", edgecolor="none", pad=1.0, alpha=0.9)

# ---- (1) balance along the edge
FR = (2, 6, 8, 10)
fig, axes = plt.subplots(2, 4, figsize=(6.5, 3.9), sharex="col", gridspec_kw=dict(hspace=0.12, wspace=0.1, height_ratios=[1.25, 1], left=0.09, right=0.99, top=0.94, bottom=0.25))
for c, k in enumerate(FR):
    s = E[f"{k}/s"]; need, have = E[f"{k}/need"], E[f"{k}/have"]; root, dr, kept = E[f"{k}/root"], E[f"{k}/drained"], E[f"{k}/kept"]
    a = axes[0, c]
    l1, = a.plot(s, need, color=INK, lw=1.4); l2, = a.plot(s, have, color=BLUE, lw=1.2); l3, = a.plot(s, have - root, color=RED, lw=1.0, ls=(0, (3, 2)))
    a.set_ylim(60, 370); a.set_title(f"frame {k}", fontsize=9, pad=3)
    b = axes[1, c]
    b.axhline(0, color=MUTED, lw=0.5)
    l4 = b.fill_between(s, 0, dr, color=PURPLE, alpha=0.55, lw=0); l5, = b.plot(s, kept, color=ORANGE, lw=1.1); l6, = b.plot(s, kept + dr, color=INK, lw=0.7, ls=(0, (1, 1.5)))
    b.set_ylim(-70, 45); b.set_xlabel(r"$s$ ($\mathrm{\mu m}$)", labelpad=1)
    for ax in (a, b):
        ax.set_xlim(0, s[-1])
        if c: ax.set_yticklabels([])
    a.text(0.03, 0.93, "nose", transform=a.transAxes, fontsize=7.5, color=MUTED, va="top"); a.text(0.88, 0.93, "root", transform=a.transAxes, fontsize=7.5, color=MUTED, ha="right", va="top")
axes[0, 0].set_ylabel("pressure jump (Pa)"); axes[1, 0].set_ylabel("mismatch (Pa)")
fig.legend([l1, l2, l3, l6, l5, l4], ["needed by the measured shape, $\\sigma(\\frac{\\pi}{4}\\kappa_\\parallel+\\kappa_\\perp)$", "given by the fields, $p_v-p_l$", "fields with the root law taken out",
                                 "mismatch outside the root law, $r-\\mathcal{R}$", "kept part $r_k$", "drained part $r_d$"], loc="lower center", ncol=2, fontsize=7.8, handlelength=1.8, columnspacing=1.6, bbox_to_anchor=(0.54, 0.0))
save(fig, "fig_edge_balance")

# ---- (2) rebuilt bubbles and the error behind each
N = 10
xmin = min(frames[k]["real"][0].min() for k in range(1, N + 1)) - 40
xmax = max(max(frames[k]["real"][0].max(), frames[k]["none"][0].max(), frames[k]["drain"][0].max()) for k in range(1, N + 1)) + 170
ymax = 165
fig = plt.figure(figsize=(6.5, 8.75)); gs = fig.add_gridspec(N, 2, width_ratios=[4.6, 1.7], hspace=0.06, wspace=0.04, left=0.01, right=0.985, top=0.972, bottom=0.092)
for k in range(1, N + 1):
    ax = fig.add_subplot(gs[k - 1, 0]); r = frames[k]; sp = split[str(k)]
    x, h = r["real"]; ax.fill(np.r_[x, x[::-1]], np.r_[h, -h[::-1]], color=FILL, lw=0)
    for key, col in (("none", BLUE), ("drain", ORANGE)):
        X, Y, _ = r[key]; ax.plot(np.r_[X[::-1], X], np.r_[Y[::-1], -Y], color=col, lw=1.2)
    ax.text(xmin + 10, ymax - 10, f"frame {k}", va="top", ha="left", fontsize=8.5, fontweight="bold", bbox=BOX, zorder=5)
    ax.text(xmax - 8, ymax - 10, f"{r['none'][2]:.2f}", va="top", ha="right", color=BLUE, fontsize=8.5, bbox=BOX, zorder=5)
    ax.text(xmax - 8, ymax - 58, f"{r['drain'][2]:.2f}", va="top", ha="right", color=ORANGE, fontsize=8.5, bbox=BOX, zorder=5)
    ax.set_xlim(xmin, xmax); ax.set_ylim(-ymax, ymax); ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
    for s_ in ax.spines.values(): s_.set_visible(True); s_.set_color(RULE)
    b = fig.add_subplot(gs[k - 1, 1])
    for gx in (5, 10): b.plot([gx, gx], [-0.6, 2.6], color=RULE, lw=0.6, zorder=0)
    for y, (v, col) in zip((2, 1, 0), ((sp["body_before_Pa"], BLUE), (sp["body_kept_Pa"], ORANGE), (sp["needed_Pa"], PURPLE))):
        b.barh(y, v, height=0.6, color=col, lw=0); b.text(v + 0.35, y, f"{v:.1f}" if v >= 0.05 else "0", va="center", ha="left", fontsize=7.5)
    b.set_xlim(0, 16.5); b.set_ylim(-0.75, 2.75); b.set_yticks([]); b.spines["bottom"].set_visible(False)
    if k == N: b.set_xticks([0, 5, 10, 15]); b.tick_params(axis="x", length=0)
    else: b.set_xticks([])
    if k == 1: b.set_title("edge mismatch (Pa)", fontsize=8.5, loc="left", pad=3)
lg = fig.add_axes([0.02, 0.0, 0.96, 0.062]); lg.axis("off"); lg.set_xlim(0, 1); lg.set_ylim(0, 1)
lg.fill([0.0, 0.035, 0.035, 0.0], [0.62, 0.62, 0.9, 0.9], color=FILL, lw=0); lg.text(0.045, 0.76, "measured bubble (numbers: overlap)", va="center", fontsize=8)
lg.plot([0.0, 0.035], [0.42, 0.42], color=BLUE, lw=1.6); lg.text(0.045, 0.42, "rebuilt from the forces as they are", va="center", fontsize=8)
lg.plot([0.0, 0.035], [0.1, 0.1], color=ORANGE, lw=1.6); lg.text(0.045, 0.1, "rebuilt with the drained part taken out", va="center", fontsize=8)
for y, col, text in ((0.76, BLUE, "mismatch outside the root law"), (0.42, ORANGE, "kept part $r_k$"), (0.1, PURPLE, "drained part $r_d$")):
    lg.fill([0.66, 0.68, 0.68, 0.66], [y - 0.12, y - 0.12, y + 0.12, y + 0.12], color=col, lw=0); lg.text(0.69, y, text, va="center", fontsize=8)
save(fig, "fig_rebuild")

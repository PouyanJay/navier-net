"""Outlines of frames 7 to 11 with the neck, the section where the forward and backward liquid streams meet, and the stretch of backward flow.
Liquid flow through a fixed section: Q = Q_in - D, D = rate at which the vapour volume upstream of the section shrinks (width x depth).
usage: fig_outlines.py"""
import sys
import numpy as np
from scipy.interpolate import CubicSpline
sys.path.insert(0, "./paper/flow-reversal/scripts")
from style import plt, INK, MUTED, RULE, FILL, BLUE, ORANGE

HERE = "./studies/pinch-off"
arc = np.load("./data/processed/Series-1-w300/outline.npz")
L, H, ROOT, VIEW = 300.0, 150.0, 225.0, 1725.8
UM3_MS = 1e-18 / 1e-3 / (1e-6 / 3600)
axis = float(arc["axis_star"])
S = np.stack([arc["stations"][..., 0] * L, (arc["stations"][..., 1] - axis) * L], -1)
T = arc["t_star"] * 1.5
spl = CubicSpline(T, S, axis=0)
XG = np.arange(200.0, 1760.0, 1.0)
Q_SHOW, Q_BAND = 15.0, (14.0, 20.0)


def width(P):
    up = P[:321]; x, y = up[::-1, 0], np.abs(up[::-1, 1])
    keep = np.r_[True, np.diff(x) > 0]
    return 2 * np.interp(XG, x[keep], y[keep], left=0, right=0)


def d_profile(t, h=0.02):
    return -np.cumsum((width(spl(t + h)) - width(spl(t - h))) * H / (2 * h)) * UM3_MS


def neck(w):
    j = int(np.argmax(w)); i0 = int(np.searchsorted(XG, ROOT + 150)); i1 = int(np.searchsorted(XG, ROOT + 330))
    b = i0 + int(np.argmax(w[i0:i1])); k = b + int(np.argmin(w[b:j]))
    return XG[k], w[k], XG[j]


frames = [7, 8, 9, 10, 11]
fig, axes = plt.subplots(len(frames), 1, figsize=(7.2, 6.3), sharex=True)
fig.subplots_adjust(hspace=0.12)
table = []
for a, k in zip(axes, frames):
    t = min(T[k - 1], T[-1] - 0.02)
    P = S[k - 1]; w = width(P); xn, wn, xs = neck(w); D = d_profile(t)
    x = XG - ROOT
    a.fill_between(x, -150, 150, color="#eef3f9", lw=0)
    back = D > Q_SHOW
    a.fill_between(x, -150, 150, where=back, color=ORANGE, alpha=0.28, lw=0)
    a.fill(P[:, 0] - ROOT, P[:, 1], color="white", ec=INK, lw=0.9, zorder=3)
    a.axhline(150, color=MUTED, lw=1.0); a.axhline(-150, color=MUTED, lw=1.0)
    a.plot([xn - ROOT] * 2, [-wn / 2, wn / 2], color=BLUE, lw=1.6, zorder=4)
    a.text(xn - ROOT, 0, f" neck {wn:.0f} µm", color=INK, fontsize=7.5, va="center", ha="left", zorder=5)
    row = dict(frame=k, t=float(T[k - 1]), neck_w=float(wn), neck_x=float(xn - ROOT), shoulder=float(xs - ROOT), D_sh=float(np.interp(xs, XG, D)),
               q_neck=float(Q_SHOW - np.interp(xn, XG, D)))
    for Q in (*Q_BAND, Q_SHOW):
        idx = np.nonzero(D > Q)[0]
        row[f"meet_{Q:.0f}"] = float(XG[idx[0]] - ROOT) if len(idx) else None
    if row["meet_15"] is not None:
        xm = row["meet_15"]
        a.plot([xm, xm], [-150, 150], color=ORANGE, lw=1.2, zorder=2)
        a.annotate("", xy=(xm - 14, 128), xytext=(xm - 150, 128), arrowprops=dict(arrowstyle="-|>", color=BLUE, lw=1.1), zorder=6)
        a.annotate("", xy=(xm + 14, 128), xytext=(xm + 14 + 0.75 * (xs - ROOT - xm) + 40, 128), arrowprops=dict(arrowstyle="-|>", color=ORANGE, lw=1.1), zorder=6)
    else:
        a.annotate("", xy=(xs - ROOT - 60, 128), xytext=(xs - ROOT - 260, 128), arrowprops=dict(arrowstyle="-|>", color=BLUE, lw=1.1), zorder=6)
        a.text(xs - ROOT + 190, 95, "liquid still forward everywhere", color=MUTED, fontsize=7.5, va="center")
    a.text(-95, 0, f"frame {k}\n{T[k - 1]:.1f} ms", color=INK, fontsize=8, va="center", ha="center")
    a.set(xlim=(-150, 1560), ylim=(-165, 165), aspect="equal")
    a.set_yticks([]); a.spines["left"].set_visible(False)
    if k != frames[-1]:
        a.tick_params(bottom=False); a.spines["bottom"].set_visible(False)
    table.append(row)
axes[-1].axvline(VIEW - ROOT, color=MUTED, lw=0.7, ls=(0, (3, 2)))
axes[-1].text(VIEW - ROOT + 14, 0, "edge of view", color=MUTED, fontsize=7, rotation=90, va="center")
axes[-1].set_xlabel("distance from the root of the bubble (µm)")
axes[0].text(-20, 245, "Inlet flow 15 mL/h.  Blue arrow: liquid moving forward.  Orange arrow and shading: liquid moving backward.\nOrange line: where the two streams meet.",
             color=INK, fontsize=8, linespacing=1.5)
fig.savefig(f"{HERE}/fig_outlines.png", dpi=220); fig.savefig(f"{HERE}/fig_outlines.pdf")
import json; json.dump(table, open(f"{HERE}/outline_table.json", "w"), indent=1)
for r in table: print(r)

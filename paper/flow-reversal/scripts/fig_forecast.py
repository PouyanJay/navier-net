"""Forecast figures from forecast_report.py: one frame ahead (frames 8 to 11), three ahead from frame 7, from frames 6 and 8, and accuracy against lead."""
import json, pickle
import numpy as np
from style import *

arc = np.load("./data/processed/Series-1-w300/outline.npz"); L = 300.0; axis = float(arc["axis_star"])
S = np.stack([arc["stations"][..., 0] * L, (arc["stations"][..., 1] - axis) * L], -1)
shapes = pickle.load(open(f"{EVID}/forecast_report.pkl", "rb")); cases = {(c["known"], c["ahead"]): c for c in json.load(open(f"{EVID}/forecast_report.json"))}
close = lambda P: np.r_[P, P[:1]]
BOX = dict(facecolor="white", edgecolor="none", pad=1.0, alpha=0.9)
X_MEASURED = 1690.0   # frame 11: no rim points beyond this, the nose cap is an extrapolation of the tracing


def draw_real(a, real, cut):
    R = close(real)
    if cut:
        m = R[:, 0] <= X_MEASURED
        Rm = np.where(m[:, None], R, np.nan); Rx = np.where(~m[:, None], R, np.nan)
        a.plot(*Rm.T, color=BLUE, lw=1.5, zorder=2); a.plot(*Rx.T, color=BLUE, lw=0.9, ls=(0, (1, 1.6)), zorder=2)
    else:
        a.plot(*R.T, color=BLUE, lw=1.5, zorder=2)


def panel(ax, K, n, label, note=True, zoom=None, label_right=False):
    sh = shapes[(K, n)]; c = cases[(K, n)]["spline"]; real, fc = sh["real"], sh["spline"]; cut = sh["view"] < 1e8
    for a in ([ax] if zoom is None else [ax, zoom]):
        for j in range(K): a.plot(*close(S[j]).T, color=GREY, lw=0.6, zorder=1)
        draw_real(a, real, cut); a.plot(*close(fc).T, color=RED, lw=1.2, ls=(0, (3.5, 2)), zorder=3)
        if cut: a.plot([sh["view"]] * 2, [-140, 140], color=MUTED, lw=0.7, ls=(0, (1, 2)), zorder=0)
        a.set_xticks([]); a.set_yticks([]); a.set_aspect("equal")
        for s in a.spines.values(): s.set_visible(True); s.set_color(RULE)
    x0 = 190 if note else -80; ax.set_xlim(x0, 1790); ax.set_ylim(-150, 150)
    ax.text(x0 + 12, 138, label, va="top", ha="left", fontsize=8.5, fontweight="bold", bbox=BOX, zorder=5)
    txt = f"overlap {c['overlap']:.2f}, edge distance {c['edge_rms_um']:.1f} $\\mathrm{{\\mu m}}$"
    if c["nose_um"] is not None: txt += f", nose {abs(c['nose_um']):.0f} $\\mathrm{{\\mu m}}$ {'ahead' if c['nose_um'] > 0 else 'behind'}"
    if note: ax.text(x0 + 12, -138, txt, va="bottom", ha="left", fontsize=7.8, color=MUTED, bbox=BOX, zorder=5)
    else: ax.text(x0 + 12, -138, f"overlap {c['overlap']:.2f}", va="bottom", ha="left", fontsize=7.8, color=MUTED, bbox=BOX, zorder=5)
    if zoom is not None:
        tip = real[:, 0].max(); x0 = tip - 60
        ax.plot([x0, x0 + 80, x0 + 80, x0, x0], [-40, -40, 40, 40, -40], color=MUTED, lw=0.6, zorder=4)
        zoom.set_xlim(x0, x0 + 80); zoom.set_ylim(-40, 40)


# --- one ahead, frames 8..11
fig = plt.figure(figsize=(6.5, 5.1)); gs = fig.add_gridspec(4, 2, width_ratios=[1600 / 300, 1.0], hspace=0.07, wspace=0.03)
for i, k in enumerate((8, 9, 10, 11)):
    panel(fig.add_subplot(gs[i, 0]), k - 1, 1, f"frame {k} from frames 1 to {k - 1}", zoom=fig.add_subplot(gs[i, 1]))
save(fig, "fig_forecast_one")
# --- three ahead from frame 7
fig = plt.figure(figsize=(6.5, 3.85)); gs = fig.add_gridspec(3, 2, width_ratios=[1600 / 300, 1.0], hspace=0.07, wspace=0.03)
for n in (1, 2, 3):
    panel(fig.add_subplot(gs[n - 1, 0]), 7, n, f"frame {7 + n}, {n} ahead of frame 7", zoom=fig.add_subplot(gs[n - 1, 1]))
save(fig, "fig_forecast_three_from7")
# --- three ahead from frames 6 and 8
fig = plt.figure(figsize=(6.5, 2.25)); gs = fig.add_gridspec(3, 2, hspace=0.08, wspace=0.03)
for col, K in enumerate((6, 8)):
    for n in (1, 2, 3):
        ax = fig.add_subplot(gs[n - 1, col]); panel(ax, K, n, f"frame {K + n}", note=False)
        if n == 1: ax.set_title(f"known: frames 1 to {K}", fontsize=9, pad=3)
save(fig, "fig_forecast_three_from68")
# --- accuracy against lead
fig, axes = plt.subplots(1, 3, figsize=(6.5, 2.2), gridspec_kw=dict(wspace=0.42))
for ax, key, lab in ((axes[0], "overlap", "overlap with the measured outline"), (axes[1], "edge_rms_um", r"edge distance, r.m.s. ($\mathrm{\mu m}$)"), (axes[2], "nose_um", r"absolute nose error ($\mathrm{\mu m}$)")):
    for n in (1, 2, 3):
        sel = [c for c in cases.values() if c["ahead"] == n]
        for j, c in enumerate(sorted(sel, key=lambda c: c["known"])):
            v = c["spline"][key]
            if v is None: continue
            ax.plot(n - 0.1 + 0.2 * j / max(len(sel) - 1, 1), abs(v), "o", ms=3.4, mfc="white", mec=(GREY if c["body_only"] else BLUE), mew=0.9)
        vals = [abs(c["spline"][key]) for c in sel if not c["body_only"]]
        ax.plot([n - 0.2, n + 0.2], [np.mean(vals)] * 2, color=INK, lw=1.6)
        ax.text(n + 0.24, np.mean(vals), f"{np.mean(vals):.2f}" if key == "overlap" else f"{np.mean(vals):.1f}", fontsize=7.5, va="center")
    ax.set_xticks([1, 2, 3]); ax.set_xlim(0.6, 3.75); ax.set_xlabel("frames ahead"); ax.set_ylabel(lab)
axes[0].set_ylim(0.88, 1.0); axes[1].set_ylim(0, 12); axes[2].set_ylim(0, 40)
save(fig, "fig_forecast_accuracy")

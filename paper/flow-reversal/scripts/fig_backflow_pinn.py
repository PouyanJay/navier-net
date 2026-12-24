"""Backflow in the reconstructed field: maps around the head, profiles across the widest section, and the section-mean speed against mass conservation."""
import json
import numpy as np
from style import *
from matplotlib.colors import TwoSlopeNorm

z = np.load(f"{EVID}/fields_ghost15_12k.npz"); C = json.load(open(f"{EVID}/backflow_criterion.json")); J = json.load(open(f"{EVID}/backflow.json"))
arc = np.load("./data/processed/Series-1-w300/outline.npz")
L, U = 300.0, 0.2; xs, ys = z["xs"] * L, z["ys"] * L; yc = float(z["y_center"]) * L; ylo, yhi = float(z["y_lo"]) * L, float(z["y_hi"]) * L
W, H, MLH = 300e-6, 150e-6, 1e-6 / 3600
rows = J["rows"]; fr = lambda k: int(round((k - 1) * 0.5 / 0.025))
FINE = [271.2, 145.6, 135.2, 114.6, 86.4, 74.8, 45.1, -19.3, -97.1, -213.3]
out = {}
fig = plt.figure(figsize=(6.5, 6.3)); gs = fig.add_gridspec(3, 2, height_ratios=[1, 1, 1.9], hspace=0.5, wspace=0.24, left=0.1, right=0.88, top=0.93, bottom=0.07)
UN = TwoSlopeNorm(vmin=-500, vcenter=0, vmax=400)
for i, k in enumerate((7, 8, 9, 10)):
    ax = fig.add_subplot(gs[i // 2, i % 2]); a = z[f"{k}/alpha"]
    u = z[f"{k}/u"] * U * 1e3; v = z[f"{k}/v"] * U * 1e3; u = np.where(a > 0.5, np.nan, u); v = np.where(a > 0.5, np.nan, v)
    im = ax.pcolormesh(xs, ys - yc, u, cmap=DIVERGING, norm=UN, shading="auto", rasterized=True)
    ax.contour(xs, (ys - yc)[3:-3], np.nan_to_num(u, nan=1.0)[3:-3], levels=[0], colors=[INK], linewidths=0.8)
    st = arc["stations"][k - 1] * L; ax.fill(st[:, 0], st[:, 1] - yc, color="white", lw=0, zorder=3); ax.plot(np.r_[st[:, 0], st[:1, 0]], np.r_[st[:, 1], st[:1, 1]] - yc, color=INK, lw=0.7, zorder=4)
    sx, sy = slice(None, None, 9), slice(4, None, 8)
    qv = ax.quiver(xs[sx], (ys - yc)[sy], u[sy, sx], v[sy, sx], color=INK, scale=9000, width=0.0035, headwidth=3.2, zorder=5)
    if i == 1: ax.quiverkey(qv, 0.80, 1.06, 300, "300 mm/s", labelpos="E", coordinates="axes", fontproperties=dict(size=7.5))
    nose = rows[fr(k)]["nose_um"]; ax.set_xlim(nose - 430, min(nose + 110, 1725)); ax.set_ylim(ylo - yc, yhi - yc); ax.set_aspect("equal")
    ax.text(0.02, 0.5, f"frame {k}", transform=ax.transAxes, fontsize=8.5, va="center", zorder=6); ax.set_yticks([-150, 0, 150]); ax.tick_params(labelsize=7)
    if i >= 2: ax.set_xlabel(r"$x$ ($\mathrm{\mu m}$)")
    if i % 2 == 0: ax.set_ylabel(r"$y-y_c$ ($\mathrm{\mu m}$)")
cax = fig.add_axes([0.905, 0.56, 0.014, 0.33]); cb = fig.colorbar(im, cax=cax); cb.set_label(r"$u$ (mm/s)"); cb.outline.set_linewidth(0.4)

ax = fig.add_subplot(gs[2, 0])
cols = plt.cm.viridis(np.linspace(0.92, 0.05, 10))
pinn, kin = [], []
for k in range(1, 11):
    r = rows[fr(k)]; j = int(np.argmin(np.abs(xs - r["head_x_um"]))); a = z[f"{k}/alpha"][:, j]; u = z[f"{k}/u"][:, j] * U * 1e3
    liq = (a < 0.5) & (ys >= ylo - 1e-6) & (ys <= yhi + 1e-6)
    hw = r["head_halfwidth_um"]; up = liq & (ys > yc)
    gap = 150.0 - hw
    mean_u = np.trapezoid(np.where(liq, u, 0.0), ys) / (2 * gap)
    q_in = 15.0 * float(z[f"{k}/inflow_factor"]); pred = (q_in - C["D_head"][fr(k)]) * MLH / (2 * gap * 1e-6 * H) * 1e3
    mean_u = FINE[k - 1]      # the field integrated on a fine line across the gap (evidence/review_checks/rev5a/run_gap.py); the 2.5 um grid is too coarse in frame 10
    pinn.append(mean_u); kin.append(pred); out[k] = dict(head_x=float(xs[j]), gap_um=gap, pinn_mean_mm_s=float(mean_u), conservation_mm_s=float(pred), q_in=q_in,
                                                          min_u=float(np.nanmin(np.where(liq, u, np.nan))), max_u=float(np.nanmax(np.where(liq, u, np.nan))))
    if k in (2, 4, 6, 7, 8, 9, 10):
        yy = (ys - yc)[up]; ax.plot(u[up], yy - hw, color=cols[k - 1], lw=1.3, label=f"{k}")
ax.axvline(0, color=INK, lw=0.6, ls=(0, (4, 2)))
ax.set_xlabel(r"$u$ in the gap beside the head (mm/s)"); ax.set_ylabel(r"distance from the bubble edge ($\mathrm{\mu m}$)"); ax.set_ylim(0, 34.5)
ax.legend(title="frame", ncol=2, fontsize=7.5, title_fontsize=8, loc="upper left", handlelength=1.2, columnspacing=0.8)
ax.text(0.98, 0.97, "side wall", transform=ax.transAxes, ha="right", va="top", fontsize=7.5, color=MUTED)
ax.set_title("(b) profiles across the gap", loc="left")
ax = fig.add_subplot(gs[2, 1])
lim = (-300, 330); ax.plot(lim, lim, color=MUTED, lw=0.7, ls=(0, (4, 2)))
ax.scatter(kin, pinn, s=22, c=[cols[k - 1] for k in range(1, 11)], edgecolor=INK, linewidth=0.5, zorder=3)
for k in (1, 7, 8, 9, 10): ax.annotate(str(k), (kin[k - 1], pinn[k - 1]), textcoords="offset points", xytext=(5, -8), fontsize=7.5)
ax.axhline(0, color=INK, lw=0.5); ax.axvline(0, color=INK, lw=0.5)
ax.set_xlim(lim); ax.set_ylim(lim); ax.set_aspect("equal")
ax.set_xlabel("from the traced outlines and the inflow (mm/s)"); ax.set_ylabel("reconstructed field (mm/s)")
ax.set_title("(c) section-mean speed in the gap", loc="left")
fig.text(0.1, 0.955, "(a) axial velocity around the head (colour) and velocity vectors; black contour: $u=0$", fontsize=9.5)
save(fig, "fig_backflow_pinn")
json.dump(out, open(f"{EVID}/backflow_pinn.json", "w"), indent=1)
for k, r in out.items(): print(k, {a: round(b, 1) for a, b in r.items()})

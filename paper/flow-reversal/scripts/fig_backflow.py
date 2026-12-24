"""Backflow figures from the outlines alone: the x-t map of the liquid's section-mean speed and the threshold graph."""
import json
import numpy as np
from style import *
from matplotlib.colors import TwoSlopeNorm

z = np.load(f"{EVID}/backflow.npz"); J = json.load(open(f"{EVID}/backflow.json")); C = json.load(open(f"{EVID}/backflow_criterion.json"))
t, XG, D, HW = z["times"], z["XG"], -z["QL_minus_Qin"], z["HW"]
W, H = 300e-6, 150e-6; MLH = 1e-6 / 3600.0
rows = J["rows"]; nose = np.array([r["nose_um"] for r in rows]); root = np.array([r["root_um"] for r in rows]); head = np.array([r["head_x_um"] for r in rows])

# ---- map
Q = 15.0
gapA = 2 * (W / 2 - HW * 1e-6) * H
U = (Q - D) * MLH / gapA * 1e3
fig = plt.figure(figsize=(6.3, 3.2)); ax = fig.add_axes([0.09, 0.14, 0.70, 0.82]); cax = fig.add_axes([0.89, 0.14, 0.022, 0.82])
norm = TwoSlopeNorm(vmin=-250, vcenter=0, vmax=300)
im = ax.pcolormesh(XG, t, U, cmap=DIVERGING, norm=norm, shading="auto", rasterized=True)
ax.contour(XG, t, U, levels=[0], colors=[INK], linewidths=1.3)
ax.plot(nose, t, color=INK, lw=1.0, ls=(0, (4, 2))); ax.plot(root, t, color=INK, lw=1.0, ls=(0, (4, 2))); ax.plot(head, t, color=INK, lw=0.8, ls=(0, (1, 2)))
ax.text(nose[60] + 18, t[60], "nose", fontsize=8, va="center"); ax.text(root[100] + 16, t[100], "root", fontsize=8, va="center", ha="left")
ax.text(head[44] - 14, t[44], "widest section", fontsize=8, va="center", ha="right")
ax.annotate("liquid moves backward\ninside this contour", xy=(1400, 4.1), xytext=(800, 4.0), fontsize=8.5, ha="center", va="center",
            arrowprops=dict(arrowstyle="-", color=INK, lw=0.7))
ax.set_xlim(200, 1740); ax.set_ylim(0, 4.5); ax.set_xlabel(r"position along the channel, $x$ ($\mathrm{\mu m}$)"); ax.set_ylabel(r"time after frame 1, $t$ (ms)")
ax2 = ax.twinx(); ax2.set_ylim(0, 4.5); ax2.set_yticks([0.5 * (k - 1) for k in range(1, 11)]); ax2.set_yticklabels([str(k) for k in range(1, 11)]); ax2.set_ylabel("frame")
ax2.spines["right"].set_visible(True)
cb = fig.colorbar(im, cax=cax); cb.set_label(r"section-mean liquid speed $\bar u_l$ (mm/s)"); cb.outline.set_linewidth(0.5)
save(fig, "fig_backflow_map")

# ---- threshold graph
tt = np.array(C["t_ms"]); Dmax = np.array(C["D_max"]); pg = np.array(C["part_growth"]); pt = np.array(C["part_thin"])
fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.75), gridspec_kw=dict(wspace=0.42, width_ratios=[1.25, 1, 1]))
ax = axes[0]
ax.fill_between(tt, 0, Dmax, color="#f6d9c6", lw=0); ax.fill_between(tt, Dmax, 30, color="#dbe7f5", lw=0)
ax.plot(tt, Dmax, color=INK, lw=1.6)
pairs = J["pairs"][:9]
ax.plot([p["t_ms"] for p in pairs], [p["max_drain_mL_h"] for p in pairs], "o", ms=3.6, mfc="white", mec=INK, mew=0.9, zorder=5)
ax.axhspan(14, 16, color=PURPLE, alpha=0.16, lw=0); ax.plot([0, 4.5], [20, 20], color=PURPLE, lw=0.8, ls=(0, (3, 2)))
for q in (5, 10):
    ax.plot([0, 4.5], [q, q], color=MUTED, lw=0.6, ls=(0, (1, 2)))
for q, lab in ((20, "20"), (10, "10")):
    to = C["onset_ms"][str(q)]
    ax.plot([to], [q], "o", ms=4.2, color=RED, zorder=6)
INF = json.load(open("./studies/drain-loss/ghost15/step12000/inflow.json"))
ti = np.linspace(0, 5.0, 200); qi = np.array(INF["window_mL_h"]); ax.plot(ti[ti <= 4.5], qi[ti <= 4.5], color=PURPLE, lw=1.5)
dq = np.interp(tt, ti, qi) - Dmax; i0 = np.where((dq[:-1] > 0) & (dq[1:] <= 0))[0][0]; t_on = tt[i0] + dq[i0] * (tt[i0 + 1] - tt[i0]) / (dq[i0] - dq[i0 + 1])
print("onset with the learned inflow (ms):", t_on, "inflow there", np.interp(t_on, ti, qi)); ax.plot([t_on], [np.interp(t_on, ti, qi)], "o", ms=4.2, color=RED, zorder=7)
json.dump({"onset_learned_ms": float(t_on), "inflow_at_onset": float(np.interp(t_on, ti, qi))}, open(f"{EVID}/backflow_onset_learned.json", "w"))
ax.text(0.12, 29.3, "no backflow", fontsize=7.8, va="top", color="#1d4f8c")
ax.text(4.42, 1.2, "backflow beside the head", fontsize=7.8, va="bottom", ha="right", color="#8c3209")
ax.text(0.1, 16.9, "inflow of the reconstruction\n(band 14 to 16)", fontsize=7.2, color=PURPLE, va="bottom", linespacing=0.95); ax.text(0.1, 20.4, "upper end of the range: 20", fontsize=7.2, color=PURPLE, va="bottom")
ax.set_xlim(0, 4.5); ax.set_ylim(0, 30); ax.set_xlabel(r"time after frame 1 (ms)"); ax.set_ylabel(r"inlet flow rate $Q_\mathrm{in}$ (mL/h)")
ax.set_title(r"(a) critical inflow $Q_c$", loc="left")
ax = axes[1]
ax.stackplot(tt, pg, pt, colors=[BLUE, ORANGE], linewidth=0, alpha=0.9)
ax.plot(tt, np.array(C["D_head"]), color=INK, lw=1.3); ax.text(1.0, 12.3, r"$Q_c$", fontsize=8, color=INK)
ax.text(2.3, 2.3, "head wider\nthan the body", fontsize=7.5, color="white", ha="center", va="center")
ax.text(3.45, 8.6, "thinning\nof the body", fontsize=7.5, color="white", ha="center", va="center")
ax.set_xlim(0, 4.5); ax.set_ylim(0, 25); ax.set_xlabel("time after frame 1 (ms)"); ax.set_ylabel(r"$Q_c$ (mL/h)")
ax.set_title("(b) its two parts", loc="left")
ax = axes[2]
Un = np.array(C["Un"]); beta = np.array(C["beta"]); Vd = np.array(C["Vdot"]); RHO = 13.39 / 1601.6
for q, col in ((14, "#a487d3"), (15, PURPLE), (16, "#432368"), (20, MUTED)):
    lam = (np.array(C["D_head"]) + Vd) / (q + Vd)
    ax.plot(tt, lam, color=col, lw=1.3); ax.text(4.58, lam[-1] + (0.035 if q == 14 else -0.035 if q == 16 else 0), f"{q}", fontsize=7.5, color=col, va="center")
ax.axhline(1.0, color=INK, lw=0.8, ls=(0, (4, 2)))
ax.text(0.1, 1.02, r"$\Lambda=1$", fontsize=8, va="bottom")
ax.text(4.45, 0.46, r"labels: $Q_\mathrm{in}$ in mL/h", fontsize=7.5, va="bottom", ha="right", color=MUTED)
ax.set_xlim(0, 4.5); ax.set_ylim(0.4, 1.6); ax.set_xlabel("time after frame 1 (ms)"); ax.set_ylabel(r"backflow number $\Lambda$")
ax.set_title(r"(c) backflow number", loc="left")
save(fig, "fig_backflow_threshold")

"""Verification of the field equations: maps of the momentum residual and of the size of its terms, the momentum budget per frame, and relative residuals."""
import json
import numpy as np
from style import *
from matplotlib.colors import LogNorm

z = np.load(f"{EVID}/momentum_ghost15_12k.npz")
arc = np.load("./data/processed/Series-1-w300/outline.npz")
L = 300.0; G = 64.064 / 0.3     # Pa/mm per dimensionless unit of pressure gradient
xs, ys = z["xs"] * L, z["ys"] * L
rms = lambda a: float(np.sqrt((a ** 2).mean()))


def budget(k):
    c = lambda n: z[f"{k}/{n}"].astype(float)
    liq = c("liq") > 0.5
    ix, iy = c("tx") + c("cx"), c("ty") + c("cy")
    rx = c("px") + c("fx") + c("vx") + ix; ry = c("py") + c("fy") + c("vy") + iy
    res = np.hypot(rx, ry)
    s4 = np.hypot(abs(c("px")) + abs(c("fx")) + abs(c("vx")) + abs(ix), abs(c("py")) + abs(c("fy")) + abs(c("vy")) + abs(iy))
    parts = dict(pressure=np.hypot(c("px"), c("py")), friction=np.hypot(c("fx"), c("fy")), viscous=np.hypot(c("vx"), c("vy")), inertia=np.hypot(ix, iy))
    el = c("e_liq"); et = [c("e_t") + c("e_adv"), c("e_dif"), c("e_heat")]      # unsteady and advective term combined, as for the momentum equation
    eres = el * sum(et); esc = el * sum(abs(t) for t in et); eliq = el > 0.5
    return liq, res, s4, parts, eres, esc, eliq


FR = (2, 6, 8, 10)
fig = plt.figure(figsize=(6.5, 5.55)); gs = fig.add_gridspec(6, 2, height_ratios=[1, 1, 1, 1, 0.16, 4.3], hspace=0.16, wspace=0.05, left=0.08, right=0.985, top=0.955, bottom=0.085)
norm = LogNorm(3, 3000)
for i, k in enumerate(FR):
    liq, res, s4, parts, *_ = budget(k); st = arc["stations"][k - 1] * L
    for c_, (field, title) in enumerate(((s4, "size of the terms (Pa/mm)"), (res, "residual (Pa/mm)"))):
        ax = fig.add_subplot(gs[i, c_]); f = np.where(liq, field * G, np.nan)
        im = ax.pcolormesh(xs, ys, f, cmap=SEQ_PURPLE, norm=norm, shading="auto", rasterized=True)
        ax.fill(st[:, 0], st[:, 1], color="white", lw=0, zorder=3); ax.plot(np.r_[st[:, 0], st[:1, 0]], np.r_[st[:, 1], st[:1, 1]], color=INK, lw=0.6, zorder=4)
        ax.set_xlim(0, 1725); ax.set_ylim(ys[0], ys[-1]); ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
        for s_ in ax.spines.values(): s_.set_visible(True); s_.set_color(MUTED); s_.set_linewidth(0.5)
        if i == 0: ax.set_title(("(a) " if c_ == 0 else "(b) ") + title, fontsize=9, loc="left", pad=3)
        if c_ == 0: ax.set_ylabel(f"frame {k}", fontsize=8.5)
cax = fig.add_subplot(gs[4, :]); box = cax.get_position(); cax.set_position([box.x0 + 0.2, box.y0 - 0.004, box.width - 0.4, box.height * 0.75])
cb = fig.colorbar(im, cax=cax, orientation="horizontal"); cb.outline.set_linewidth(0.4); cb.ax.tick_params(labelsize=7.5, length=2); cax.text(1.02, 0.5, "Pa/mm", transform=cax.transAxes, fontsize=8, va="center")
sub = gs[5, :].subgridspec(2, 2, height_ratios=[0.22, 1], wspace=0.3, hspace=0.0)
fr = np.arange(1, 11); out = {}
for k in fr:
    liq, res, s4, parts, eres, esc, eliq = budget(k)
    out[int(k)] = dict(residual=rms(res[liq]) * G, **{n: rms(v[liq]) * G for n, v in parts.items()}, rel_rms=rms(res[liq]) / rms(s4[liq]), rel_median=float(np.median(res[liq] / s4[liq])),
                       energy_rel_rms=rms(eres[eliq]) / rms(esc[eliq]), energy_rel_median=float(np.median(np.abs(eres[eliq]) / np.maximum(esc[eliq], 1e-12))))
ax = fig.add_subplot(sub[1, 0])
for n, col, lab in (("pressure", BLUE, "pressure gradient"), ("inertia", ORANGE, "inertia"), ("viscous", PURPLE, "in-plane viscous"), ("friction", GREEN, "wall friction"), ("residual", INK, "residual")):
    ax.semilogy(fr, [out[int(k)][n] for k in fr], "-o", ms=3, color=col, lw=1.7 if n == "residual" else 1.0, label=lab)
ax.set_xticks(fr); ax.set_xlabel("frame"); ax.set_ylabel("r.m.s. over the liquid (Pa/mm)"); ax.set_ylim(20, 2500); ax.set_title("(c) momentum budget", loc="left"); ax.legend(fontsize=7.3, loc="upper left", handlelength=1.5, ncol=2, columnspacing=0.8)
ax = fig.add_subplot(sub[1, 1])
ax.plot(fr, [out[int(k)]["rel_rms"] for k in fr], "-o", ms=3, color=INK, lw=1.5, label="momentum"); ax.plot(fr, [out[int(k)]["rel_median"] for k in fr], "--o", ms=3, color=INK, lw=0.9, mfc="white", label="momentum, median over points")
ax.plot(fr, [out[int(k)]["energy_rel_rms"] for k in fr], "-o", ms=3, color=ORANGE, lw=1.5, label="energy")
ax.set_xticks(fr); ax.set_xlabel("frame"); ax.set_ylim(0, 0.75); ax.set_ylabel("residual / size of the terms"); ax.set_title("(d) relative residuals", loc="left"); ax.legend(fontsize=7.3, loc="upper right", handlelength=1.8)
save(fig, "fig_residuals")
json.dump(out, open(f"{EVID}/residual_stats.json", "w"), indent=1)
for k in fr: print(k, {a: round(b, 3) for a, b in out[int(k)].items()})

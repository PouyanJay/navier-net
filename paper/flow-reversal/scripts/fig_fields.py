"""The four-column figure: liquid pressure, liquid velocity, liquid temperature and vapour source, frames 1 to 10 (ghost15, step 12,000)."""
import numpy as np
from style import *
from matplotlib.colors import TwoSlopeNorm, Normalize

z = np.load(f"{EVID}/fields_ghost15_12k.npz")
L, U, P = 300.0, 0.2, 1601.6 * 0.2 ** 2          # um, m/s, Pa
RATE = U / (L * 1e-6)                            # 1/s, scale of the vapour source
xs, ys = z["xs"] * L, z["ys"] * L
ylo, yhi = float(z["y_lo"]) * L, float(z["y_hi"]) * L
ARC = np.load("./data/processed/Series-1-w300/outline.npz")


def outline(k):
    st = ARC["stations"][k - 1] * L          # 640 ordered stations of the traced outline, frame k
    return st[:, 0], st[:, 1]


def liquid(k, name):
    a = z[f"{k}/alpha"]; f = z[f"{k}/{name}"].astype(float).copy(); f[a > 0.5] = np.nan
    return f


PN = Normalize(-240, -60); UN = TwoSlopeNorm(vmin=-300, vcenter=0, vmax=420); TN = Normalize(0, 1.4); SN = Normalize(0, 380)
print("source max (1/s):", max(float(z[f"{k}/s"].max()) * RATE for k in range(1, 11)))

fig = plt.figure(figsize=(9.7, 5.9))
gs = fig.add_gridspec(12, 4, height_ratios=[1] * 10 + [0.42, 0.16], hspace=0.09, wspace=0.035, left=0.045, right=0.995, top=0.955, bottom=0.035)
titles = [r"liquid pressure $p_l-p_v$ (Pa)", r"liquid velocity $u$ (mm/s) and streamlines", r"liquid superheat $T-T_\mathrm{sat}$ (K)", r"vapour source $S$ (s$^{-1}$)"]
ims = [None] * 4
for k in range(1, 11):
    ox, oy = outline(k)
    for c in range(4):
        ax = fig.add_subplot(gs[k - 1, c])
        if c == 0:
            ims[0] = ax.pcolormesh(xs, ys, liquid(k, "p_liq") * P - float(z[f"{k}/p_vap"]) * P, cmap=SEQ_BLUE.reversed(), norm=PN, shading="auto", rasterized=True)
        elif c == 1:
            u = liquid(k, "u") * U * 1e3; v = liquid(k, "v") * U * 1e3
            ims[1] = ax.pcolormesh(xs, ys, u, cmap=DIVERGING, norm=UN, shading="auto", rasterized=True)
            ax.streamplot(xs, ys, np.nan_to_num(u), np.nan_to_num(v) * (~np.isnan(u)), density=(2.2, 0.55), color=INK, linewidth=0.3, arrowsize=0.35, broken_streamlines=True)
        elif c == 2:
            ims[2] = ax.pcolormesh(xs, ys, liquid(k, "T"), cmap=SEQ_WARM, norm=TN, shading="auto", rasterized=True)
        else:
            ims[3] = ax.pcolormesh(xs, ys, z[f"{k}/s"].astype(float) * RATE, cmap=SEQ_PURPLE, norm=SN, shading="auto", rasterized=True)
            for xe in (233.0, 600.0): ax.plot([xe, xe], [ylo, yhi], color=MUTED, lw=0.4, ls=(0, (2, 2)), zorder=2)
        if c < 3: ax.fill(ox, oy, color="white", lw=0, zorder=3)
        ax.plot(np.r_[ox, ox[:1]], np.r_[oy, oy[:1]], color=INK, lw=0.6, zorder=4)
        ax.set_xlim(0, 1725); ax.set_ylim(ylo, yhi); ax.set_aspect("equal"); ax.set_yticks([])
        if k == 10:
            ax.set_xticks([0, 500, 1000, 1500]); ax.tick_params(axis="x", labelsize=6.5, length=2, pad=1.5)
            if c == 0: ax.set_xlabel(r"$x$ ($\mathrm{\mu m}$)", fontsize=7, labelpad=0.5, loc="right")
        else: ax.set_xticks([])
        for s in ax.spines.values(): s.set_visible(True); s.set_color(MUTED); s.set_linewidth(0.5)
        if k == 1: ax.set_title(titles[c], fontsize=9, pad=4)
        if c == 0: ax.set_ylabel(f"{k}", rotation=0, labelpad=7, va="center", fontsize=9)
fig.text(0.008, 0.54, "frame", rotation=90, va="center", fontsize=9)
for c in range(4):
    cax = fig.add_subplot(gs[11, c]); box = cax.get_position(); cax.set_position([box.x0 + 0.03, box.y0, box.width - 0.06, box.height])
    cb = fig.colorbar(ims[c], cax=cax, orientation="horizontal"); cb.outline.set_linewidth(0.4); cb.ax.tick_params(labelsize=7.5, length=2)
save(fig, "fig_fields_all")

"""Figures of the control-volume model of the backflow (data: evidence/cv_model.json, made by cv_model.py).

fig_a_cvmodel     article: sketches of the three terms, the terms in time, the shape numbers, the shoulder speed
fig_cv_notation   supplement: control volume, area profile and cross-sections, with the symbols of the model
fig_cv_results    supplement: necking at fixed sections, sensitivity to the cross-section, reconstruction, speeds
fig_cv_limit      supplement: shape number against shape factor, and the steady-shape onset length
"""
import json

import numpy as np
from matplotlib.patches import FancyArrowPatch, Rectangle

from style import *

C = json.load(open(f"{EVID}/cv_model.json"))
T = np.array(C["times"])
FULL = C["series"]["full"]
FR = {int(k): v for k, v in C["frames"].items()}
KS = np.arange(1, 11)
TK = 0.5 * (KS - 1)
LOST, GAINED, VAPOUR = "#f0b46a", "#7fb89a", "#d9e0ea"
col = lambda key, rows=FULL: np.array([r[key] for r in rows])


def bubble(x_s, h1, h2, power=1.0, n=400):
    """Half-width of a schematic bubble: round root cap, body from h1 to h2 over the length x_s, round head."""
    x = np.linspace(0.0, x_s + h2, n)
    h = np.zeros_like(x)
    cap = x < h1
    h[cap] = np.sqrt(np.clip(h1 ** 2 - (x[cap] - h1) ** 2, 0, None))
    body = (x >= h1) & (x <= x_s)
    h[body] = h1 + (h2 - h1) * ((x[body] - h1) / (x_s - h1)) ** power
    head = x > x_s
    h[head] = np.sqrt(np.clip(h2 ** 2 - (x[head] - x_s) ** 2, 0, None))
    return x, h


def arrow(ax, a, b, color, lw=1.0, scale=7):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=scale, color=color, lw=lw, shrinkA=0, shrinkB=0, zorder=6))


def sketch(ax, before, now, section, kind, title, formula, american=True):
    """One term of the transfer rate: the bubble a moment earlier (dashed) and now (solid), and the volume exchanged upstream of the section."""
    xb, hb = bubble(**before)
    xn, hn = bubble(**now)
    x = np.linspace(0.0, section, 300)
    b, n = np.interp(x, xb, hb, right=0.0), np.interp(x, xn, hn, right=0.0)
    ax.fill_between(xn, -hn, hn, color=VAPOUR, lw=0, zorder=1)
    colour = LOST if kind == "lost" else GAINED
    for sign in (1, -1):
        ax.fill_between(x, sign * np.minimum(b, n), sign * np.maximum(b, n), color=colour, lw=0, zorder=2)
        ax.plot(xb, sign * hb, color=MUTED, lw=0.7, ls=(0, (3, 2)), zorder=3)
        ax.plot(xn, sign * hn, color=BLUE, lw=1.0, zorder=4)
        ax.plot([-0.45, 4.1], [sign, sign], color=INK, lw=1.0)
        y = sign * 0.89
        if kind == "lost":
            arrow(ax, (section + 0.18, y), (section - 0.3, y), RED)
        else:
            arrow(ax, (section - 0.18, y), (section + 0.3, y), BLUE)
    ax.plot([section, section], [-1.0, 1.0], color=RED, lw=0.8, ls=(0, (4, 2)), zorder=5)
    arrow(ax, (-0.42, 0.0), (-0.08, 0.0), BLUE)
    ax.text(-0.44, 0.2, r"$Q_\mathrm{in}$", fontsize=7.5, color=BLUE, ha="left", va="bottom")
    ax.set_xlim(-0.48, 4.1); ax.set_ylim(-1.05, 1.05); ax.set_aspect("equal"); ax.axis("off")
    ax.set_title(f"{title}:  {formula}", fontsize=8.5, pad=3)


def sketches(axes):
    sketch(axes[0], dict(x_s=2.25, h1=0.26, h2=0.78), dict(x_s=3.25, h1=0.26, h2=0.78), 2.25, "lost", "taper", r"$(1-I)\,\Delta A\,\dot x_s$")
    sketch(axes[1], dict(x_s=3.25, h1=0.26, h2=0.78), dict(x_s=3.25, h1=0.26, h2=0.78, power=3.2), 3.25, "lost", "necking", r"$-x_s\,\Delta A\,\dot I$")
    sketch(axes[2], dict(x_s=3.25, h1=0.26, h2=0.52), dict(x_s=3.25, h1=0.26, h2=0.78), 3.25, "gained", "head widening", r"$-x_s\,I\,\dot A_2$")


def terms_panel(ax, legend=True):
    ax.axhspan(14, 20, color=PURPLE, alpha=0.13, lw=0)
    ax.text(0.08, 17, "inflow of the experiment", fontsize=6.6, color=PURPLE, va="center")
    ax.plot(T, col("demand_direct"), color=INK, lw=1.6, label=r"$Q_c$, all terms")
    ax.plot(T, col("taper"), color=BLUE, lw=1.2, label="taper")
    ax.plot(T, col("necking"), color=ORANGE, lw=1.2, label="necking")
    ax.plot(T, col("head_widening"), color=GREEN, lw=1.0, label="head widening")
    ax.plot(T, col("root"), color=GREY, lw=0.9, label="root term")
    ax.plot(T, col("shape_number") * col("growth"), color=INK, lw=0.9, ls=(0, (4, 2)), label=r"steady shape, $\Pi\dot V$")
    for q in ("14", "20"):                                        # onset of backflow at the two ends of the inflow range
        ax.plot(C["onsets"]["full"][q], float(q), "o", color=RED, ms=3.2, zorder=7)
    ax.axhline(0, color=RULE, lw=0.6, zorder=0)
    ax.set_xlim(0, 4.5); ax.set_ylim(-2.5, 36); ax.set_yticks([0, 10, 20]); ax.set_xlabel(r"$t$ (ms)", labelpad=1); ax.set_ylabel("transfer rate (mL/h)", labelpad=2)
    if legend:
        ax.legend(fontsize=6.3, loc="upper left", ncol=2, handlelength=1.3, labelspacing=0.2, columnspacing=0.7, handletextpad=0.4, borderaxespad=0.1)


def speed_panel(ax):
    ax.plot(T, col("shoulder_speed"), color=INK, lw=1.5, label="shoulder, measured")
    ax.plot(T, col("steady_shape_speed"), color=ORANGE, lw=1.2, ls=(0, (4, 2)), label=r"steady shape, $\dot V/(A_1+I\,\Delta A)$")
    ax.set_xlim(0, 4.5); ax.set_ylim(0, 260); ax.set_xlabel(r"$t$ (ms)", labelpad=1); ax.set_ylabel("speed (mm/s)", labelpad=2)
    ax.legend(fontsize=6.6, loc="lower left", handlelength=1.6, borderaxespad=0.2)


def recon_panel(ax, fontsize):
    """Mean liquid velocity through the shoulder section: the model (from the outlines) against the reconstruction (from its field)."""
    P = {int(k): v for k, v in C["pinn"].items()}
    ax.axhline(0, color=RULE, lw=0.6, zorder=0)
    ax.plot(TK, [P[k]["u_model"] for k in KS], "-", color=INK, lw=1.4, label="model, from the outlines")
    ax.plot(TK, [P[k]["u_field"] for k in KS], "o", color=ORANGE, ms=3.4, label="reconstructed field")
    ax.set_xlim(-0.15, 4.65); ax.set_ylim(-260, 320); ax.set_xlabel(r"$t$ (ms)", labelpad=1); ax.set_ylabel(r"mean liquid velocity (mm/s)", labelpad=1)
    ax.legend(fontsize=fontsize, loc="upper right", handlelength=1.5, borderaxespad=0.2)


# ---- article figure
fig = plt.figure(figsize=(6.5, 3.25))
top = fig.add_gridspec(1, 3, wspace=0.04, left=0.01, right=0.99, top=0.93, bottom=0.66)
bottom = fig.add_gridspec(1, 3, wspace=0.42, left=0.075, right=0.995, top=0.55, bottom=0.115)
axes = [fig.add_subplot(top[0, i]) for i in range(3)]
sketches(axes)
fig.text(0.012, 0.975, "(a)", fontsize=8.5, va="center")
ax = fig.add_subplot(bottom[0, 0]); terms_panel(ax); ax.set_title("(b) critical inflow $Q_c$ and its terms", loc="left", fontsize=8.5, pad=3)
ax = fig.add_subplot(bottom[0, 1]); recon_panel(ax, 6.6); ax.set_title("(c) model and reconstruction", loc="left", fontsize=8.5, pad=3)
ax = fig.add_subplot(bottom[0, 2]); speed_panel(ax); ax.set_title("(d) speed of the shoulder", loc="left", fontsize=8.5, pad=3)
save(fig, "fig_a_cvmodel")

# ---- supplement: notation
fig = plt.figure(figsize=(6.5, 4.55))
ax = fig.add_axes([0.02, 0.5, 0.96, 0.47])
x, h = bubble(x_s=5.0, h1=0.28, h2=0.78, power=2.2)
x = x + 1.0
half = 1.0
ax.add_patch(Rectangle((-0.6, -half), 9.2, 2 * half, color="#e3edf8", lw=0))
ax.add_patch(Rectangle((0.3, -half), 4.2, 2 * half, color="#bcd4ee", lw=0))
keep = x <= 4.5
ax.fill_between(x, -h, h, color="#fbe2c2", lw=0, zorder=2)
ax.fill_between(x[keep], -h[keep], h[keep], color="#f5bd80", lw=0, zorder=2)
ax.plot(x, h, color=INK, lw=1.0, zorder=3); ax.plot(x, -h, color=INK, lw=1.0, zorder=3)
for sign in (1, -1):
    ax.plot([-0.6, 8.6], [sign * half, sign * half], color=INK, lw=1.4)
for xf, label in ((0.3, r"fixed face, $\xi=\xi_0$"), (4.5, r"moving face, $\xi=\xi_c(t)$")):
    ax.plot([xf, xf], [-half, half + 0.12], color=RED, lw=1.1, ls=(0, (4, 2)), zorder=5)
    ax.text(xf if xf < 1 else xf - 0.06, half + 0.17, label, color=RED, fontsize=8, ha="center" if xf < 1 else "right", va="bottom")
arrow(ax, (4.5, half + 0.07), (5.0, half + 0.07), RED); ax.text(5.08, half + 0.11, r"$\mathrm{d}\xi_c/\mathrm{d}t$", color=RED, fontsize=7.5, va="center")
arrow(ax, (-0.55, 0.0), (0.0, 0.0), BLUE, lw=1.3, scale=9); ax.text(-0.55, 0.12, r"$Q_\mathrm{in}$", color=BLUE, fontsize=9, va="bottom")
arrow(ax, (8.0, 0.0), (8.55, 0.0), BLUE, lw=1.3, scale=9); ax.text(8.0, 0.12, r"$Q_\mathrm{out}$", color=BLUE, fontsize=9, va="bottom")
hf = float(np.interp(4.5, x, h))
for sign in (1, -1):
    y = sign * 0.5 * (hf + half)
    arrow(ax, (4.3, y), (4.85, y), BLUE, lw=1.1, scale=8)
ax.text(4.9, 0.5 * (hf + half), r"$Q_l$", color=BLUE, fontsize=9, va="center")
arrow(ax, (4.3, 0.0), (4.85, 0.0), ORANGE, lw=1.1, scale=8); ax.text(4.9, 0.0, r"$Q_v$", color=ORANGE, fontsize=9, va="center")
ax.text(2.9, 0.0, r"$V_v=V_\mathrm{up}(\xi_c,t)$", fontsize=8, ha="center", va="center", color="#8a4a12")
ax.text(1.55, 0.72, r"$V_l$ (liquid)", fontsize=8, ha="center", va="center", color=BLUE)
ax.text(6.35, 0.0, r"$V_\mathrm{head}$", fontsize=8, ha="center", va="center", color="#8a4a12")
ax.text(2.4, half + 0.42, r"control volume, $WH\,(\xi_c-\xi_0)$", fontsize=8, ha="center", color=BLUE)
for xa, label in ((1.42, r"$w_1$"), (6.0, r"$w_2$")):
    ha_ = float(np.interp(xa, x, h))
    ax.annotate("", xy=(xa, ha_), xytext=(xa, -ha_), arrowprops=dict(arrowstyle="<->", color=INK, lw=0.7, shrinkA=0, shrinkB=0))
    ax.text(xa + 0.07, -0.02 if xa < 2 else -0.3, label, fontsize=8, va="center")
ax.annotate("", xy=(8.3, half), xytext=(8.3, -half), arrowprops=dict(arrowstyle="<->", color=INK, lw=0.7, shrinkA=0, shrinkB=0)); ax.text(8.37, -0.45, r"$W$", fontsize=8.5)
for label, xy, xt in (("root (cavity)", (1.02, -0.1), (1.35, -0.78)), ("shoulder", (6.0, 0.78), (5.6, half + 0.42)), ("nose", (6.78, 0.0), (7.25, 0.62))):
    ax.annotate(label, xy=xy, xytext=xt, fontsize=8, ha="center", arrowprops=dict(arrowstyle="-", color=INK, lw=0.5, shrinkA=1, shrinkB=1))
ax.text(3.6, 0.52, "body", fontsize=8, ha="center"); ax.text(6.35, 0.42, "head", fontsize=8, ha="center")
for y, x0, x1, label in ((-half - 0.28, 1.0, 6.0, r"$x_s$ (root to shoulder; $\hat\xi=\xi/x_s$ runs from 0 to 1)"), (-half - 0.62, 1.0, 6.78, r"$\ell$ (root to nose)")):
    ax.annotate("", xy=(x1, y), xytext=(x0, y), arrowprops=dict(arrowstyle="<->", color=INK, lw=0.7, shrinkA=0, shrinkB=0))
    ax.text(0.5 * (x0 + x1), y + 0.05, label, fontsize=8, ha="center", va="bottom")
for xv in (1.0, 6.0, 6.78):
    ax.plot([xv, xv], [-half - 0.66, -half], color=MUTED, lw=0.5, ls=":")
arrow(ax, (7.5, -half - 0.62), (8.5, -half - 0.62), INK); ax.text(8.55, -half - 0.62, r"$\xi$", fontsize=9, va="center")
ax.text(-0.6, half + 0.62, "(a) top view (the view of the images)", fontsize=8.8, fontweight="bold", va="bottom")
ax.set_xlim(-0.7, 8.9); ax.set_ylim(-half - 0.8, half + 0.9); ax.set_aspect("equal"); ax.axis("off")

# (b) cross-sections
ax = fig.add_axes([0.02, 0.03, 0.5, 0.38]); ax.axis("off"); ax.set_xlim(0, 10); ax.set_ylim(-1.4, 4.6); ax.set_aspect("equal")
ax.text(0, 4.3, r"(b) cross-section at the face $\xi=\xi_c$", fontsize=8.8, fontweight="bold", va="bottom")
for x0, kind, label in ((0.4, "full", "full depth\n$A_v=wH$"), (5.4, "film", "with wall films,\nround or flattened section")):
    ax.add_patch(Rectangle((x0, 0), 4, 2, fc="#e3edf8", ec=INK, lw=0.9))
    if kind == "full":
        ax.add_patch(Rectangle((x0 + 0.8, 0), 2.4, 2, fc="#f5bd80", ec=INK, lw=0.9))
    else:
        from matplotlib.patches import FancyBboxPatch
        ax.add_patch(FancyBboxPatch((x0 + 0.8 + 0.85, 0.12 + 0.85), 2.4 - 1.7, 1.76 - 1.7, boxstyle="round,pad=0.85,rounding_size=0.85", fc="#f5bd80", ec=INK, lw=0.9))
        ax.annotate("", xy=(x0 + 4.3, 1.96), xytext=(x0 + 3.0, 1.94), arrowprops=dict(arrowstyle="-", color=INK, lw=0.5))
        ax.text(x0 + 4.38, 1.96, r"$\delta$", fontsize=8.5, va="center")
        ax.annotate("", xy=(x0 + 4.3, 1.8), xytext=(x0 + 4.3, 0.12), arrowprops=dict(arrowstyle="<->", color=INK, lw=0.6, shrinkA=0, shrinkB=0)); ax.text(x0 + 4.38, 0.9, r"$h$", fontsize=8.5, va="center")
    ax.plot([x0, x0 + 4], [0, 0], color=RED, lw=2.0)
    ax.text(x0 + 2, 1.3, "vapour, $A_v$", fontsize=8, ha="center", va="center", color="#8a4a12")
    ax.text(x0 + 0.4, 1.0, r"$A_l$", fontsize=8, ha="center", va="center", color=BLUE)
    ax.annotate("", xy=(x0 + 3.2, 0.42), xytext=(x0 + 0.8, 0.42), arrowprops=dict(arrowstyle="<->", color=INK, lw=0.6, shrinkA=0, shrinkB=0)); ax.text(x0 + 2, 0.47, r"$w$", fontsize=8, ha="center", va="bottom")
    ax.annotate("", xy=(x0 + 4, -0.42), xytext=(x0, -0.42), arrowprops=dict(arrowstyle="<->", color=INK, lw=0.6, shrinkA=0, shrinkB=0)); ax.text(x0 + 2, -0.5, r"$W$", fontsize=8, ha="center", va="top")
    ax.text(x0 + 2, 2.35, label, fontsize=8, ha="center", va="bottom")
ax.annotate("", xy=(0.1, 2.0), xytext=(0.1, 0.0), arrowprops=dict(arrowstyle="<->", color=INK, lw=0.6, shrinkA=0, shrinkB=0)); ax.text(-0.02, 1.0, r"$H$", fontsize=8.5, ha="right", va="center")
ax.text(0.4, -1.25, r"liquid area $A_l=WH-A_v$;  red line: heated floor", fontsize=7.8, va="center")

# (c) area profile
ax = fig.add_axes([0.63, 0.1, 0.34, 0.29])
xi = np.linspace(0, 1, 200); prof = xi ** 2.2
a1, a2 = 0.38, 1.0
ax.fill_between(xi, 0, a1 + (a2 - a1) * prof, color="#f5bd80", lw=0)
xh = np.linspace(1, 1.3, 80); ah = a2 * np.sqrt(np.clip(1 - ((xh - 1) / 0.3) ** 2, 0, None))
ax.fill_between(xh, 0, ah, color="#fbe2c2", lw=0)
ax.plot(np.r_[xi, xh], np.r_[a1 + (a2 - a1) * prof, ah], color=INK, lw=1.2)
ax.plot([0, 0], [0, a1], color=INK, lw=1.2)
ax.plot(xi, a1 + (a2 - a1) * xi, color=BLUE, lw=0.9, ls=(0, (4, 2)))
ax.text(0.03, 0.8, "linear profile,\n" + r"$F=\hat\xi$, $I=1/2$", fontsize=7.3, color=BLUE, va="center")
ax.plot([0, 1.42], [a1, a1], color=MUTED, lw=0.5, ls=":"); ax.plot([1, 1.42], [a2, a2], color=MUTED, lw=0.5, ls=":"); ax.plot([1, 1], [0, a2], color=MUTED, lw=0.5, ls=":")
ax.annotate("", xy=(1.38, a2), xytext=(1.38, a1), arrowprops=dict(arrowstyle="<->", color=INK, lw=0.6, shrinkA=0, shrinkB=0)); ax.text(1.4, 0.69, r"$\Delta A$", fontsize=8, va="center")
ax.text(0.5, 0.2, r"$V_\mathrm{up}(x_s)=x_s\,(A_1+I\,\Delta A)$", fontsize=7.3, ha="center", color="#8a4a12")
ax.text(1.13, 0.3, r"$V_\mathrm{head}$", fontsize=7.3, ha="center", color="#8a4a12")
ax.set_xlim(0, 1.5); ax.set_ylim(0, 1.25); ax.set_xticks([0, 1, 1.3]); ax.set_xticklabels(["0\nroot", "1\nshoulder", r"$\ell/x_s$" + "\nnose"], fontsize=7.5)
ax.set_yticks([0, a1, a2]); ax.set_yticklabels(["0", r"$A_1$", r"$A_2$"], fontsize=8); ax.set_xlabel(r"$\hat\xi=\xi/x_s$", labelpad=1); ax.set_ylabel(r"vapour cross-section $A_v$", labelpad=2)
fig.text(0.56, 0.425, "(c) area profile and shape factor", fontsize=8.8, fontweight="bold", va="bottom", ha="left")
ax.text(0.03, 1.2, r"$A_v=A_1+\Delta A\,F(\hat\xi,t)$,  $I=\int_0^1F\,\mathrm{d}\hat\xi$", fontsize=7.3, va="top")
save(fig, "fig_cv_notation")

# ---- supplement: results
fig, axs = plt.subplots(2, 2, figsize=(6.5, 4.7), gridspec_kw=dict(hspace=0.5, wspace=0.3, left=0.085, right=0.99, top=0.94, bottom=0.085))
ax = axs[0, 0]
cmap = plt.cm.viridis(np.linspace(0.05, 0.85, len(C["widths"])))
for c, (xpos, ws) in zip(cmap, C["widths"].items()):
    ws, passed = np.array(ws), np.array(C["passed"][xpos])
    ax.plot(TK[passed], ws[passed], "-o", color=c, ms=2.6, lw=1.1, label=rf"$x={xpos}$ $\mathrm{{\mu m}}$")
ax.set_xlim(-0.1, 4.6); ax.set_xlabel(r"$t$ (ms)", labelpad=1); ax.set_ylabel(r"width at a fixed section ($\mathrm{\mu m}$)", labelpad=2)
ax.legend(fontsize=6.8, loc="upper right", handlelength=1.5, title="after the shoulder has passed", title_fontsize=6.8)
ax.set_title("(a) necking at fixed sections", loc="left", fontsize=8.8, pad=3)
ax = axs[0, 1]
for kind, c, ls, label in (("full", INK, "-", "full depth"), ("round", ORANGE, (0, (4, 2)), "round body, wall films"), ("elliptical", BLUE, (0, (1, 1.5)), "elliptical body, wall films")):
    ax.plot(T, col("q_l_15", C["series"][kind]), color=c, lw=1.3, ls=ls, label=label)
ax.axhline(0, color=RULE, lw=0.6, zorder=0); ax.set_xlim(0, 4.5); ax.set_xlabel(r"$t$ (ms)", labelpad=1); ax.set_ylabel(r"$Q_l$ at the shoulder (mL/h)", labelpad=2)
ax.legend(fontsize=6.8, loc="lower left", handlelength=1.8); ax.set_title(r"(b) sensitivity to the cross-section, $Q_\mathrm{in}=15$ mL/h", loc="left", fontsize=8.8, pad=3)
ax = axs[1, 0]; recon_panel(ax, 6.8); ax.set_title("(c) model and reconstruction, at its inflow", loc="left", fontsize=8.8, pad=3)
ax = axs[1, 1]
ax.plot(T, col("shoulder_speed"), color=INK, lw=1.5, label="shoulder, measured")
ax.plot(T, col("nose_speed"), color=BLUE, lw=1.0, ls=(0, (1, 1.5)), label="nose, measured")
ax.plot(T, col("steady_shape_speed"), color=ORANGE, lw=1.2, ls=(0, (4, 2)), label=r"steady shape, $\dot V/(A_1+I\,\Delta A)$")
ax.set_xlim(0, 4.5); ax.set_ylim(0, 260); ax.set_xlabel(r"$t$ (ms)", labelpad=1); ax.set_ylabel("speed (mm/s)", labelpad=2)
ax.legend(fontsize=6.8, loc="lower left", handlelength=1.8); ax.set_title("(d) speed of the shoulder", loc="left", fontsize=8.8, pad=3)
save(fig, "fig_cv_results")

# ---- supplement: the shape number and the steady-shape limit
fig, axs = plt.subplots(1, 2, figsize=(6.5, 2.5), gridspec_kw=dict(wspace=0.32, left=0.08, right=0.99, top=0.9, bottom=0.17))
ax = axs[0]
i_grid = np.linspace(0.02, 0.6, 200)
for ratio, c in ((0.3, "#9dbfe3"), (0.41, BLUE), (0.55, "#14427a")):
    ax.plot(i_grid, (1 - i_grid) * (1 - ratio) / (ratio + i_grid * (1 - ratio)), color=c, lw=1.3, label=rf"$A_1/A_2={ratio}$")
ax.plot([FR[k]["shape_factor"] for k in KS], [FR[k]["shape_number"] for k in KS], "o", color=INK, ms=3, label="frames 1 to 10")
ax.axvline(0.5, color=ORANGE, lw=0.8, ls=":"); ax.text(0.505, 2.1, "linear\nprofile", fontsize=7, color=ORANGE, va="top")
ax.set_xlim(0, 0.62); ax.set_ylim(0, 2.4); ax.set_xlabel(r"shape factor $I$", labelpad=1); ax.set_ylabel(r"shape number $\Pi$", labelpad=2)
ax.legend(fontsize=6.8, loc="upper center", handlelength=1.6); ax.set_title(r"(a) a thinner body raises $\Pi$", loc="left", fontsize=8.8, pad=3)
ax = axs[1]
bl = np.logspace(-4, -2, 50); rho = 13.39 / 1601.6
for prod, c in ((0.2, "#9dbfe3"), (0.4, BLUE), (0.8, "#14427a")):
    ax.loglog(bl, rho / (prod * bl), color=c, lw=1.3, label=rf"$\eta_q\Pi={prod}$")
ax.axvspan(1.6e-3, 5.2e-3, color=PURPLE, alpha=0.13, lw=0); ax.text(2.9e-3, 600, "this\nevent", fontsize=7, color=PURPLE, ha="center", va="top")
ax.set_xlim(1e-4, 1e-2); ax.set_xlabel(r"boiling number $\mathit{Bl}$", labelpad=1); ax.set_ylabel(r"onset length, $x_s^\mathrm{on}P_h/(WH)$", labelpad=2)
ax.legend(fontsize=6.8, loc="lower left", handlelength=1.6); ax.set_title("(b) steady shape: onset length", loc="left", fontsize=8.8, pad=3)
save(fig, "fig_cv_limit")

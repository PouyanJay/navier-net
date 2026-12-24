"""The loss of ghost14-15-s0, typeset on one page with a short note under each formula.

usage: loss_formula.py <out.png>
The formulas follow src/naviernet/physics/registry.py (_laplace_term), depth_drain.py and
residuals.py (laplace_jump_residual); the weights are the run's own config.
"""
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

INK, MUTED, BLUE, ORANGE, RULE, BAND = "#1c2430", "#5b6675", "#2f6fb5", "#d9631e", "#e3e7ec", "#f4f6f9"
plt.rcParams.update({"font.family": "Helvetica Neue", "font.size": 12, "text.color": INK, "mathtext.fontset": "cm"})

WIDTH, HEIGHT = 11.0, 18.9
fig = plt.figure(figsize=(WIDTH, HEIGHT), dpi=160)
LEFT = 0.07
cursor = [0.965]


def down(inches):
    cursor[0] -= inches / HEIGHT


def heading(number, text):
    down(0.30)
    fig.text(LEFT, cursor[0], f"{number}", fontsize=13, fontweight="bold", color=BLUE, va="center")
    fig.text(LEFT + 0.03, cursor[0], text, fontsize=13, fontweight="bold", va="center")
    down(0.20)


def formula(tex, size=19, gap=0.62):
    down(gap / 2)
    band = plt.Rectangle((LEFT, cursor[0] - gap / 2 / HEIGHT), 1 - 2 * LEFT, gap / HEIGHT, transform=fig.transFigure, color=BAND, lw=0)
    fig.patches.append(band)
    fig.text(LEFT + 0.02, cursor[0], tex, fontsize=size, va="center")
    down(gap / 2 + 0.10)


def note(text, colour=INK):
    down(0.13)
    fig.text(LEFT + 0.02, cursor[0], "•", fontsize=11, va="center", color=MUTED)
    fig.text(LEFT + 0.04, cursor[0], text, fontsize=11, va="center", color=colour)
    down(0.13)


def rule():
    down(0.14)
    fig.add_artist(plt.Line2D([LEFT, 1 - LEFT], [cursor[0]] * 2, color=RULE, lw=1))


fig.text(LEFT, cursor[0], "The loss function of the last run (ghost14)", fontsize=18, fontweight="bold", va="center")
down(0.34)
fig.text(LEFT, cursor[0], "Only the edge term (parts 1 to 4) is new. Parts 1 to 4 are evaluated on the bubble's edge, at every imaged instant.", fontsize=11, color=MUTED, va="center")
down(0.10)
rule()

heading(1, "The mismatch of the forces at the edge")
formula(r"$e \;=\; p_{v}(t) \;-\; p_{l} \;-\; \sigma\left(\dfrac{\pi}{4}\,\kappa_{\parallel} + \kappa_{\perp}\right)$")
note(r"$p_{v}$: vapour pressure inside the bubble.   $p_{l}$: liquid pressure at the edge, from the 2D flow solution.")
note(r"$\sigma$: surface tension.   $\kappa_{\parallel}$: the edge's curve seen from above.   $\kappa_{\perp}$: its curve across the depth.")
note(r"$e = 0$ means the forces balance exactly in 2D at that point. $e \neq 0$ is what the 2D picture cannot close.")
rule()

heading(2, "The edge term of the loss")
formula(r"$L_{edge} \;=\; \left\langle\, (e - R)^{2} \,\right\rangle_{edge} \;+\; 2\,p\,\left\langle\, s(t) \cdot D(t) \,\right\rangle_{time}$", size=21, gap=0.70)
note(r"First part: the plain rule. Every bit of mismatch outside the root law is charged, by its square.")
note(r"Second part: what is sent to the third dimension is charged a second time, by the pascal.")
note(r"$R$: the root law. One curve of the distance from the root tip ($-244$ Pa at the tip), fitted once, then frozen.")
note(r"$p = 20$ Pa: the price, the same at all times.   $D(t)$: the size of the drain at time $t$ (part 3).   $s(t)$: the share of the price (part 4).")
rule()

heading(3, "The drain: the third dimension's share")
formula(r"$d(\ell, t) \;=\; \mathrm{the\ smallest}\ \sum d^{\,2}\ \ \mathrm{such\ that}\ \ \mathrm{dist}\left(\,\mathrm{bubble\ rebuilt\ from}\ (e - R - d)\,,\ \mathrm{real\ bubble}\,\right) \;\leq\; \delta$", size=14.5)
formula(r"$D(t) \;=\; \sqrt{\left\langle\, d(\ell, t)^{\,2} \,\right\rangle_{\ell}}\ \ \ \mathrm{along\ each\ half\ of\ the\ outline,\ at\ each\ instant}$", size=17)
note(r"$\ell$: place along the edge.   $t$: time. The drain is worked out again at every instant, so $D$ changes from frame to frame.")
note(r"$\delta = 5\ \mu$m: how far the rebuilt bubble may sit from the real one (RMS).")
note(r"If the 2D forces already rebuild the bubble within $\delta$, then $d = 0$ and nothing is charged.")
note(r"The split is not chosen by hand. It follows from the real outline and $\delta$.")
rule()

heading(4, "The easing: less price where the images force the liquid to turn around the head")
formula(r"$s(t) \;=\; \dfrac{1}{1 + a\,P_{turn}(t)/P_{cap}(t)}\ ,\ \ \ \ a = 1$", size=20, gap=0.78)
formula(r"$U_{a} = U_{in} + \dfrac{\dot{A}}{W}\ ,\ \ \ \ \ U_{g} = \dfrac{U_{a}\,W - U_{n}\,w}{W - w}$", size=18, gap=0.78)
formula(r"$P_{turn} = \dfrac{1}{2}\,\rho\,\left|\,(U_{g} - U_{n})^{2} - (U_{a} - U_{n})^{2}\,\right|\ ,\ \ \ \ \ P_{cap} = \dfrac{\pi}{4}\,\dfrac{\sigma}{w/2}$", size=18, gap=0.78)
note(r"$U_{in}$: inflow speed (fixed, 15 mL/h).   $\dot{A}$: growth rate of the bubble's area.   $W$: channel width.   $w$: head width.")
note(r"$U_{n}$: nose speed.   $U_{a}$: liquid speed ahead of the nose.   $U_{g}$: liquid speed in the gaps beside the head.")
note(r"All of these come from the images and the set inflow (mass conservation). The solver cannot change them.")
note(r"$s$ is close to 1 in frames 2 to 6, then about 0.74, 0.53, 0.36, 0.24 in frames 7, 8, 9, 10.")
rule()

heading(5, "The whole loss")
formula(r"$L \;=\; 10\,L_{data} + L_{vof} + L_{div} + 5\,L_{walls} + 5\,L_{momentum} + L_{vapour} + L_{kinematic}$", size=16, gap=0.52)
formula(r"$\ \ \ \ \ \ \ +\ 10\,L_{edge} + 10\,L_{shear} + 10\,L_{energy} + 10\,L_{temperature}$", size=16, gap=0.52)
down(0.10)
fig.text(LEFT + 0.02, cursor[0] - 0.16 / HEIGHT, "Where the drain is: inside the edge term. Written out,", fontsize=11.5, fontweight="bold", color=ORANGE, va="center")
down(0.36)
formula(r"$10\,L_{edge} \;=\; 10\,\left\langle\, (e - R)^{2} \,\right\rangle_{edge} \;+\; 20\,p\,\left\langle\, s(t) \cdot D(t) \,\right\rangle_{time}$", size=17, gap=0.62)
note(r"The last piece, $20\,p\,\langle s(t) \cdot D(t) \rangle$, is the drain's charge: $D$ is the drain in Pa, $p$ its price, $s$ the share after easing.", ORANGE)
note(r"The drain $d$ is also still inside $e$ in the first piece, so it is charged twice: once like any mismatch, once as a drain.", ORANGE)
down(0.10)
note(r"$L_{data}$: the outline from the images.   $L_{momentum}$: the 2D flow law (Brinkman, with inertia).   $L_{div}$: mass conservation.")
note(r"$L_{kinematic}$: the edge moves with the liquid.   $L_{shear}$: no shear at the edge.   $L_{energy}$, $L_{temperature}$: heat.")
note(r"The numbers are the weights in the run's config. Some flow and heat terms are rebalanced during training; $L_{edge}$ is not.")

fig.savefig(sys.argv[1], facecolor="white", bbox_inches="tight", pad_inches=0.3)
print("bottom of the page at", round(cursor[0], 3))

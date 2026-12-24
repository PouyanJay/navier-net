import json, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
N, run, T = sys.argv[1], sys.argv[2], sys.argv[3]
D = json.load(open(f"{N}/drainloss/min_drain_{run}_{T}.json"))
INK, MUTED, GRID, BLUE, ORANGE, TEAL = "#1c2430", "#5b6675", "#e3e7ec", "#2f6fb5", "#d9631e", "#0f7b6c"
plt.rcParams.update({"font.family": "Helvetica Neue", "font.size": 10.5, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK})
fig = plt.figure(figsize=(17, 5.6), dpi=150); gs = fig.add_gridspec(1, 3, width_ratios=[1.25, 1.0, 0.04], wspace=0.14)
a = fig.add_subplot(gs[0, 0]); fr = np.arange(1, 12)
w = lambda k: np.gradient(np.array(D[str(k)]["s"]))
kept = np.array([2*150*np.sum(np.abs(np.array(D[str(k)]["e"]) - np.array(D[str(k)]["delta"]))*w(k))*1e-6 for k in fr])
dr = np.array([D[str(k)]["force_delta"] for k in fr]); root = np.array([D[str(k)]["force_root"] for k in fr]); tot = kept + dr + root
a.bar(fr, kept, color=BLUE, width=0.62, label="stays in the 2D problem"); a.bar(fr, dr, bottom=kept, color=ORANGE, width=0.62, label="drained: nose, head and body"); a.bar(fr, root, bottom=kept+dr, color=TEAL, width=0.62, label="drained: the root curve")
for x, kp, d_, r, t in zip(fr, kept, dr, root, tot):
    if kp > 0.5: a.text(x, kp/2, f"{kp:.1f}", ha="center", va="center", color="white", fontsize=9.5, fontweight="bold")
    if d_ > 0.5: a.text(x, kp+d_/2, f"{d_:.1f}", ha="center", va="center", color="white", fontsize=9.5, fontweight="bold")
    a.text(x, kp+d_+r/2, f"{r:.1f}", ha="center", va="center", color="white", fontsize=9.5, fontweight="bold")
    a.text(x, t+0.25, f"{100*kp/t:.0f}% stays", ha="center", va="bottom", fontsize=9.5, fontweight="bold")
    print(f"frame {x}: total {t:.1f} | stays {kp:.2f} ({100*kp/t:.0f}%) | drained rest {d_:.2f} ({100*d_/t:.0f}%) | root {r:.2f} ({100*r/t:.0f}%) | overlap {D[str(x)]['overlap']:.2f} | edge moved {D[str(x)]['move']:.1f} um")
a.set_xticks(fr); a.set_xlabel("frame"); a.set_ylabel("edge error as a force (µN)"); a.set_ylim(0, tot.max()*1.12); a.spines[["top", "right"]].set_visible(False); a.legend(frameon=False, loc="upper left", fontsize=10)
a.set_title("Smallest drain that keeps the bubble's shape", loc="left", fontsize=12, fontweight="bold")
b = fig.add_subplot(gs[0, 1]); grid = np.linspace(0, 1, 300)
img = np.array([np.interp(grid, D[str(k)]["sn"], D[str(k)]["delta"]) for k in fr])
im = b.imshow(img, aspect="auto", cmap="RdBu_r", norm=TwoSlopeNorm(vmin=-40, vcenter=0, vmax=40), extent=(0, 1, 11.5, 0.5), interpolation="nearest")
for k in fr: b.plot([D[str(k)]["head_end"]]*2, [k-0.5, k+0.5], color=INK, lw=1)
b.set_yticks(fr); b.set_ylabel("frame"); b.set_xticks([0, 0.5, 1]); lab = b.set_xticklabels(["nose tip", "half way", "root tip"]); lab[0].set_ha("left"); lab[2].set_ha("right")
b.set_xlabel("position along the edge (black tick: end of the head)"); b.set_title("Where that drain sits (root curve not shown)", loc="left", fontsize=12, fontweight="bold")
cb = fig.colorbar(im, cax=fig.add_subplot(gs[0, 2])); cb.set_label("pressure drained (Pa)"); cb.outline.set_visible(False)
fig.suptitle(f"{run}, fixed inflow: what a drain term in the loss would give, with the rebuilt bubble held at an overlap of {T}", x=0.01, ha="left", fontsize=13, fontweight="bold", y=1.0)
fig.savefig(f"{N}/drainloss/{run}_min_drain_{T}.png", facecolor="white", bbox_inches="tight")

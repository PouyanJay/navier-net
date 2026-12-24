import json, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
N, run = sys.argv[1], sys.argv[2]
D = json.load(open(f"{N}/drainloss/calibrate_{run}.json"))        # per frame: [tol inf, 10, 12, 15, 20, 25] -> (overlap, drained %, kept %, root %)
INK, MUTED, BLUE, ORANGE, TEAL = "#1c2430", "#5b6675", "#2f6fb5", "#d9631e", "#0f7b6c"
plt.rcParams.update({"font.family": "Helvetica Neue", "font.size": 10.5, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK})
fr = np.arange(1, 12); at12 = [D[str(k)][2] for k in fr]; none = [D[str(k)][0] for k in fr]
kept = np.array([c[2] for c in at12]); dr = np.array([c[1] for c in at12]); root = np.array([c[3] for c in at12])
fig, (a, b) = plt.subplots(1, 2, figsize=(15, 5.2), dpi=150, gridspec_kw=dict(width_ratios=[1.15, 1.0], wspace=0.16))
a.bar(fr, kept, color=BLUE, width=0.62, label="stays in the 2D problem"); a.bar(fr, dr, bottom=kept, color=ORANGE, width=0.62, label="drained to the depth"); a.bar(fr, root, bottom=kept+dr, color=TEAL, width=0.62, label="root curve")
for x, kp, d_, r in zip(fr, kept, dr, root):
    a.text(x, kp/2, f"{kp:.0f}", ha="center", va="center", color="white", fontsize=10, fontweight="bold")
    if d_ >= 3: a.text(x, kp+d_/2, f"{d_:.0f}", ha="center", va="center", color="white", fontsize=10, fontweight="bold")
    a.text(x, kp+d_+r/2, f"{r:.0f}", ha="center", va="center", color="white", fontsize=10, fontweight="bold")
a.set_xticks(fr); a.set_xlabel("frame"); a.set_ylabel("share of the edge error, as a force (%)"); a.set_ylim(0, 118); a.set_yticks([0, 25, 50, 75, 100]); a.spines[["top", "right"]].set_visible(False)
a.legend(frameon=False, loc="upper center", ncol=3, fontsize=10); a.set_title("How the new loss splits the edge error", loc="left", fontsize=12, fontweight="bold")
b.plot(fr, [c[0] for c in none], color=MUTED, lw=2, marker="o", ms=6, mfc="white", mew=2, label="root curve only, nothing drained")
b.plot(fr, [c[0] for c in at12], color=ORANGE, lw=2, marker="o", ms=6, mfc="white", mew=2, label="with the drain")
for x, c in zip(fr, at12): b.text(x, c[0]+0.03, f"{c[0]:.2f}", ha="center", va="bottom", fontsize=9.5, color=ORANGE, fontweight="bold")
b.set_xticks(fr); b.set_xlabel("frame"); b.set_ylabel("overlap of the rebuilt bubble with the real one"); b.set_ylim(0, 1.08); b.spines[["top", "right"]].set_visible(False); b.grid(axis="y", color="#e3e7ec", lw=0.8); b.set_axisbelow(True)
b.legend(frameon=False, loc="lower left", fontsize=10); b.set_title("Bubble rebuilt from the kept forces", loc="left", fontsize=12, fontweight="bold")
fig.suptitle(f"{run} (fixed inflow), before any new training: the split the new loss computes, shape tolerance 12 µm", x=0.01, ha="left", fontsize=13, fontweight="bold", y=1.0)
fig.savefig(f"{N}/drainloss/{run}_solver_split.png", facecolor="white", bbox_inches="tight")
for x, c, n in zip(fr, at12, none): print(x, [round(v, 2) for v in c], round(n[0], 2))

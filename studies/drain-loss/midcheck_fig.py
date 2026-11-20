import json, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
S = sys.argv[1]
A = json.load(open(f"{S}/midcheck_ghost10.json"))["frames"]; B = json.load(open(f"{S}/midcheck_ghost13-step8000.json"))["frames"]
INK, MUTED, BLUE, ORANGE = "#1c2430", "#5b6675", "#2f6fb5", "#d9631e"
plt.rcParams.update({"font.family": "Helvetica Neue", "font.size": 10.5, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK})
fr = np.arange(1, 12)
fig, ax = plt.subplots(figsize=(8.6, 4.8), dpi=160)
for D, col, name, dy in ((A, BLUE, "ghost10, old loss (split worked out afterwards)", -1), (B, ORANGE, "ghost13, new loss", 1)):
    y = [D[str(k)]["drain"]["forces_uN"]["drained"] for k in fr]
    ax.plot(fr, y, color=col, lw=2, marker="o", ms=6, mfc="white", mew=2, label=name)
    for x, v in zip(fr, y):
        if x >= 7: ax.text(x - (0.14 if dy > 0 else -0.14), v + (0.35 if dy > 0 else -0.45), f"{v:.1f}", ha="right" if dy > 0 else "left", va="bottom" if dy > 0 else "top", fontsize=9.5, color=col, fontweight="bold")
ax.set_xticks(fr); ax.set_xlabel("frame"); ax.set_ylabel("edge force drained to the depth (µN)"); ax.set_ylim(-1.6, 18)
ax.spines[["top", "right"]].set_visible(False); ax.grid(axis="y", color="#e3e7ec", lw=0.8); ax.set_axisbelow(True)
ax.legend(frameon=False, loc="upper left", fontsize=10)
ax.set_title("Both at step 8,000, fixed inflow, shape tolerance 10 µm", loc="left", fontsize=11, color=MUTED)
fig.suptitle("Force drained to the depth, frame by frame", x=0.125, ha="left", fontsize=13, fontweight="bold", y=0.99)
fig.savefig(f"{S}/ghost13_step8000_drained.png", facecolor="white", bbox_inches="tight")

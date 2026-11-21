"""Forced turnaround pressure (images alone) against the edge mismatch between flank and nose tip, per frame.

usage: head_fig.py <head_law.pkl> <out.png> <label>
"""
import pickle, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

src, out, label = sys.argv[1:4]
frames = pickle.load(open(src, "rb"))[label]["frames"]
INK, MUTED, BLUE, ORANGE, GRID = "#1c2430", "#5b6675", "#2f6fb5", "#d9631e", "#e3e7ec"
plt.rcParams.update({"font.family": "Helvetica Neue", "font.size": 11, "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED})
forced, found = [], []
for k in range(1, 11):
    f = frames[k]; x, h = f["real"]; widest = int(np.argmax(h))
    tip, flank = np.abs(x - x[0]) <= 15, np.abs(x - x[widest]) <= 15
    forced.append(f["q_Pa"][flank].mean() - f["q_Pa"][tip].mean())
    found.append(f["rest_Pa"][flank].mean() - f["rest_Pa"][tip].mean())
k = np.arange(1, 11)
fig, ax = plt.subplots(figsize=(10, 4.6), dpi=160)
ax.plot(k, forced, color=BLUE, lw=2, marker="o", ms=5, label="pressure the images force on the liquid turning around the head")
ax.plot(k, found, color=ORANGE, lw=2, marker="o", ms=5, label=f"edge mismatch in {label}, flank against nose tip")
for values, name in ((forced, "forced"), (found, "mismatch")):
    ax.text(10.15, values[-1], f"{name}  {values[-1]:.0f} Pa", va="center", ha="left", fontsize=10.5)
ax.set_xlim(1, 10); ax.set_xticks(k); ax.set_xlabel("frame  (0.5 ms apart)"); ax.set_ylabel("pressure  (Pa)")
ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
for side in ("top", "right", "left"): ax.spines[side].set_visible(False)
ax.spines["bottom"].set_color(GRID); ax.tick_params(length=0)
ax.legend(loc="upper left", frameon=False, handlelength=1.6)
fig.suptitle("The mismatch at the head grows in step with the forced turnaround", x=0.07, ha="left", fontsize=14, fontweight="bold", y=0.99)
fig.text(0.07, 0.905, "Blue comes from the images and the fixed inflow alone (mass conservation). Orange is what the solver leaves at the edge.", ha="left", fontsize=10, color=MUTED)
fig.subplots_adjust(top=0.84, right=0.85, left=0.07, bottom=0.13)
fig.savefig(out, facecolor="white")
print("forced  ", " ".join(f"{v:6.1f}" for v in forced)); print("mismatch", " ".join(f"{v:6.1f}" for v in found))

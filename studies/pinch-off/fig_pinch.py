"""One figure for the pinch-off reading of the backflow: neck width, capillary trigger, liquid uptake against the inlet flow.
Reads pinch.npz written by pinch.py. usage: fig_pinch.py"""
import sys
import numpy as np
sys.path.insert(0, "./paper/flow-reversal/scripts")
from style import plt, INK, MUTED, RULE, FILL, BLUE, ORANGE, PURPLE

HERE = "./studies/pinch-off"
d = np.load(f"{HERE}/pinch.npz")
ts, Dsh, Dnk, rows = d["ts"], d["Dsh"], d["Dnk"], d["rows"]
frame, t, wn, dp_flank, dp_tip = rows[:, 0], rows[:, 1], rows[:, 2], rows[:, 8], rows[:, 9]
H, W_CRIT = 150.0, (91.0, 100.0)
T_TRIG = (4.30, 4.60)

fig, ax = plt.subplots(2, 2, figsize=(7.2, 5.4))
fig.subplots_adjust(wspace=0.32, hspace=0.42)

a = ax[0, 0]
neck = frame >= 6
fit = np.polyfit(t[(frame >= 6) & (frame <= 10)], wn[(frame >= 6) & (frame <= 10)], 1)
a.axhspan(*W_CRIT, color=FILL, lw=0)
a.axhline(H, color=RULE, lw=0.8)
a.axvspan(5.0, 5.5, color=FILL, lw=0, alpha=0.6)
a.plot([2.5, 5.2], np.polyval(fit, [2.5, 5.2]), color=MUTED, lw=0.9, ls=(0, (4, 2)))
a.plot(t[~neck], wn[~neck], "o", ms=4.5, mfc="white", mec=BLUE, mew=1.1)
a.plot(t[neck], wn[neck], "o", ms=5, color=BLUE)
a.text(5.45, H + 4, "channel depth, 150 µm", color=MUTED, fontsize=7.5, ha="right")
a.text(0.05, 80, "trigger width, 91 to 100 µm", color=MUTED, fontsize=7.5)
a.text(1.2, 55, f"steady stage (dashed): {fit[0]:.1f} µm/ms", color=MUTED, fontsize=7.5)
a.text(5.25, 30, "pinch-off", color=MUTED, fontsize=7.5, rotation=90, ha="center", va="center")
a.text(0.75, 196, "open: no neck yet", color=INK, fontsize=7.5)
a.text(3.65, 126, "filled: neck", color=INK, fontsize=7.5)
a.set(xlim=(-0.1, 5.5), ylim=(0, 220), xlabel="time (ms)", ylabel="narrowest width of the body (µm)")
a.set_title("a  The neck thins steadily, then faster", loc="left")

a = ax[0, 1]
a.axhline(0, color=RULE, lw=0.8)
a.axvspan(*T_TRIG, color=FILL, lw=0)
a.plot(t, dp_flank, "-o", ms=4, color=ORANGE, label="neck against the head's flank")
a.plot(t, dp_tip, "-s", ms=4, color=PURPLE, label="neck against the nose tip")
a.text(0.3, -34, "against the head's flank", color=INK, fontsize=7.5)
a.text(0.3, 84, "against the nose tip", color=INK, fontsize=7.5)
a.text(0.1, -122, "below zero: capillarity pulls\nliquid toward the neck", color=MUTED, fontsize=7.5)
a.set(xlim=(-0.1, 5.5), ylim=(-135, 100), xlabel="time (ms)", ylabel="liquid pressure at the neck, capillary part (Pa)")
a.set_title("b  The neck becomes the low-pressure point", loc="left")

a = ax[1, 0]
a.axhspan(14, 20, color=FILL, lw=0)
a.axvspan(*T_TRIG, color=FILL, lw=0)
a.plot(ts, Dsh, color=BLUE)
a.text(0.1, 17, "inlet flow, 14 to 20 mL/h", color=MUTED, fontsize=7.5, va="center")
a.text(4.45, 3.0, "trigger", color=MUTED, fontsize=7.5, rotation=90, ha="center")
a.annotate("the gaps beside the head\nmust flow backward above the band", xy=(4.1, 21.5), xytext=(1.0, 27), fontsize=7.5, color=INK,
           arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.6))
a.set(xlim=(-0.1, 5.1), ylim=(0, 32), xlabel="time (ms)", ylabel="liquid needed upstream of the head (mL/h)")
a.set_title("c  The need outgrows the inlet flow", loc="left")

a = ax[1, 1]
Q = np.linspace(5, 32, 200)
dem = Dsh - Dnk
for tf, c, lab, xl, yl in ((4.5, ORANGE, "frame 10 (4.5 ms)", 5.6, 0.30), (4.98, PURPLE, "frame 11 (5.0 ms)", 21.0, 0.36)):
    D, U = np.interp(tf, ts, Dsh), np.interp(tf, ts, dem)
    share = np.clip(D - Q, 0, None) / U
    a.plot(Q, share, color=c)
    a.text(xl, yl, lab, color=INK, fontsize=7.5)
a.axvspan(14, 20, color=FILL, lw=0, zorder=0)
a.text(17, 0.93, "experiment", color=MUTED, fontsize=7.5, ha="center")
a.set(xlim=(5, 32), ylim=(0, 1), xlabel="inlet flow (mL/h)", ylabel="share of the need that arrives backward")
a.set_title("d  Less inlet flow, more fed from the head", loc="left")

fig.savefig(f"{HERE}/fig_pinch.png", dpi=220); fig.savefig(f"{HERE}/fig_pinch.pdf")
print("saved")

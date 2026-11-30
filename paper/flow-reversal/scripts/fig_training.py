"""History of the physics stage of ghost15 from its logs."""
import json
import numpy as np
from style import *
H = json.load(open(f"{EVID}/training_history.json")); st = np.array([h["step"] for h in H])
get = lambda k: np.array([h.get(k, np.nan) for h in H], float)
fig, axes = plt.subplots(2, 2, figsize=(6.5, 4.5), gridspec_kw=dict(hspace=0.42, wspace=0.34, left=0.09, right=0.93, top=0.95, bottom=0.1))
ax = axes[0, 0]
for key, lab, col in (("brinkman", "momentum", BLUE), ("energy_liquid", "energy", ORANGE), ("laplace", "pressure jump", PURPLE), ("interface_shear", "zero shear", GREEN), ("bc", "inlet and walls", MUTED), ("growth_closure", "growth law", RED)):
    ax.semilogy(st, get(key), color=col, lw=1.1, label=lab)
ax.axvline(5000, color=INK, lw=0.7, ls=(0, (4, 2))); ax.set_ylim(2e-4, 8); ax.set_xlim(3000, 12000)
ax.legend(fontsize=7, ncol=2, loc="upper right", handlelength=1.3, columnspacing=0.9); ax.set_ylabel("mean squared residual"); ax.set_title("(a) residuals", loc="left"); ax.set_xlabel("training step")
ax = axes[0, 1]
ax.semilogy(st, get("lr"), color=INK, drawstyle="steps-post"); ax.set_xlim(3000, 12000); ax.set_ylim(8e-5, 1.5e-3); ax.set_ylabel("learning rate"); ax.set_title("(b) learning rate", loc="left"); ax.set_xlabel("training step")
ax = axes[1, 0]
ax.plot(st, get("edge_drain_Pa"), color=PURPLE, lw=1.1); ax.axvline(5000, color=INK, lw=0.7, ls=(0, (4, 2))); ax.set_xlim(3000, 12000); ax.set_ylim(0, 3)
ax.set_ylabel("drained part (Pa)"); ax.set_title("(c) drained part", loc="left"); ax.set_xlabel("training step")
ax = axes[1, 1]
ax.plot(st, get("inflow_min_mL_hr"), color=BLUE, lw=1.1, label="smallest inflow"); ax.plot(st, get("inflow_max_mL_hr"), color=BLUE, lw=1.1, ls=(0, (4, 2)), label="largest inflow")
ax.set_ylim(13.5, 16.5); ax.set_xlim(3000, 12000); ax.set_ylabel("inflow (mL/h)", color=BLUE); ax.set_xlabel("training step"); ax.set_title("(d) inflow and film thickness", loc="left")
a2 = ax.twinx(); a2.plot(st, get("film_um"), color=ORANGE, lw=1.1); a2.set_ylim(2.6, 4.4); a2.set_ylabel(r"film thickness $\delta_\mu$ ($\mathrm{\mu m}$)", color=ORANGE); a2.spines["right"].set_visible(True)
ax.legend(fontsize=7, loc="center right", handlelength=1.6)
save(fig, "fig_training")

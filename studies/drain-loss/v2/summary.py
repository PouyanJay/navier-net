"""One table of the short test: every arm at every save. usage: summary.py <dir with eval_*.json> [extra json ...]"""
import json, sys
import numpy as np
D = sys.argv[1]
E = {s: json.load(open(f"{D}/eval_{s}.json")) for s in (8100, 8200, 8300)}
for extra in sys.argv[2:]:
    for label, rec in json.load(open(extra)).items():
        E.setdefault(rec["step"], {})[label.rsplit("_", 1)[0] if label[-4:].isdigit() else label] = rec
arms = [a for a in ("A_old", "D_price0", "B_price5", "C_price20", "E_price40", "F_price80") if any(a in E[s] for s in E)]
start = E[8100]["start"]
def row(name, f, fmt="{:7.3f}"):
    print(f"{name:34s} start " + fmt.format(f(start)))
    for a in arms:
        print(f"   {a:10s} " + "  ".join(fmt.format(f(E[s][a])) if a in E[s] else "      -" for s in (8100, 8200, 8300)))
fr = lambda r, key, ks: float(np.mean([r["frames"][str(k)][key] for k in ks]))
tot = lambda r, key, ks: float(np.sum([r["frames"][str(k)][key] for k in ks]))
row("drain needed, mean Pa", lambda r: r["drain_Pa_mean"])
row("drain, up to frame 9, Pa", lambda r: r["drain_Pa_to_frame9"])
row("drain, after frame 9, Pa", lambda r: r["drain_Pa_after_frame9"])
row("edge error rms Pa", lambda r: r["rest_rms_Pa"], "{:7.2f}")
row("drained force, frames 1-9, sum uN", lambda r: tot(r, "drained_uN", range(1, 10)), "{:7.2f}")
row("drained force, frames 10-11, sum uN", lambda r: tot(r, "drained_uN", (10, 11)), "{:7.2f}")
row("overlap, frames 1-6 mean", lambda r: fr(r, "overlap", range(1, 7)))
row("overlap, frames 7-10 mean", lambda r: fr(r, "overlap", range(7, 11)))
row("overlap, frames 1-10 min", lambda r: min(r["frames"][str(k)]["overlap"] for k in range(1, 11)))
row("momentum, frames 1-10", lambda r: fr(r, "momentum", range(1, 11)), "{:7.4f}")
row("momentum, frames 1-7", lambda r: fr(r, "momentum", range(1, 8)), "{:7.4f}")
row("momentum, frames 8-10", lambda r: fr(r, "momentum", range(8, 11)), "{:7.4f}")
row("energy, frames 1-10", lambda r: fr(r, "energy", range(1, 11)), "{:7.4f}")
row("div, frames 1-10", lambda r: fr(r, "div", range(1, 11)), "{:7.5f}")
row("instants over 10 um, to frame 9", lambda r: float(sum(m > 10.0 for m in r["moves_um"][:33])), "{:7.0f}")
print("three-save means:")
for name, f in (("drain needed", lambda r: r["drain_Pa_mean"]), ("edge error", lambda r: r["rest_rms_Pa"]), ("overlap 7-10", lambda r: fr(r, "overlap", range(7, 11))), ("overlap 1-6", lambda r: fr(r, "overlap", range(1, 7))), ("momentum 1-10", lambda r: fr(r, "momentum", range(1, 11))), ("momentum 8-10", lambda r: fr(r, "momentum", range(8, 11)))):
    print(f"   {name:14s} " + "  ".join(f"{a} {np.mean([f(E[s][a]) for s in (8100, 8200, 8300) if a in E[s]]):.4f}" for a in arms))

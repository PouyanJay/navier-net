"""Rows of the tables of the control-volume note of the supplement, from evidence/cv_model.json (made by cv_model.py)."""
import json

R = "./paper/flow-reversal"
C = json.load(open(f"{R}/evidence/cv_model.json"))
F = {int(k): v for k, v in C["frames"].items()}
KS = range(1, 11)
num = lambda v, d=1: f"${(0.0 if abs(v) < 0.5 * 10 ** -d else v):.{d}f}$"
at = lambda kind, k: C["series"][kind][(k - 1) * 10]


def write(name, rows):
    open(f"{R}/article/cv_tab_{name}.tex", "w").write("\n".join(" & ".join(r) + r" \\" for r in rows) + "\n")


write("frames", [[str(k), f"{F[k]['t_ms']:.1f}", f"{F[k]['x_s']:.0f}", f"{F[k]['w1']:.0f}", f"{F[k]['w2']:.0f}", f"{F[k]['shape_factor']:.2f}",
                  f"{F[k]['shape_number']:.2f}", num(F[k]["taper"]), num(F[k]["necking"]), num(F[k]["head_widening"]), num(F[k]["root"]),
                  num(F[k]["demand_direct"]), num(F[k]["q_l_15"]), num(F[k]["u_gap_15"], 0)] for k in KS])
write("speeds", [["Shoulder, measured"] + [f"{F[k]['shoulder_speed']:.0f}" for k in KS],
                 ["Nose, measured"] + [f"{F[k]['nose_speed']:.0f}" for k in KS],
                 [r"Steady shape, $\dot V/(A_1+I\,\Delta A)$"] + [f"{F[k]['steady_shape_speed']:.0f}" for k in KS],
                 [r"Growth rate $\dot V$ (\si{\milli\litre\per\hour})"] + [f"{F[k]['growth']:.1f}" for k in KS],
                 [r"Steady shape, $\Pi\dot V$ (\si{\milli\litre\per\hour})"] + [f"{F[k]['shape_number'] * F[k]['growth']:.1f}" for k in KS],
                 [r"Change of shape (\si{\milli\litre\per\hour})"]
                 + [num((1 + F[k]["shape_number"]) * (F[k]["necking"] + F[k]["head_widening"] + F[k]["root"])) for k in KS],
                 [r"Head volume (\si{\milli\litre\per\hour})"] + [num(-F[k]["shape_number"] * F[k]["head_growth"]) for k in KS]])
write("widths", [[x] + [f"{w:.0f}" if p else "n.a." for w, p in zip(C["widths"][x], C["passed"][x])] for x in C["widths"]])
names = {"full": "Full depth, $A_v=wH$", "round": "Round body, wall films", "elliptical": "Elliptical body, wall films"}
onset = lambda v: "none" if v is None else f"{v:.1f}"
write("sections", [[names[kind]] + [num(at(kind, k)["q_l_15"]) for k in KS] + [onset(C["onsets"][kind][q]) for q in ("14", "15", "16", "20")] for kind in names])
P = {int(k): v for k, v in C["pinn"].items()}
write("field", [[r"Inflow of the reconstruction (\si{\milli\litre\per\hour})"] + [f"{P[k]['q_in']:.1f}" for k in KS],
                [r"$\bar u_l$, reconstruction (\si{\milli\metre\per\second})"] + [num(P[k]["u_field"], 0) for k in KS],
                [r"$\bar u_l$, model (\si{\milli\metre\per\second})"] + [num(P[k]["u_model"], 0) for k in KS],
                [r"Lowest local velocity, reconstruction (\si{\milli\metre\per\second})"] + [num(P[k]["u_min"], 0) for k in KS]])
H = {int(k): v for k, v in C["heat"].items()}
write("heat", [[r"Latent power of the growth (\si{\milli\watt})"] + [f"{H[k]['latent_mW']:.1f}" for k in KS],
               [r"Floor area under the bubble (\si{\milli\metre\squared})"] + [f"{H[k]['footprint_mm2']:.3f}" for k in KS],
               [r"Latent power per floor area (\si{\watt\per\centi\metre\squared})"] + [f"{H[k]['flux_W_cm2']:.1f}" for k in KS]])
print("film thickness (um):", min(at("round", k)["delta_um"] for k in KS), max(at("round", k)["delta_um"] for k in KS))
print("head volume (nL):", min(F[k]["head_volume_nL"] for k in KS), max(F[k]["head_volume_nL"] for k in KS))
print("PiV:", min(F[k]["shape_number"] * F[k]["growth"] for k in KS), max(F[k]["shape_number"] * F[k]["growth"] for k in KS))
print("split identity max |PiV+(1+Pi)(Dn+Dh+Dr)-PiVhead-D|:", max(abs(r["shape_number"] * r["growth"] + (1 + r["shape_number"]) * (r["necking"] + r["head_widening"] + r["root"]) - r["shape_number"] * r["head_growth"] - r["demand_direct"]) for r in C["series"]["full"]))
print("sum-direct max:", max(abs(r["demand_sum"] - r["demand_direct"]) for r in C["series"]["full"]))
print("field-model max (mm/s):", max(abs(P[k]["u_field"] - P[k]["u_model"]) for k in KS))
for key in ("head_widening", "root", "necking", "taper"):
    print(key, min(F[k][key] for k in KS), max(F[k][key] for k in KS), "| all times:", min(r[key] for r in C["series"]["full"]), max(r[key] for r in C["series"]["full"]))
print("A1/A2:", [round(F[k]["a1"] / F[k]["a2"], 3) for k in KS])
print("onsets", C["onsets"]); print("Bl", C["boiling_number"])

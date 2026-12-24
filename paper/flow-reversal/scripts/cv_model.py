"""Control-volume model of the backflow, evaluated on the traced outlines (Series-1-w300, frames 1 to 10).

The model splits the vapour transfer rate at the shoulder (the widest section of the head),
    D = -dV_up/dt at a fixed section = taper + necking + head widening + root term,
with the body described by its length x_s (root to shoulder), its end cross-sections A_1 and A_2 and one shape factor I:
    V_up(x_s) = x_s (A_1 + I dA),  dA = A_2 - A_1
    taper = (1 - I) dA dx_s/dt,  necking = -x_s dA dI/dt,  head widening = -x_s I dA_2/dt,  root term = -x_s (1 - I) dA_1/dt.
The vapour cross-section is the outline width times the depth (full depth), as everywhere in the report. Two other
cross-sections (round body, elliptical body, both with a flattened head between wall films) are evaluated for the sensitivity.
The time spline is the one of backflow.py: cubic, through the eleven traced frames.
usage: cv_model.py <outline.npz> <backflow_pinn.json> <out.json>
"""
import json
import sys

import numpy as np
from scipy.interpolate import CubicSpline

L, W, H = 300.0, 300.0, 150.0              # um
MLH = 1e-6 / 3600.0                        # m^3/s per mL/h
UM3_MS = 1e-18 / 1e-3 / MLH                # um^3/ms -> mL/h
X_ROOT = 225.0                             # um: fixed origin at the root tip (the traced tip moves between 222 and 229 um)
ROOT_OFFSET = 60.0                         # um: A_1 is the cross-section this far downstream of the root tip
RHO_L, RHO_V, H_LV = 1601.6, 13.39, 8.45e4  # kg/m^3, kg/m^3, J/kg
MU_L, SIGMA = 4.46e-4, 8.35e-3             # Pa s, N/m
STEP = 0.02                                # ms: half step of the central differences in time
INFLOWS = (14.0, 15.0, 16.0, 20.0)         # mL/h

arc = np.load(sys.argv[1])
axis = float(arc["axis_star"])
S = np.stack([arc["stations"][..., 0] * L, (arc["stations"][..., 1] - axis) * L], -1)
T_MS = arc["t_star"] * 1.5
spl = CubicSpline(T_MS, S, axis=0)
XG = np.arange(200.0, 1760.0, 1.0)
DX = XG[1] - XG[0]


def width(P):
    """Width w(x) of one closed outline on XG (stations 0..320 run from the nose apex to the root apex on one side)."""
    up = P[:321]
    x, y = up[::-1, 0], np.abs(up[::-1, 1])
    keep = np.r_[True, np.diff(x) > 0]
    return 2.0 * np.interp(XG, x[keep], y[keep], left=0.0, right=0.0)


def film_thickness(nose_speed):
    """Wall-film thickness of Aussillous and Quere with the half depth as the tube radius, um (nose speed in m/s)."""
    ca = MU_L * nose_speed / SIGMA
    return 0.5 * H * 1.34 * ca ** (2 / 3) / (1 + 3.35 * ca ** (2 / 3))


def cross_section(w, kind, delta=0.0):
    """Vapour cross-section (um^2) from the width seen from above, for the three reconstructions."""
    if kind == "full":
        return w * H
    h = H - 2.0 * delta
    flat = h * (w - h) + np.pi * h * h / 4.0
    slim = np.pi * w * w / 4.0 if kind == "round" else np.pi * w * h / 4.0
    return np.where(w >= h, flat, slim)


def shoulder(w):
    """Position and width of the widest section, from a parabola through the top of the head."""
    j = int(np.argmax(w))
    sl = slice(max(j - 40, 0), min(j + 41, len(XG)))
    c = np.polyfit(XG[sl], w[sl], 2)
    xs = -c[1] / (2 * c[0])
    return xs, float(np.polyval(c, xs))


def shape(t, kind="full"):
    """Shape quantities of the model at time t (ms)."""
    P = spl(t)
    w = width(P)
    nose_speed = spl(t, 1)[0, 0] * 1e-3
    delta = film_thickness(nose_speed) if kind != "full" else 0.0
    a = cross_section(w, kind, delta)
    v_cum = np.cumsum(a) * DX
    xs, wh = shoulder(w)
    a1 = float(cross_section(np.interp(X_ROOT + ROOT_OFFSET, XG, w), kind, delta))
    a2 = float(cross_section(np.asarray(wh), kind, delta))
    v_up = float(np.interp(xs, XG, v_cum))
    length = xs - X_ROOT
    return dict(w=w, a=a, v_cum=v_cum, x_shoulder=xs, x_s=length, w1=float(np.interp(X_ROOT + ROOT_OFFSET, XG, w)), w2=wh, a1=a1, a2=a2,
                v_up=v_up, shape_factor=(v_up / length - a1) / (a2 - a1), volume=float(v_cum[-1]), nose=float(P[0, 0]),
                nose_speed=nose_speed * 1e3, delta=delta)


def rate(f, t):
    lo, hi = max(t - STEP, 0.0), min(t + STEP, 5.0)
    return (f(hi) - f(lo)) / (hi - lo)


def evaluate(t, kind="full"):
    s = shape(t, kind)
    get = lambda key: (lambda tt: shape(tt, kind)[key])
    d = {key: rate(get(key), t) for key in ("x_s", "a1", "a2", "shape_factor", "volume")}
    da = s["a2"] - s["a1"]
    i = s["shape_factor"]
    terms = dict(taper=(1 - i) * da * d["x_s"], necking=-s["x_s"] * da * d["shape_factor"], head_widening=-s["x_s"] * i * d["a2"],
                 root=-s["x_s"] * (1 - i) * d["a1"])
    terms = {k: v * UM3_MS for k, v in terms.items()}
    # the transfer rate straight from the definition: the volume upstream of the fixed section where the shoulder is now
    xs = s["x_shoulder"]
    direct = -rate(lambda tt: float(np.interp(xs, XG, shape(tt, kind)["v_cum"])), t) * UM3_MS
    head_volume = lambda tt: shape(tt, kind)["volume"] - shape(tt, kind)["v_up"]
    growth = d["volume"] * UM3_MS
    mean_area = s["a1"] + i * da                                    # um^2
    liquid_area = W * H - s["a2"]
    out = dict(t_ms=t, x_s=s["x_s"], x_shoulder=xs, w1=s["w1"], w2=s["w2"], a1=s["a1"], a2=s["a2"], shape_factor=i,
               shape_number=(1 - i) * da / mean_area, **terms, demand_sum=sum(terms.values()), demand_direct=direct,
               growth=growth, head_growth=rate(head_volume, t) * UM3_MS, shoulder_speed=d["x_s"], nose_speed=s["nose_speed"],
               steady_shape_speed=growth / UM3_MS / mean_area, head_volume_nL=head_volume(t) * 1e-6, delta_um=s["delta"],
               liquid_area=liquid_area, projected_area=float(np.sum(s["w"]) * DX))
    for q in INFLOWS:
        out[f"q_l_{q:g}"] = q - direct
        out[f"u_gap_{q:g}"] = (q - direct) * MLH / (liquid_area * 1e-12) * 1e3
    return out


def onset(times, demand, q):
    s = np.asarray(demand) - q
    if s[0] > 0:
        return 0.0
    i = np.where((s[:-1] <= 0) & (s[1:] > 0))[0]
    if len(i) == 0:
        return None
    i = i[0]
    return float(times[i] - s[i] * (times[i + 1] - times[i]) / (s[i + 1] - s[i]))


times = np.linspace(0.0, 4.5, 91)                                  # every 0.05 ms
series = {kind: [evaluate(float(t), kind) for t in times] for kind in ("full", "round", "elliptical")}
frames = {k: series["full"][int(round((k - 1) * 0.5 / 0.05))] for k in range(1, 11)}

# the liquid flow through the widest section in the reconstruction: mean velocity integrated from the velocity field on a fine
# line across the gaps (evidence/backflow_pinn.json, made for the report), against the model at the reconstruction's inflow
recon = json.load(open(sys.argv[2]))
pinn = {}
for k in range(1, 11):
    r = recon[str(k)]
    area = 2.0 * r["gap_um"] * H                                   # liquid cross-section at the shoulder, um^2
    to_flow = lambda u: u * 1e-3 * area * 1e-12 / MLH              # mm/s -> mL/h
    pinn[k] = dict(q_in=r["q_in"], u_field=r["pinn_mean_mm_s"], u_model=r["conservation_mm_s"], u_min=r["min_u"], u_max=r["max_u"],
                   q_l_field=to_flow(r["pinn_mean_mm_s"]), q_l_model=to_flow(r["conservation_mm_s"]))

# widths at fixed positions, straight from the traced frames
positions = (450.0, 550.0, 650.0, 750.0, 850.0)
widths = {f"{x:g}": [float(np.interp(x, XG, width(S[k]))) for k in range(10)] for x in positions}
passed = {f"{x:g}": [bool(frames[k + 1]["x_shoulder"] > x) for k in range(10)] for x in positions}

# heat: latent power of the measured growth against the floor area under the bubble
heat = {k: dict(latent_mW=RHO_V * H_LV * f["growth"] * MLH * 1e3, footprint_mm2=f["projected_area"] * 1e-6,
                flux_W_cm2=RHO_V * H_LV * f["growth"] * MLH / (f["projected_area"] * 1e-12) * 1e-4) for k, f in frames.items()}

onsets = {kind: {f"{q:g}": onset(times, [r["demand_direct"] for r in series[kind]], q) for q in INFLOWS} for kind in series}
out = dict(times=times.tolist(), series={kind: [{k: v for k, v in r.items()} for r in rows] for kind, rows in series.items()},
           frames={str(k): v for k, v in frames.items()}, pinn={str(k): v for k, v in pinn.items()}, widths=widths, passed=passed,
           heat={str(k): v for k, v in heat.items()}, onsets=onsets,
           boiling_number={f"{q:g}": {f"{qq:g}": qq * 1e4 / (RHO_L * 15.0 * MLH / (W * H * 1e-12) * H_LV) for qq in (2.0, 5.0)} for q in (15.0,)})
json.dump(out, open(sys.argv[3], "w"))

print("frame   t   x_s   w1    w2     I     Pi   taper  neck  head  root   sum  direct  growth  Ql15  ugap15  Ushoulder Unose  Usteady  Vhead")
for k, f in frames.items():
    print(f"{k:3d} {f['t_ms']:4.1f} {f['x_s']:6.0f} {f['w1']:5.0f} {f['w2']:5.1f} {f['shape_factor']:6.3f} {f['shape_number']:5.2f} {f['taper']:6.2f} {f['necking']:6.2f}"
          f" {f['head_widening']:5.2f} {f['root']:5.2f} {f['demand_sum']:6.2f} {f['demand_direct']:6.2f} {f['growth']:6.2f} {f['q_l_15']:6.2f} {f['u_gap_15']:6.0f}"
          f"  {f['shoulder_speed']:6.0f} {f['nose_speed']:6.0f} {f['steady_shape_speed']:6.0f}  {f['head_volume_nL']:5.2f}")
print("onset (ms):", onsets)
print("reconstruction: frame q_in  mean gap velocity from the field, from the outlines (mm/s), local min")
for k, p in pinn.items():
    print(f"{k:3d} {p['q_in']:6.2f} {p['u_field']:7.1f} {p['u_model']:7.1f} {p['u_min']:7.1f}")
d = np.array([p["u_field"] - p["u_model"] for p in pinn.values()])
print("difference: max", np.abs(d).max(), "rms", np.sqrt((d ** 2).mean()), "max flow difference (mL/h)", max(abs(p["q_l_field"] - p["q_l_model"]) for p in pinn.values()))
print("widths at fixed positions (um), frames 1..10; * = shoulder has passed")
for x in widths:
    print(x, " ".join(f"{w:5.0f}{'*' if p else ' '}" for w, p in zip(widths[x], passed[x])))
print("heat: frame latent mW, footprint mm2, flux W/cm2")
for k, h in heat.items():
    print(k, f"{h['latent_mW']:.2f} {h['footprint_mm2']:.4f} {h['flux_W_cm2']:.2f}")
print("sensitivity of Q_l (15 mL/h) to the cross-section:")
for kind in series:
    print(f"{kind:11s}", " ".join(f"{series[kind][int(round((k - 1) * 10))]['q_l_15']:6.2f}" for k in range(1, 11)))
print("film thickness (um):", [round(series['round'][int(round((k - 1) * 10))]['delta_um'], 2) for k in range(1, 11)])
print("boiling number at 15 mL/h for 2 and 5 W/cm2:", out["boiling_number"])

"""Model-free liquid flow beside the bubble from the traced outlines (mass conservation), Series-1-w300.

Q_l(x,t) = Q_in + dV_up/dt        (liquid volume flux through the section at x; the liquid consumed by evaporation upstream,
M_up/rho_l <= 0.11 mL/h, is dropped), with V_up(x,t) the vapour volume upstream of x (outline width times the 150 um depth).
The time spline runs through the eleven traced frames (frame 6 included, no start-up frames), so it is not the model's spline.
usage: backflow.py <outline.npz> <out.npz> <out.json>
"""
import json, sys
import numpy as np
from scipy.interpolate import CubicSpline

L, W, H = 300.0, 300.0, 150.0            # um
RHO = 13.39 / 1601.6
MLH = 1e-6 / 3600.0                      # m^3/s per mL/h
arc = np.load(sys.argv[1]); t_star, axis = arc["t_star"], float(arc["axis_star"])
S = np.stack([arc["stations"][..., 0] * L, (arc["stations"][..., 1] - axis) * L], -1)  # (11, 640, 2) um
T_MS = t_star * 1.5                       # t_ref = 1.5 ms; frame k at 0.5 (k-1) ms
spl = CubicSpline(T_MS, S, axis=0)        # cubic time spline through the eleven traced frames
XG = np.arange(200.0, 1760.0, 1.0)        # sections, um


def half_width(P):
    """Upper half-width h(x) on XG from one closed outline (stations 0..320 run nose apex -> root apex on the y>0 side)."""
    up = P[:321]; x, y = up[::-1, 0], np.abs(up[::-1, 1])
    keep = np.r_[True, np.diff(x) > 0]
    return np.interp(XG, x[keep], y[keep], left=0.0, right=0.0)


def state(t):
    P = spl(t); h = half_width(P)
    area = 2 * h * H                                   # vapour cross-section at x, um^2
    v_up = np.cumsum(area) * (XG[1] - XG[0])           # um^3 upstream of x
    return P, h, v_up


times = np.linspace(0.0, 4.5, 181)                    # frames 1 to 10, every 0.025 ms
d = 0.02
rows = []
QL_minus_Qin = np.zeros((len(times), len(XG))); HW = np.zeros_like(QL_minus_Qin)
for i, t in enumerate(times):
    P, h, v = state(t); _, _, vp = state(min(t + d, 5.0)); _, _, vm = state(max(t - d, 0.0))
    dv = (vp - vm) / (min(t + d, 5.0) - max(t - d, 0.0))        # um^3/ms
    dv_m3s = dv * 1e-18 / 1e-3
    QL_minus_Qin[i] = dv_m3s / MLH                  # mL/h, to be added to Q_in
    HW[i] = h
    nose = P[0, 0]; root = P[320, 0]                            # stations 0 and 320 are the nose and root apexes
    Pp = spl(t, 1); nose_speed = Pp[0, 0]                       # um/ms = mm/s
    j = int(np.argmax(h)); hmax = h[j]
    shoe = lambda Q: 0.5 * abs(np.dot(Q[:, 0], np.roll(Q[:, 1], -1)) - np.dot(Q[:, 1], np.roll(Q[:, 0], -1)))   # outline area, um^2
    vol = shoe(P) * H * 1e-18
    dvol = (shoe(spl(min(t + d, 5.0))) - shoe(spl(max(t - d, 0.0)))) * H * 1e-18 / ((min(t + d, 5.0) - max(t - d, 0.0)) * 1e-3)
    rows.append(dict(t_ms=float(t), nose_um=float(nose), root_um=float(root), nose_speed_mm_s=float(nose_speed), head_x_um=float(XG[j]),
                     head_halfwidth_um=float(hmax), gap_um=float(W / 2 - hmax), beta=float(2 * hmax / W),
                     volume_nL=float(vol * 1e12), growth_mL_h=float(dvol / MLH),
                     drain_at_head_mL_h=float(-QL_minus_Qin[i, j]), max_drain_mL_h=float((-QL_minus_Qin[i]).max()),
                     x_of_max_drain_um=float(XG[int(np.argmax(-QL_minus_Qin[i]))])))
# frame-to-frame averages straight from the traced frames (no time spline): interval k -> k+1
pairs = []
for k in range(10):
    h0, h1 = half_width(S[k]), half_width(S[k + 1])
    v0, v1 = np.cumsum(2 * h0 * H) * 1.0, np.cumsum(2 * h1 * H) * 1.0
    dv = (v1 - v0) * 1e-18 / 0.5e-3 / MLH           # mL/h
    hm = 0.5 * (h0 + h1); j = int(np.argmax(-dv))
    pairs.append(dict(frames=[k + 1, k + 2], t_ms=0.5 * k + 0.25, growth_mL_h=float(dv[-1]), max_drain_mL_h=float(-dv[j]), x_um=float(XG[j]),
                      nose_speed_mm_s=float((S[k + 1][:, 0].max() - S[k][:, 0].max()) / 0.5)))
np.savez_compressed(sys.argv[2], times=times, XG=XG, QL_minus_Qin=QL_minus_Qin, HW=HW)
json.dump({"rows": rows, "pairs": pairs}, open(sys.argv[3], "w"))
print("frame  t   nose  U_n  head_x  hw   gap  beta  V(nL) growth  drain@head  maxdrain  x_maxdrain")
for k in range(1, 11):
    r = rows[int(round((k - 1) * 0.5 / 0.025))]
    print(f"{k:3d} {r['t_ms']:4.2f} {r['nose_um']:6.0f} {r['nose_speed_mm_s']:5.0f} {r['head_x_um']:6.0f} {r['head_halfwidth_um']:5.1f} {r['gap_um']:5.1f} {r['beta']:.3f} {r['volume_nL']:5.2f} {r['growth_mL_h']:6.2f} {r['drain_at_head_mL_h']:7.2f} {r['max_drain_mL_h']:7.2f} {r['x_of_max_drain_um']:6.0f}")
print("pairs (no spline):")
for p in pairs: print(p)

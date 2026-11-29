"""Forecasts of the outline from its history, as reported: three rules, 1 to 3 frames ahead, all starting frames.

Rules, station by station, from frames 1..k only:
  spline : frame k advanced at the end slope of the cubic time spline (not-a-knot) through frames 1..k
  last   : the last frame-to-frame displacement repeated
  quad   : quadratic through frames k-2, k-1, k
Scores against the traced outline of the target frame: overlap (intersection over union on a 1 um grid), one-sided r.m.s. distance of the forecast
stations from the measured curve, nose error (positive: forecast ahead). Frame 11: scored upstream of x = 1624 um only; no nose error (its nose is
outside the image and its traced nose cap is an extrapolation).
usage: forecast_report.py <outline.npz> <out.json> <out.pkl>
"""
import json, pickle, sys
import numpy as np
from matplotlib.path import Path
from scipy.interpolate import CubicSpline

L = 300.0
arc = np.load(sys.argv[1]); t, axis = arc["t_star"], float(arc["axis_star"])
S = np.stack([arc["stations"][..., 0] * L, (arc["stations"][..., 1] - axis) * L], -1); dt = t[1] - t[0]
shoe = lambda Q: 0.5 * abs(np.dot(Q[:, 0], np.roll(Q[:, 1], -1)) - np.dot(Q[:, 1], np.roll(Q[:, 0], -1)))


def forecasts(k, n):
    past = S[:k]; c, b, a = past[-1], past[-2], past[-3]
    rate = CubicSpline(t[:k], past, axis=0)(t[k - 1], 1)
    return {"spline": c + n * dt * rate, "last": c + n * (c - b), "quad": c + n * (3 * c - 4 * b + a) / 2 + n * n * (c - 2 * b + a) / 2}, float(rate[0, 0] * dt / 0.5)


def overlap(a, b, x_to):
    X, Y = np.meshgrid(np.arange(150.5, x_to, 1.0), np.arange(-199.5, 200, 1.0)); q = np.c_[X.ravel(), Y.ravel()]
    A, B = Path(a).contains_points(q), Path(b).contains_points(q)
    return float((A & B).sum() / max((A | B).sum(), 1))


def edge_gap(a, b, x_to):
    dense = np.concatenate([b + (np.roll(b, -1, 0) - b) * f for f in np.linspace(0, 1, 8, endpoint=False)])
    a = a[a[:, 0] <= x_to]; d = np.sqrt(((a[:, None] - dense[None]) ** 2).sum(-1).min(1))
    return float(np.sqrt((d ** 2).mean())), float(d.max())


cases, shapes = [], {}
for k in range(3, 11):
    for n in (1, 2, 3):
        target = k + n
        if target > 11: continue
        view = 1624.0 if target == 11 else 1e9
        f, nose_speed = forecasts(k, n); real = S[target - 1]
        rec = {"known": k, "ahead": n, "target": target, "body_only": target == 11, "spline_nose_speed_mm_s": nose_speed}
        f["hold"] = S[k - 1]
        for name, P in f.items():
            g, gmax = edge_gap(P, real, view)
            rec[name] = {"overlap": overlap(P, real, min(view, 2100.0)), "edge_rms_um": g, "edge_max_um": gmax,
                         "nose_um": None if target == 11 else float(P[0, 0] - real[0, 0]), "area_ratio": None if target == 11 else float(shoe(P) / shoe(real))}
        cases.append(rec); shapes[(k, n)] = {"real": real, "view": view, **{m: f[m] for m in f}}
json.dump(cases, open(sys.argv[2], "w"), indent=1); pickle.dump(shapes, open(sys.argv[3], "wb"))
for rule in ("spline", "last", "quad"):
    print(rule)
    for n in (1, 2, 3):
        sel = [c for c in cases if c["ahead"] == n and not c["body_only"]]
        ov = [c[rule]["overlap"] for c in sel]; eg = [c[rule]["edge_rms_um"] for c in sel]; ns = [abs(c[rule]["nose_um"]) for c in sel]
        print(f"  {n} ahead, targets 4..10 ({len(sel)} cases): overlap mean {np.mean(ov):.3f} min {min(ov):.3f} | edge mean {np.mean(eg):.2f} max {max(eg):.2f} | |nose| mean {np.mean(ns):.1f} max {max(ns):.1f} | signed nose mean {np.mean([c[rule]['nose_um'] for c in sel]):+.1f}")
print("cases (spline): known target overlap edge nose area_ratio | last: overlap nose | quad: overlap nose | hold overlap")
for c in cases:
    s, l, q = c["spline"], c["last"], c["quad"]
    fmt = lambda v, p="+.1f": "n.a." if v is None else format(v, p)
    print(f"  {c['known']:2d} -> {c['target']:2d}: {s['overlap']:.3f} {s['edge_rms_um']:.1f} (max {s['edge_max_um']:.1f}) {fmt(s['nose_um'])} {fmt(s['area_ratio'], '.3f')} | {l['overlap']:.3f} {fmt(l['nose_um'])} | {q['overlap']:.3f} {fmt(q['nose_um'])} | {c['hold']['overlap']:.3f} | spline U_n {c['spline_nose_speed_mm_s']:.0f}")

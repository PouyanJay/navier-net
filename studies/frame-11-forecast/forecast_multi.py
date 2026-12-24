"""Forecast 1, 2 and 3 frames ahead from the cleaned outlines up to a last known frame, never reading the frames forecast.

usage: forecast_multi.py <outline.npz> <out.pkl>
Rules, station by station (640 stations round the traced outline), from frames 1..k:
  speed : frame k moved on at its speed there (rate of the time spline through frames 1..k), unchanged over the steps
  bend  : the speed keeps changing as it did over the last three frames (quadratic through frames k-2, k-1, k)
"""
import pickle, sys
import numpy as np
from matplotlib.path import Path
from scipy.interpolate import CubicSpline

L = 300.0
arc = np.load(sys.argv[1]); t, axis = arc["t_star"], float(arc["axis_star"])
S = np.stack([arc["stations"][..., 0] * L, (arc["stations"][..., 1] - axis) * L], -1)
dt = t[1] - t[0]


def forecasts(k, n):
    """Frame k+n from frames 1..k only."""
    past = S[:k]
    rate = CubicSpline(t[:k], past, axis=0)(t[k - 1], 1)
    a, b, c = past[-3], past[-2], past[-1]
    return {"speed": c + n * dt * rate, "bend": c + n * (3 * c - 4 * b + a) / 2 + n * n * (c - 2 * b + a) / 2}


def overlap(a, b, x_to):
    X, Y = np.meshgrid(np.arange(150, x_to, 2.0), np.arange(-200, 200, 2.0)); q = np.c_[X.ravel(), Y.ravel()]
    A, B = Path(a).contains_points(q), Path(b).contains_points(q)
    return float((A & B).sum() / max((A | B).sum(), 1))


def edge_gap(a, b, x_to):
    dense = np.concatenate([b + (np.roll(b, -1, 0) - b) * f for f in np.linspace(0, 1, 8, endpoint=False)])
    a = a[a[:, 0] <= x_to]
    return float(np.sqrt((((a[:, None] - dense[None]) ** 2).sum(-1).min(1)).mean()))


out = {}
for k in range(3, 11):          # last known frame
    for n in (1, 2, 3):         # frames ahead
        target = k + n
        if target > 11: continue
        view = 1624.0 if target == 11 else 1e9
        f = forecasts(k, n); real = S[target - 1]
        row = {"real": real, "view": view}
        for name, P in f.items():
            row[name] = (P, overlap(P, real, min(view, 2100.0)), edge_gap(P, real, view), float(P[:, 0].max() - real[:, 0].max()))
        out[(k, n)] = row
        print(f"known to {k:2d}, frame {target:2d} ({n} ahead) " + " | ".join(f"{m}: overlap {row[m][1]:.3f} gap {row[m][2]:5.1f} um nose {row[m][3]:+6.1f} um" for m in f))
for m in ("speed", "bend"):
    for n in (1, 2, 3):
        rows = [r[m] for (k, nn), r in out.items() if nn == n]
        print(f"{m} {n} ahead ({len(rows)} cases): overlap mean {np.mean([r[1] for r in rows]):.3f} min {min(r[1] for r in rows):.3f} | gap mean {np.mean([r[2] for r in rows]):.1f} max {max(r[2] for r in rows):.1f} um | nose mean abs {np.mean([abs(r[3]) for r in rows]):.1f} max {max(abs(r[3]) for r in rows):.1f} um")
pickle.dump(out, open(sys.argv[2], "wb"))

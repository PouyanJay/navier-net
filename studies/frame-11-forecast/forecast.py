"""Forecast a frame's outline from the cleaned outlines of the frames before it, never reading the frame itself.

usage: forecast.py <outline.npz> <out.pkl>
Rules, each applied station by station to the traced outline (640 stations round the curve):
  hold  : the last frame unchanged
  speed : the last frame moved on at its speed (the time spline through the earlier frames, its rate at the last one);
          the same rule naviernet's MeasuredOutline uses outside its frames
  bend  : the speed keeps changing as it did over the last three frames (3 P[k-1] - 3 P[k-2] + P[k-3])
Scored against the frame's own cleaned outline, which is read only after the forecast is made.
"""
import pickle, sys
import numpy as np
from matplotlib.path import Path
from scipy.interpolate import CubicSpline

L = 300.0
arc = np.load(sys.argv[1])
t, axis = arc["t_star"], float(arc["axis_star"])
S = np.stack([arc["stations"][..., 0] * L, (arc["stations"][..., 1] - axis) * L], -1)  # um, y from the centreline


def forecasts(k):
    """Frame k (1-based) from frames 1..k-1 only."""
    past, tp = S[: k - 1], t[: k - 1]
    dt = t[k - 1] - t[k - 2]
    rate = CubicSpline(tp, past, axis=0)(tp[-1], 1)
    return {"hold": past[-1], "speed": past[-1] + dt * rate, "bend": 3 * past[-1] - 3 * past[-2] + past[-3]}


def overlap(a, b, x_to):
    X, Y = np.meshgrid(np.arange(150, x_to, 2.0), np.arange(-200, 200, 2.0)); q = np.c_[X.ravel(), Y.ravel()]
    A, B = Path(a).contains_points(q), Path(b).contains_points(q)
    return float((A & B).sum() / max((A | B).sum(), 1))


def edge_gap(a, b, x_to):
    """RMS distance (um) from forecast stations inside the view to the real curve (dense)."""
    dense = np.concatenate([b + (np.roll(b, -1, 0) - b) * f for f in np.linspace(0, 1, 8, endpoint=False)])
    a = a[a[:, 0] <= x_to]
    d = np.sqrt(((a[:, None] - dense[None]) ** 2).sum(-1)).min(1)
    return float(np.sqrt((d ** 2).mean()))


out = {}
for k in range(4, 12):
    view = 1624.0 if k == 11 else 1e9  # frame 11: the image is clean up to 1,624 um; its nose tip is outside the picture
    f = forecasts(k)  # made before the frame is read
    real = S[k - 1]
    row = {"real": real, "view": view}
    for name, P in f.items():
        row[name] = (P, overlap(P, real, min(view, 2000.0)), edge_gap(P, real, view), float(P[:, 0].max() - real[:, 0].max()))
    out[k] = row
    print(f"frame {k:2d} " + " | ".join(f"{n}: overlap {row[n][1]:.3f} gap {row[n][2]:4.1f} um nose {row[n][3]:+6.1f} um" for n in f))
pickle.dump(out, open(sys.argv[2], "wb"))

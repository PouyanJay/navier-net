"""Does one law tied to the forced turnaround explain the edge mismatch at the head in every frame?

usage: head_law_test.py <out.pkl> <law ckpt> <label>=<ckpt>=<config dir> ...

The law tried: at each point of the edge, a share c of the pressure the outlines force on the liquid passing that
point goes to the third dimension. The forced pressure is read off the images and the set inflow alone
(mass conservation with the bubble filling the depth), in the nose's frame:

    liquid speed beside the bubble at x:  U(x) = (inflow * W + d/dt[bubble area behind x]) / (W - bubble width at x)
    liquid speed ahead of the nose:       U_a  = inflow + d/dt[bubble area] / W
    forced pressure:                      q(x) = 1/2 [ (U(x) - U_nose)^2 - (U_a - U_nose)^2 ]

One c for the whole run, fitted on the instants up to frame 9 (a free uniform shift per instant, as in the rebuild).
Frame 10 is then a blind test: its bubble is rebuilt from the mismatch less c q.
"""
import os, pickle, sys, tempfile
import numpy as np
import torch
from matplotlib.path import Path
from omegaconf import OmegaConf
from scipy.optimize import least_squares
from naviernet import training
from naviernet.models.depth_curve import DepthRootCurve
from naviernet.physics import depth_drain
from naviernet.physics.groups import compute_groups
from naviernet.physics.residuals import IN_PLANE_WEIGHT
from naviernet.utils.paths import RunPaths

out_path, law_ckpt = sys.argv[1], sys.argv[2]
law_values = torch.load(law_ckpt, map_location="cpu", weights_only=False)["model"]["depth_root.knot_values"]
FIT_TO_FRAME = float(os.environ.get("FIT_TO_FRAME", "9"))  # the law is fitted on the instants up to this frame
GAP_FLOOR = 1e-3


def load(ckpt, config_dir):
    cfg = OmegaConf.load(f"{config_dir}/.hydra/config.yaml")
    tmp = tempfile.mkdtemp()
    os.makedirs(f"{tmp}/checkpoints")
    os.symlink(os.path.abspath(ckpt), f"{tmp}/checkpoints/ckpt.pt")
    cfg.paths.root = "."; cfg.paths.output_dir = tmp; cfg.training.device = "cpu"
    model, data, _ = training.load_model(cfg, RunPaths.from_config(cfg)); model.eval()
    L = float(cfg.scales.L_ref_um)
    if model.depth_root is None:
        model.depth_drain = True
        model.depth_drain_ease = 0.0
        model.depth_drain_channel_width = float(cfg.experiment.channel_width_um) / L
        model.depth_root = DepthRootCurve(150.0 / L, 15)
        model.depth_root.bind_first_image(float(data.t[data.n_ghost]))
        model.depth_root.knot_values.copy_(law_values)
    model.depth_drain_tolerance = 5.0 / L
    return cfg, model, data


def rebuild(s, x, k, KPA):
    def walk(c, lam):
        ss = s * lam; n = len(ss); X = np.empty(n); Y = np.empty(n); psi = np.empty(n)
        X[0], Y[0], psi[0] = x[0], 0.0, np.pi / 2; kk = k + c / KPA; ds = np.diff(ss)
        psi[1:] = psi[0] + np.cumsum(0.5 * (kk[1:] + kk[:-1]) * ds); pm = 0.5 * (psi[1:] + psi[:-1])
        X[1:] = X[0] + np.cumsum(np.cos(pm) * ds); Y[1:] = np.cumsum(np.sin(pm) * ds)
        return X, Y
    best = None
    for c0 in (0.0, -3.0, 3.0):
        o = least_squares(lambda z: [walk(*z)[0][-1] - x[-1], walk(*z)[1][-1]], [c0, 1.0], bounds=([-40, 0.8], [40, 1.25]))
        if best is None or o.cost < best.cost: best = o
    return walk(*best.x)


def overlap(xa, ya, xb, yb):
    X, Y = np.meshgrid(np.linspace(100, 1900, 900), np.linspace(-300, 300, 300)); q = np.c_[X.ravel(), Y.ravel()]
    pa = Path(np.r_[np.c_[xa, ya], np.c_[xa[::-1], -ya[::-1]]]); pb = Path(np.r_[np.c_[xb, yb], np.c_[xb[::-1], -yb[::-1]]])
    A, B = pa.contains_points(q), pb.contains_points(q)
    return float((A & B).sum() / max((A | B).sum(), 1))


def profiles(model, g, view, times, n_body, n_cap, width, u_in):
    """Per instant, on the upper half from the nose tip to the root tip: x, height, arc length, the mismatch outside
    the root law, the forced pressure q, the length each sample stands for, whether it is in view (solver units)."""
    with torch.enable_grad():
        front = model.front(times, n_body, n_cap)
        split = depth_drain.depth_split(model, front, g, view)
    edges = depth_drain.half_edges(front, 0.0)
    at = edges.order.cpu()
    n_t = len(at) // 2
    rest = (split.kept + split.drained).detach().double().cpu()[at, 0]          # (2 n_t, n)
    speed = front.normal_speed.detach().double().cpu()[at, 0]
    kappa = front.kappa_par.detach().double().cpu()[at, 0]
    x, h = edges.points[..., 0], edges.points[..., 1]
    swept = speed * edges.cells                                                  # area per time each sample adds
    behind = torch.flip(torch.cumsum(torch.flip(swept, [1]), 1), [1])           # added at and behind each sample, per half
    behind = behind[:n_t] + behind[n_t:]                                         # both halves
    growth = swept.sum(dim=1); growth = growth[:n_t] + growth[n_t:]
    nose = 0.5 * (speed[:n_t, 0] / edges.normal[:n_t, 0, 0] + speed[n_t:, 0] / edges.normal[n_t:, 0, 0])
    bubble = h[:n_t] + h[n_t:]
    gaps = (width - bubble).clamp(min=GAP_FLOOR * width)
    beside = (u_in * width + behind) / gaps
    ahead = u_in + growth / width
    q = 0.5 * ((beside - nose[:, None]) ** 2 - (ahead[:, None] - nose[:, None]) ** 2)
    arc = torch.cat([torch.zeros(n_t, 1, dtype=torch.float64), torch.cumsum(edges.steps[:n_t], 1)], 1)
    return {"x": x[:n_t].numpy(), "h": h[:n_t].numpy(), "s": arc.numpy(), "rest": rest[:n_t].numpy(), "q": q.numpy(),
            "cells": edges.cells[:n_t].numpy(), "seen": (x[:n_t] <= view).numpy(), "kappa": kappa[:n_t].numpy(),
            "beside": beside.numpy(), "nose": nose.numpy(), "ahead": ahead.numpy()}


def fit_share(p, rows):
    """The one share c that best explains the mismatch as c q plus a free shift per instant, over the given instants,
    by length of edge in view; and the part of the mismatch's variation along the edge it explains."""
    num = den = tot = 0.0
    for i in rows:
        w = p["cells"][i] * p["seen"][i]
        m = p["rest"][i] - np.average(p["rest"][i], weights=w)
        f = p["q"][i] - np.average(p["q"][i], weights=w)
        num += (w * m * f).sum(); den += (w * f * f).sum(); tot += (w * m * m).sum()
    c = num / den
    return c, 1.0 - (tot - 2 * c * num + c * c * den) / tot


results = {}
for spec in sys.argv[3:]:
    label, ckpt, config_dir = spec.split("=")
    cfg, model, data = load(ckpt, config_dir)
    g = compute_groups(cfg); L = float(cfg.scales.L_ref_um); P = float(cfg.fluid.rho_l) * float(cfg.scales.U_ref) ** 2
    KPA = IN_PLANE_WEIGHT / g["We"] * P * L; view = float(data.domain.x_view); t_max = float(data.domain.t_max)
    width = float(cfg.experiment.channel_width_um) / L; u_in = float(g["u_inlet_star"])
    dense = torch.linspace(0.0, t_max, 91).reshape(-1, 1)                        # frame k at instant 9 (k - 1)
    p = profiles(model, g, view, dense, 128, 64, width, u_in)
    fit_rows = [i for i in range(91) if i <= 9 * (FIT_TO_FRAME - 1) + 1e-6]
    c, explained = fit_share(p, fit_rows)
    print(f"{label}: share c = {c:.3f} fitted on frames 1 to {FIT_TO_FRAME:g} (explains {100*explained:.0f}% of the mismatch's variation along the edge there)")
    per_frame = [fit_share(p, [9 * k])[0] for k in range(10)]
    print("   c fitted on each frame alone, frames 1 to 10: " + " ".join(f"{v:6.2f}" for v in per_frame))
    late = [fit_share(p, list(range(9 * a, 9 * b + 1))) for a, b in ((0, 5), (5, 7), (7, 8), (8, 9))]
    print("   c on frames 1-6, 6-8, 8-9, 9-10: " + " ".join(f"{v[0]:.2f} ({100*v[1]:.0f}%)" for v in late))
    frames = {}
    for k in range(1, 11):
        f = profiles(model, g, view, torch.tensor([[(k - 1) / 3]], dtype=torch.float32), 256, 129, width, u_in)
        x, h, s = f["x"][0] * L, f["h"][0] * L, f["s"][0] * L; h = h - h[0]
        kreal = f["kappa"][0] / L
        w = f["cells"][0] * f["seen"][0]
        row = {"real": (x, h), "q_Pa": f["q"][0] * P, "rest_Pa": f["rest"][0] * P}
        for name, share in (("none", 0.0), ("law", c)):
            left = np.where(f["seen"][0], (f["rest"][0] - share * f["q"][0]) * P, 0.0)
            X, Y = rebuild(s, x, kreal + left / KPA, KPA)
            m = left - np.average(left, weights=w)
            row[name] = (X, Y, overlap(X, Y, x, h)); row[name + "_rms_Pa"] = float(np.sqrt(np.average(m * m, weights=w)))
        row["q_max_Pa"] = float((f["q"][0] * P)[f["seen"][0]].max())
        frames[k] = row
    results[label] = {"c": c, "explained": explained, "frames": frames, "fit_to_frame": FIT_TO_FRAME}
    print("   overlap, 2D forces alone : " + " ".join(f"{frames[k]['none'][2]:5.2f}" for k in range(1, 11)))
    print("   overlap, with the law    : " + " ".join(f"{frames[k]['law'][2]:5.2f}" for k in range(1, 11)))
    print("   mismatch rms Pa, alone   : " + " ".join(f"{frames[k]['none_rms_Pa']:5.1f}" for k in range(1, 11)))
    print("   mismatch rms Pa, with law: " + " ".join(f"{frames[k]['law_rms_Pa']:5.1f}" for k in range(1, 11)))
    print("   largest forced pressure Pa: " + " ".join(f"{frames[k]['q_max_Pa']:5.0f}" for k in range(1, 11)), flush=True)
pickle.dump(results, open(out_path, "wb"))

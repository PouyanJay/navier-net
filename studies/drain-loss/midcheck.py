"""The split and the rebuild at 10 um, per frame, for a run's saved model.

usage: midcheck.py <label> <run dir> <fit|trained>
  fit:     the run was trained without the drain; the root curve is fitted to its pressure step (as in calibrate.py)
  trained: the run carries its own trained root curve
"""
import json
import sys

import numpy as np
import torch
from matplotlib.path import Path
from omegaconf import OmegaConf
from scipy.optimize import least_squares

from naviernet import training
from naviernet.models.depth_curve import VALUE_GAIN, DepthRootCurve
from naviernet.physics import depth_drain
from naviernet.physics.groups import compute_groups
from naviernet.physics.residuals import IN_PLANE_WEIGHT
from naviernet.utils.paths import RunPaths

label, run_dir, mode = sys.argv[1:4]
HERE = sys.argv[0].rsplit("/", 1)[0]
TOL_UM = 10.0
cfg = OmegaConf.load(f"{run_dir}/.hydra/config.yaml")
cfg.paths.root = "."
cfg.paths.output_dir = run_dir
cfg.training.device = "cpu"
model, data, _ = training.load_model(cfg, RunPaths.from_config(cfg))
model.eval()
g = compute_groups(cfg)
L = float(cfg.scales.L_ref_um)
P = float(cfg.fluid.rho_l) * float(cfg.scales.U_ref) ** 2
KPA = IN_PLANE_WEIGHT / g["We"] * P * L  # Pa per (1/um)
UN = P * (L * 1e-6) * g["H_star"] * (L * 1e-6) * 1e6
view = float(data.domain.x_view)
if mode == "fit":
    model.depth_drain = True
    model.depth_drain_price = 0.1
    model.depth_drain_tolerance = TOL_UM / L
    model.depth_root = DepthRootCurve(150.0 / L, 15)
    model.depth_root.bind_first_image(float(data.t[data.n_ghost]))
    t = torch.linspace(0.0, float(data.domain.t_max), 64).reshape(-1, 1)
    depth_drain.fit_root_curve(model, model.front(t, 64, 16), g, view)
assert abs(model.depth_drain_tolerance * L - TOL_UM) < 1e-6, model.depth_drain_tolerance * L
curve_pa = (VALUE_GAIN * model.depth_root.values.detach().double() * P).tolist()


def rebuild(s, x, k):
    def walk(c, lam):
        ss = s * lam
        n = len(ss)
        X = np.empty(n)
        Y = np.empty(n)
        psi = np.empty(n)
        X[0], Y[0], psi[0] = x[0], 0.0, np.pi / 2
        kk = k + c / KPA
        ds = np.diff(ss)
        psi[1:] = psi[0] + np.cumsum(0.5 * (kk[1:] + kk[:-1]) * ds)
        pm = 0.5 * (psi[1:] + psi[:-1])
        X[1:] = X[0] + np.cumsum(np.cos(pm) * ds)
        Y[1:] = np.cumsum(np.sin(pm) * ds)
        return X, Y

    best = None
    for c0 in (0.0, -3.0, 3.0):
        o = least_squares(
            lambda z: [walk(*z)[0][-1] - x[-1], walk(*z)[1][-1]],
            [c0, 1.0],
            bounds=([-40, 0.8], [40, 1.25]),
        )
        if best is None or o.cost < best.cost:
            best = o
    return walk(*best.x)


def overlap(xa, ya, xb, yb):
    X, Y = np.meshgrid(np.linspace(100, 1900, 900), np.linspace(-300, 300, 300))
    q = np.c_[X.ravel(), Y.ravel()]
    pa = Path(np.r_[np.c_[xa, ya], np.c_[xa[::-1], -ya[::-1]]])
    pb = Path(np.r_[np.c_[xb, yb], np.c_[xb[::-1], -yb[::-1]]])
    A, B = pa.contains_points(q), pb.contains_points(q)
    return (A & B).sum() / max((A | B).sum(), 1)


out = {"label": label, "root_curve_Pa": curve_pa, "frames": {}}
print(f"{label}: root curve, Pa at 0, 10, ... um from the root tip: " + " ".join(f"{v:.0f}" for v in curve_pa))
print("frame | overlap no drain -> drain | kept, drained, root uN | shares % | rest rms Pa | move um before -> after")
for k in range(1, 12):
    tk = torch.tensor([[(k - 1) / 3]], dtype=torch.float32)
    row = {}
    for name, tol in (("none", 1e9), ("drain", TOL_UM)):
        model.depth_drain_tolerance = tol / L
        with torch.enable_grad():
            f = model.front(tk, 256, 129)
            sp = depth_drain.depth_split(model, f, g, view)
        ed = depth_drain.half_edges(f, 0.0)
        o = ed.order[0]
        x = ed.points[0, :, 0].numpy() * L
        h = ed.points[0, :, 1].numpy() * L
        h = h - h[0]
        s = np.r_[0, np.cumsum(ed.steps[0].numpy())] * L
        kreal = f.kappa_par.detach()[o, 0].numpy() / L
        kept = sp.kept.detach()[o, 0].numpy() * P
        kept = np.where(x <= view * L, kept, 0.0)
        X, Y = rebuild(s, x, kreal + kept / KPA)
        forces = {n: v * UN for n, v in depth_drain.part_forces(sp).items()}
        rest = (sp.kept + sp.drained).detach()
        inside = (f.points[:, 0:1] <= view).to(rest.dtype) * (sp.lengths > 0).to(rest.dtype)
        w = sp.lengths * inside
        row[name] = {
            "overlap": float(overlap(X, Y, x, h)),
            "forces_uN": forces,
            "shares": depth_drain.force_shares(sp),
            "rest_rms_Pa": float(((rest**2 * w).sum() / w.sum()).sqrt()) * P,
            "move_before_um": float(sp.move_before.max()) * L,
            "move_after_um": float(sp.move_after.max()) * L,
        }
    model.depth_drain_tolerance = TOL_UM / L
    out["frames"][k] = row
    d, n = row["drain"], row["none"]
    fo, sh = d["forces_uN"], d["shares"]
    print(
        f"{k:2d} | {n['overlap']:.2f} -> {d['overlap']:.2f} | {fo['kept']:5.2f} {fo['drained']:5.2f} {fo['root']:5.2f} | "
        f"{100*sh['kept']:3.0f} {100*sh['drained']:3.0f} {100*sh['root']:3.0f} | {d['rest_rms_Pa']:5.1f} | "
        f"{d['move_before_um']:5.1f} -> {d['move_after_um']:4.1f}"
    )
json.dump(out, open(f"{HERE}/midcheck_{label}.json", "w"))

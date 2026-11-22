"""The outline each save's edge forces rebuild, frame by frame, with the root's law in place: once with nothing drained, once with the drained part taken out.

usage: probe_shapes.py <out.pkl> <law ckpt> <label>=<ckpt>=<config dir> ...
Same loading and the same rebuild as probe_eval.py; a save made without the flag is given the law of <law ckpt>.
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
TOL_UM = float(os.environ.get("TOL_UM", "10.0"))  # how far the bubble rebuilt from the kept forces may sit from the real one (RMS)
law_values = torch.load(law_ckpt, map_location="cpu", weights_only=False)["model"]["depth_root.knot_values"]


def load(ckpt, config_dir):
    cfg = OmegaConf.load(f"{config_dir}/.hydra/config.yaml")
    tmp = tempfile.mkdtemp()
    os.makedirs(f"{tmp}/checkpoints")
    os.symlink(os.path.abspath(ckpt), f"{tmp}/checkpoints/ckpt.pt")
    cfg.paths.root = "."; cfg.paths.output_dir = tmp; cfg.training.device = "cpu"
    model, data, state = training.load_model(cfg, RunPaths.from_config(cfg)); model.eval()
    L = float(cfg.scales.L_ref_um)
    if model.depth_root is None:
        model.depth_drain = True
        model.depth_drain_ease = 0.0  # a save made before the easing: nothing eased
        model.depth_drain_channel_width = float(cfg.experiment.channel_width_um) / L
        model.depth_root = DepthRootCurve(150.0 / L, 15)
        model.depth_root.bind_first_image(float(data.t[data.n_ghost]))
        model.depth_root.knot_values.copy_(law_values)
    # a save made with the flag is drawn with its own saved law (a head-law arm fits its root law after the head part)
    model.depth_drain_tolerance = TOL_UM / L
    return cfg, model, data, int(state["done"])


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
    return walk(*best.x) + (best,)


def overlap(xa, ya, xb, yb):
    X, Y = np.meshgrid(np.linspace(100, 1900, 900), np.linspace(-300, 300, 300)); q = np.c_[X.ravel(), Y.ravel()]
    pa = Path(np.r_[np.c_[xa, ya], np.c_[xa[::-1], -ya[::-1]]]); pb = Path(np.r_[np.c_[xb, yb], np.c_[xb[::-1], -yb[::-1]]])
    A, B = pa.contains_points(q), pb.contains_points(q)
    return float((A & B).sum() / max((A | B).sum(), 1))


shapes = {}
for spec in sys.argv[3:]:
    label, ckpt, config_dir = spec.split("=")
    cfg, model, data, done = load(ckpt, config_dir)
    g = compute_groups(cfg); L = float(cfg.scales.L_ref_um); P = float(cfg.fluid.rho_l) * float(cfg.scales.U_ref) ** 2
    KPA = IN_PLANE_WEIGHT / g["We"] * P * L; view = float(data.domain.x_view)
    rows = {}
    for k in range(1, 12):
        tk = torch.tensor([[(k - 1) / 3]], dtype=torch.float32)
        with torch.enable_grad():
            f = model.front(tk, 256, 129); sp = depth_drain.depth_split(model, f, g, view)
        ed = depth_drain.half_edges(f, 0.0); o = ed.order[0]
        x = ed.points[0, :, 0].numpy() * L; h = ed.points[0, :, 1].numpy() * L; h = h - h[0]
        s = np.r_[0, np.cumsum(ed.steps[0].numpy())] * L
        kreal = f.kappa_par.detach()[o, 0].numpy() / L
        # 2D forces alone (root law in): the head law's part is put back
        outside_the_law = np.where(x <= view * L, (sp.kept + sp.drained + getattr(sp, "head", 0.0)).detach()[o, 0].numpy() * P, 0.0)
        X, Y, fit = rebuild(s, x, kreal + outside_the_law / KPA, KPA)
        gap = float(np.hypot(X[-1] - x[-1], Y[-1]))
        rows[k] = {"real": (x, h), "none": (X, Y, overlap(X, Y, x, h)), "end_gap_um": gap, "closing": fit.x.tolist()}
        # the same walk with the drained part taken out: what is left for the 2D model to answer for
        kept = np.where(x <= view * L, sp.kept.detach()[o, 0].numpy() * P, 0.0)
        Xk, Yk, _ = rebuild(s, x, kreal + kept / KPA, KPA)
        rows[k]["drain"] = (Xk, Yk, overlap(Xk, Yk, x, h))
        # with the head law taken out, before any drain: the head law's own test
        with_law = np.where(x <= view * L, (sp.kept + sp.drained).detach()[o, 0].numpy() * P, 0.0)
        Xl, Yl, _ = rebuild(s, x, kreal + with_law / KPA, KPA)
        rows[k]["law"] = (Xl, Yl, overlap(Xl, Yl, x, h))
        rows[k]["drain_Pa"] = float(sp.needed.detach()) * P
    shapes[label] = {"step": done, "frames": rows}
    print(f"{label} (step {done})")
    print("   overlap   : " + " ".join(f"{rows[k]['none'][2]:5.2f}" for k in range(1, 12)))
    print("   head law in: " + " ".join(f"{rows[k]['law'][2]:5.2f}" for k in range(1, 12)))
    print("   after drain: " + " ".join(f"{rows[k]['drain'][2]:5.2f}" for k in range(1, 12)))
    print("   drain Pa   : " + " ".join(f"{rows[k]['drain_Pa']:5.2f}" for k in range(1, 12)))
    print("   end gap um: " + " ".join(f"{rows[k]['end_gap_um']:5.1f}" for k in range(1, 12)))
    print("   closing c : " + " ".join(f"{rows[k]['closing'][0]:5.1f}" for k in range(1, 12)))
    print("   closing l : " + " ".join(f"{rows[k]['closing'][1]:5.2f}" for k in range(1, 12)), flush=True)
pickle.dump(shapes, open(out_path, "wb"))

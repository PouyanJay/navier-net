"""Which shape tolerance of the solver's (linear) rebuild equals an overlap of 0.85 on the full rebuild? ghost10."""
import sys, json
run = sys.argv[1]; TOLS = [float(v) for v in sys.argv[2:]]
import numpy as np, torch
from scipy.optimize import least_squares
from matplotlib.path import Path
from omegaconf import OmegaConf
from naviernet import training
from naviernet.utils.paths import RunPaths
from naviernet.physics.groups import compute_groups
from naviernet.physics import depth_drain
from naviernet.physics.residuals import IN_PLANE_WEIGHT
from naviernet.models.depth_curve import DepthRootCurve
cfg = OmegaConf.load(f"outputs/{run}/.hydra/config.yaml"); cfg.paths.root = "."; cfg.training.device = "cpu"
model, data, _ = training.load_model(cfg, RunPaths.from_config(cfg)); model.eval()
g = compute_groups(cfg); L = float(cfg.scales.L_ref_um); P = float(cfg.fluid.rho_l)*float(cfg.scales.U_ref)**2
KPA = IN_PLANE_WEIGHT/g["We"]*P*L                     # Pa per (1/um)
model.depth_drain = True; model.depth_drain_price = 0.1; model.depth_drain_tolerance = 1.0
model.depth_root = DepthRootCurve(150.0/L, 15); model.depth_root.bind_first_image(float(data.t[data.n_ghost]))
view = float(data.domain.x_view)
t = torch.linspace(0.0, float(data.domain.t_max), 64).reshape(-1, 1)
depth_drain.fit_root_curve(model, model.front(t, 64, 16), g, view)
def rebuild(s, x, h, k):
    def wk(c, lam):
        ss = s*lam; n = len(ss); X = np.empty(n); Y = np.empty(n); psi = np.empty(n)
        X[0], Y[0], psi[0] = x[0], 0.0, np.pi/2; kk = k + c/KPA
        ds = np.diff(ss); psi[1:] = psi[0] + np.cumsum(0.5*(kk[1:]+kk[:-1])*ds); pm = 0.5*(psi[1:]+psi[:-1])
        X[1:] = X[0] + np.cumsum(np.cos(pm)*ds); Y[1:] = np.cumsum(np.sin(pm)*ds); return X, Y
    best = None
    for c0 in (0.0, -3.0, 3.0):
        o = least_squares(lambda z: [wk(*z)[0][-1]-x[-1], wk(*z)[1][-1]], [c0, 1.0], bounds=([-40, 0.8], [40, 1.25]))
        if best is None or o.cost < best.cost: best = o
    return wk(*best.x)
def iou(xa, ya, xb, yb):
    X, Y = np.meshgrid(np.linspace(100, 1900, 900), np.linspace(-300, 300, 300)); q = np.c_[X.ravel(), Y.ravel()]
    pa = Path(np.r_[np.c_[xa, ya], np.c_[xa[::-1], -ya[::-1]]]); pb = Path(np.r_[np.c_[xb, yb], np.c_[xb[::-1], -yb[::-1]]])
    A, B = pa.contains_points(q), pb.contains_points(q); return (A & B).sum()/max((A | B).sum(), 1)
out = {}
print("frame | " + " | ".join(f"tol {v} um" for v in ["none"] + TOLS) + "   (overlap, drained %)")
for k in range(1, 12):
    tk = torch.tensor([[(k-1)/3]], dtype=torch.float32); cells = []
    for tol in [1e9] + TOLS:
        model.depth_drain_tolerance = tol/L
        with torch.enable_grad():
            f = model.front(tk, 256, 129); sp = depth_drain.depth_split(model, f, g, view)
        ed = depth_drain.half_edges(f, 0.0); o = ed.order[0]
        x = ed.points[0, :, 0].numpy()*L; h = ed.points[0, :, 1].numpy()*L; h = h - h[0]
        s = np.r_[0, np.cumsum(ed.steps[0].numpy())]*L
        kreal = f.kappa_par.detach()[o, 0].numpy()/L
        kept = sp.kept.detach()[o, 0].numpy()*P
        kept = np.where(x <= view*L, kept, 0.0)
        X, Y = rebuild(s, x, h, kreal + kept/KPA)
        sh = depth_drain.force_shares(sp)
        cells.append((iou(X, Y, x, h), 100*sh["drained"], 100*sh["kept"], 100*sh["root"]))
    out[k] = cells
    print(f"{k:2d} | " + " | ".join(f"{c[0]:.2f} {c[1]:3.0f}%" for c in cells))
json.dump(out, open(f"{sys.argv[0].rsplit('/',1)[0]}/calibrate_{run}.json", "w"))

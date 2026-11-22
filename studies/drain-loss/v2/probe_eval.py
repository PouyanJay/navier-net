"""Score saved models on the split, all with the same root law.

usage: probe_eval.py <out.json> <law ckpt> <label>=<ckpt>=<config dir> ...
The law is read from <law ckpt> (a save made with model.depth_drain); a config without the flag gets it set by hand.
"""
import json, os, sys, tempfile
import numpy as np
import torch
from matplotlib.path import Path
from omegaconf import OmegaConf
from scipy.optimize import least_squares
from naviernet import training
from naviernet.models.depth_curve import DepthRootCurve
from naviernet.physics import depth_drain, registry
from naviernet.audit import audit_grid, residual_rms_on_grid
from naviernet.physics.groups import compute_groups
from naviernet.physics.residuals import IN_PLANE_WEIGHT, front_arc_lengths, root_cap_mask
from naviernet.utils.paths import RunPaths

out_path, law_ckpt = sys.argv[1], sys.argv[2]
law_values = torch.load(law_ckpt, map_location="cpu", weights_only=False)["model"]["depth_root.knot_values"]
TOL_UM = 10.0
REFIT_OLD = os.environ.get("REFIT_OLD") == "1"  # score a run without the flag with its own fit of the law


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
        if REFIT_OLD:
            # the old-loss arm gets what ghost11 got: its own fit of the law, made the way the trainer makes it
            times = torch.linspace(model.depth_root.starts_at, float(data.domain.t_max), 64).reshape(-1, 1)
            front = model.front(times, n_body=int(cfg.model.front_body_samples), n_cap=int(cfg.model.front_cap_samples))
            depth_drain.fit_root_curve(model, front, compute_groups(cfg), float(data.domain.x_view))
            P = float(cfg.fluid.rho_l) * float(cfg.scales.U_ref) ** 2
            print("   own law, Pa at 0, 10, ... um: " + " ".join(f"{v:.0f}" for v in (model.depth_root.knot_values.double() * P).tolist()))
        else:
            model.depth_root.knot_values.copy_(law_values)
    if not REFIT_OLD:
        pass  # a save made with the flag is scored with its own saved law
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
    return walk(*best.x)


def overlap(xa, ya, xb, yb):
    X, Y = np.meshgrid(np.linspace(100, 1900, 900), np.linspace(-300, 300, 300)); q = np.c_[X.ravel(), Y.ravel()]
    pa = Path(np.r_[np.c_[xa, ya], np.c_[xa[::-1], -ya[::-1]]]); pb = Path(np.r_[np.c_[xb, yb], np.c_[xb[::-1], -yb[::-1]]])
    A, B = pa.contains_points(q), pb.contains_points(q)
    return float((A & B).sum() / max((A | B).sum(), 1))


results = {}
for spec in sys.argv[3:]:
    label, ckpt, config_dir = spec.split("=")
    cfg, model, data, done = load(ckpt, config_dir)
    g = compute_groups(cfg); L = float(cfg.scales.L_ref_um); P = float(cfg.fluid.rho_l) * float(cfg.scales.U_ref) ** 2
    KPA = IN_PLANE_WEIGHT / g["We"] * P * L; UN = P * (L * 1e-6) * g["H_star"] * (L * 1e-6) * 1e6; view = float(data.domain.x_view)
    dense = torch.linspace(0.0, float(data.domain.t_max), 41).reshape(-1, 1)
    with torch.enable_grad():
        fd = model.front(dense, 64, 16); spd = depth_drain.depth_split(model, fd, g, view)
    w = front_arc_lengths(fd) * (~root_cap_mask(fd)).float() * (fd.points[:, 0:1] <= view).float()
    rest = (spd.kept + spd.drained + getattr(spd, "head", 0.0)).detach()  # edge error outside the root law, head law put back
    edd = depth_drain.half_edges(fd, 0.0)
    per_half = depth_drain.drain_size(spd.drained.double()[edd.order, 0], edd.cells) * P      # (2 x instants,), upper halves first
    per_instant = per_half.reshape(2, -1).mean(dim=0)
    early = dense[:, 0] <= 8.0 / 3.0 + 1e-6                                                  # up to frame 9
    rec = {"step": done, "drain_Pa_mean": float(spd.needed.detach()) * P, "plain_rule": float((rest**2 * w).sum() / w.sum()),
           "rest_rms_Pa": float(((rest**2 * w).sum() / w.sum()).sqrt()) * P, "frames": {},
           "drain_Pa_by_instant": per_instant.tolist(), "drain_Pa_to_frame9": float(per_instant[early].mean()),
           "drain_Pa_after_frame9": float(per_instant[~early].mean()),
           "moves_um": (spd.move_before.reshape(2, -1).max(dim=0).values * L).tolist()}
    for k in range(1, 12):
        tk = torch.tensor([[(k - 1) / 3]], dtype=torch.float32)
        with torch.enable_grad():
            f = model.front(tk, 256, 129); sp = depth_drain.depth_split(model, f, g, view)
        ed = depth_drain.half_edges(f, 0.0); o = ed.order[0]
        x = ed.points[0, :, 0].numpy() * L; h = ed.points[0, :, 1].numpy() * L; h = h - h[0]
        s = np.r_[0, np.cumsum(ed.steps[0].numpy())] * L
        kreal = f.kappa_par.detach()[o, 0].numpy() / L
        r = (sp.kept + sp.drained + getattr(sp, "head", 0.0)).detach()  # 2D forces alone, root law in
        r_law = (sp.kept + sp.drained).detach()  # with the head law taken out
        rest_o = np.where(x <= view * L, r[o, 0].numpy() * P, 0.0)
        X, Y = rebuild(s, x, kreal + rest_o / KPA, KPA)
        Xl, Yl = rebuild(s, x, kreal + np.where(x <= view * L, r_law[o, 0].numpy() * P, 0.0) / KPA, KPA)
        wk = front_arc_lengths(f) * (~root_cap_mask(f)).float() * (f.points[:, 0:1] <= view).float()
        forces = {n: v * UN for n, v in depth_drain.part_forces(sp).items()}
        rec["frames"][k] = {"drain_Pa": float(sp.needed.detach()) * P, "drained_uN": forces["drained"], "kept_uN": forces["kept"],
                            "move_um": float(sp.move_before.max()) * L, "rest_rms_Pa": float(((r**2 * wk).sum() / wk.sum()).sqrt()) * P,
                            "overlap": overlap(X, Y, x, h), "overlap_law": overlap(Xl, Yl, x, h)}
    equations = registry.collocation_equations(registry.enabled_equations(cfg.model.fields, **registry.flags_from(cfg.model)))
    grid = audit_grid(data, int(cfg.evaluation.audit_nx), int(cfg.evaluation.audit_ny))
    for k in range(1, 12):
        rms = residual_rms_on_grid(model, g, equations, grid, (k - 1) / 3)
        rec["frames"][k].update({"momentum": rms["brinkman"], "energy": rms["energy_liquid"], "div": rms["div"]})
    rec["momentum_mean"] = float(np.mean([rec["frames"][k]["momentum"] for k in range(1, 12)]))
    results[label] = rec
    fr = rec["frames"]
    print(f"{label} (step {done}): mean drain {rec['drain_Pa_mean']:.3f} Pa (to frame 9: {rec['drain_Pa_to_frame9']:.3f}, after: {rec['drain_Pa_after_frame9']:.2f}) | plain rule {1e3*rec['plain_rule']:.2f}e-3 | edge error {rec['rest_rms_Pa']:.2f} Pa | instants over 10 um, to frame 9: {int((torch.tensor(rec['moves_um'])[early] > 10.0).sum())} of {int(early.sum())}")
    print("   drain Pa  : " + " ".join(f"{fr[k]['drain_Pa']:5.2f}" for k in range(1, 12)))
    print("   drained uN: " + " ".join(f"{fr[k]['drained_uN']:5.2f}" for k in range(1, 12)))
    print("   move um   : " + " ".join(f"{fr[k]['move_um']:5.1f}" for k in range(1, 12)))
    print("   edge Pa   : " + " ".join(f"{fr[k]['rest_rms_Pa']:5.1f}" for k in range(1, 12)))
    print("   overlap   : " + " ".join(f"{fr[k]['overlap']:5.2f}" for k in range(1, 12)))
    print("   head law in: " + " ".join(f"{fr[k]['overlap_law']:5.2f}" for k in range(1, 12)))
    print("   momentum  : " + " ".join(f"{fr[k]['momentum']:5.3f}" for k in range(1, 12)) + f"   mean {rec['momentum_mean']:.4f}", flush=True)
json.dump(results, open(out_path, "w"))

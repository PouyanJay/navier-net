"""ghost15 at step 12,000: the pressure balance along the bubble's edge, frames 1 to 10, with the root law and the drained part.

Per frame, along the upper half edge from the root tip to the nose tip: arc length s (um), position, the capillary jump the measured shape
needs sigma*(kappa_total) (Pa), the jump the fields give p_v - p_l (Pa), and the mismatch's three parts (root law, drained, kept), in Pa.
Forces are the parts' sizes summed along both halves, times the depth (uN).
usage: eval_edge.py <out.npz> <out.json>
"""
import json, os, sys
import numpy as np
os.environ["TOL_UM"] = "5"
out_npz, out_json = sys.argv[1], sys.argv[2]
DL = "./studies/drain-loss"
CK, CD = f"{DL}/ghost15/step12000/ckpt_step12000.pt", f"{DL}/ghost15/step12000"
sys.argv = [sys.argv[0], "/dev/null", CK]
exec(open(f"{DL}/v2/probe_shapes.py").read().split("shapes = {}")[0])
from naviernet.physics.residuals import jump_total_curvature, _liquid_pressure, front_arc_lengths, root_cap_mask

cfg, model, data, done = load(CK, CD)
g = compute_groups(cfg); L = float(cfg.scales.L_ref_um); P = float(cfg.fluid.rho_l) * float(cfg.scales.U_ref) ** 2
UN = P * (L * 1e-6) * g["H_star"] * (L * 1e-6) * 1e6; view = float(data.domain.x_view)
store, summary = {}, {"P_Pa": P, "UN": UN, "We": g["We"], "frames": {}}
for k in range(1, 11):
    tk = torch.tensor([[(k - 1) / 3]], dtype=torch.float32)
    with torch.enable_grad():
        f = model.front(tk, 256, 129); sp = depth_drain.depth_split(model, f, g, view)
        kappa = jump_total_curvature(model, f, g); pl = _liquid_pressure(model, f, g); pv = model.p_vapor(f.points[:, 2:3])
    ed = depth_drain.half_edges(f, 0.0); o = ed.order[0]
    s = np.r_[0, np.cumsum(ed.steps[0].numpy())] * L
    col = lambda v: v.detach()[o, 0].numpy()
    store[f"{k}/s"] = s; store[f"{k}/x"] = ed.points[0, :, 0].numpy() * L; store[f"{k}/y"] = ed.points[0, :, 1].numpy() * L
    store[f"{k}/need"] = col(kappa) / g["We"] * P; store[f"{k}/have"] = col(pv - pl) * P
    for n, v in (("root", sp.root), ("drained", sp.drained), ("kept", sp.kept)): store[f"{k}/{n}"] = col(v) * P
    store[f"{k}/kappa_par"] = f.kappa_par.detach()[o, 0].numpy() / L
    wk = front_arc_lengths(f) * (~root_cap_mask(f)).float() * (f.points[:, 0:1] <= view).float()
    rms = lambda v: float(((v.detach() ** 2 * wk).sum() / wk.sum()).sqrt()) * P
    forces = {n: v * UN for n, v in depth_drain.part_forces(sp).items()}
    cap = float(((kappa.detach() / g["We"]).abs() * sp.lengths).sum()) * UN
    summary["frames"][k] = {"p_vap_Pa": float(pv.mean().detach()) * P, "capillary_uN": cap, **{f"{n}_uN": v for n, v in forces.items()},
                            "before_Pa": rms(sp.kept + sp.drained), "kept_Pa": rms(sp.kept), "drained_Pa": float(sp.needed.detach()) * P,
                            "mismatch_with_root_Pa": rms(sp.kept + sp.drained + sp.root), "need_min_max_Pa": [float(store[f"{k}/need"].min()), float(store[f"{k}/need"].max())]}
    print(k, {a: (round(b, 2) if not isinstance(b, list) else [round(c, 1) for c in b]) for a, b in summary["frames"][k].items()}, flush=True)
np.savez_compressed(out_npz, **store); json.dump(summary, open(out_json, "w"), indent=1)

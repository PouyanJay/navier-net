"""What the receding-meniscus coefficient changes in the evaluation of ghost15 at step 12,000.

The fields are the trained ones (coefficient 1.13 * 3^(2/3) = 2.35 in the rule they were trained against). The edge rule is evaluated
twice on them, with 2.35 and with 1.13, and the required jump, the mismatch, the drained part and the rebuilt shapes are compared.
usage: impact_receding.py <out.json>
"""
import json, os, sys
import numpy as np
os.environ["TOL_UM"] = "5"
out_json = sys.argv[1]
DL = "./studies/drain-loss"
CK, CD = f"{DL}/ghost15/step12000/ckpt_step12000.pt", f"{DL}/ghost15/step12000"
sys.argv = [sys.argv[0], "/dev/null", CK]
exec(open(f"{DL}/v2/probe_shapes.py").read().split("shapes = {}")[0])
from naviernet.physics import residuals
from naviernet.physics.residuals import jump_total_curvature, front_arc_lengths, root_cap_mask

cfg, model, data, done = load(CK, CD)
g = compute_groups(cfg); L = float(cfg.scales.L_ref_um); P = float(cfg.fluid.rho_l) * float(cfg.scales.U_ref) ** 2
KPA = IN_PLANE_WEIGHT / g["We"] * P * L; view = float(data.domain.x_view)
OLD, NEW = 1.13 * 3.0 ** (2.0 / 3.0), 1.13
res = {}
for name, coeff in (("old", OLD), ("new", NEW)):
    residuals.BRETHERTON_RECEDING_COEFF = coeff
    rows = {}
    for k in range(1, 11):
        tk = torch.tensor([[(k - 1) / 3]], dtype=torch.float32)
        with torch.enable_grad():
            f = model.front(tk, 256, 129); sp = depth_drain.depth_split(model, f, g, view)
            kappa = jump_total_curvature(model, f, g)
        ed = depth_drain.half_edges(f, 0.0); o = ed.order[0]
        x = ed.points[0, :, 0].numpy() * L; h = ed.points[0, :, 1].numpy() * L; h = h - h[0]
        s = np.r_[0, np.cumsum(ed.steps[0].numpy())] * L
        kreal = f.kappa_par.detach()[o, 0].numpy() / L
        wk = (front_arc_lengths(f) * (~root_cap_mask(f)).float() * (f.points[:, 0:1] <= view).float()).detach()
        rms = lambda v: float(((v.detach() ** 2 * wk).sum() / wk.sum()).sqrt()) * P
        before = np.where(x <= view * L, (sp.kept + sp.drained).detach()[o, 0].numpy() * P, 0.0)
        kept = np.where(x <= view * L, sp.kept.detach()[o, 0].numpy() * P, 0.0)
        X, Y, _ = rebuild(s, x, kreal + before / KPA, KPA); Xk, Yk, _ = rebuild(s, x, kreal + kept / KPA, KPA)
        rows[k] = {"need": (kappa.detach() / g["We"] * P), "w": wk, "before_Pa": rms(sp.kept + sp.drained), "kept_Pa": rms(sp.kept),
                   "drained_Pa": float(sp.needed.detach()) * P, "overlap_none": overlap(X, Y, x, h), "overlap_drain": overlap(Xk, Yk, x, h),
                   "drained_uN": depth_drain.part_forces(sp)["drained"] * P * (L * 1e-6) * g["H_star"] * (L * 1e-6) * 1e6 if "drained" in depth_drain.part_forces(sp) else None}
    res[name] = rows
out = {}
for k in range(1, 11):
    a, b = res["old"][k], res["new"][k]; w = a["w"]; d = (b["need"] - a["need"])
    share = float((w * (d.abs() > 1e-6).float()).sum() / w.sum())
    out[k] = {"need_change_rms_Pa": float(((d ** 2 * w).sum() / w.sum()).sqrt()), "need_change_max_Pa": float(d.abs().max()), "receding_share": share,
              **{f"{n}_{t}": r[n] for t, r in (("old", a), ("new", b)) for n in ("before_Pa", "kept_Pa", "drained_Pa", "overlap_none", "overlap_drain", "drained_uN")}}
    print(k, {n: (round(v, 3) if v is not None else None) for n, v in out[k].items()}, flush=True)
json.dump(out, open(out_json, "w"), indent=1)

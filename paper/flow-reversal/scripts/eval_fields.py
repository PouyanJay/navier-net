"""ghost15 at step 12,000: every field and every collocation residual on a fine grid over the camera's view, frames 1 to 10.

usage: eval_fields.py <out.npz>
Stored per frame k: alpha, u, v (units of U_ref), p_liq (liquid network, units of rho U_ref^2), p (blended), T (model.temperature, units of dT_ref
above saturation), s (source), p_vap, squared residual of each collocation equation, the front's points, and the inflow factor.
"""
import os, sys
import numpy as np
os.environ.setdefault("TOL_UM", "5")
out_npz = sys.argv[1]
DL = "./studies/drain-loss"
CK = os.environ.get("CKPT", f"{DL}/ghost15/step12000/ckpt_step12000.pt"); CD = os.environ.get("CFGDIR", f"{DL}/ghost15/step12000")
sys.argv = [sys.argv[0], "/dev/null", CK]
exec(open(f"{DL}/v2/probe_shapes.py").read().split("shapes = {}")[0])
from naviernet.physics import registry
from naviernet.audit import AuditGrid

cfg, model, data, done = load(CK, CD)
g = compute_groups(cfg)
NX, NY = int(os.environ.get("NX", 576)), int(os.environ.get("NY", 121))
y_center = 0.5 * (data.y_lo + data.y_hi); half = min(y_center - data.y_lo, data.y_hi - y_center)
xs = np.linspace(data.domain.x_min, data.domain.x_view, NX); ys = y_center + np.linspace(-half, half, NY)
equations = registry.collocation_equations(registry.enabled_equations(cfg.model.fields, **registry.flags_from(cfg.model)))
print("step", done, "equations", [e.id for e in equations], "groups", {k: float(v) for k, v in g.items() if np.isscalar(v)}, flush=True)
store = {"xs": xs, "ys": ys, "y_center": y_center, "x_view": float(data.domain.x_view), "x_max": float(data.domain.x_max), "y_lo": float(data.y_lo), "y_hi": float(data.y_hi)}
CH = 8192
for k in range(1, 11):
    t = (k - 1) / 3
    X, Y = np.meshgrid(xs, ys); pts = np.column_stack([X.ravel(), Y.ravel(), np.full(X.size, t)]).astype(np.float32)
    acc = {n: [] for n in ("alpha", "u", "v", "p_liq", "p", "T", "s")}; res = {e.id: [] for e in equations}
    for a in range(0, len(pts), CH):
        with torch.enable_grad():
            x = torch.tensor(pts[a:a + CH], requires_grad=True)
            u, v = model.velocity(x)
            vals = {"alpha": model.alpha(x), "u": u, "v": v, "p_liq": model.liquid_pressure(x), "p": model.pressure(x), "T": model.temperature(x), "s": model.source(x)}
            for n, val in vals.items(): acc[n].append(val.detach().numpy().ravel())
            ctx = registry.LossContext(model, x, groups=g)
            for e in equations: res[e.id].append(e.pointwise(ctx).detach().numpy().ravel())
    for n, parts in acc.items(): store[f"{k}/{n}"] = np.concatenate(parts).reshape(NY, NX)
    for n, parts in res.items(): store[f"{k}/res2_{n}"] = np.concatenate(parts).reshape(NY, NX)
    tk = torch.tensor([[t]], dtype=torch.float32)
    with torch.enable_grad():
        f = model.front(tk, 256, 129)
    store[f"{k}/front"] = f.points.detach().numpy()[:, :2]
    store[f"{k}/p_vap"] = float(model.p_vapor(tk).detach())
    store[f"{k}/inflow_factor"] = float(model.inflow_factor(tk).detach())
    print(f"frame {k}: p_vap {store[f'{k}/p_vap']:.3f} inflow {store[f'{k}/inflow_factor']:.4f} " + " ".join(f"{n} {np.sqrt(store[f'{k}/res2_{n}'].mean()):.4f}" for n in res), flush=True)
    np.savez_compressed(out_npz, **store)

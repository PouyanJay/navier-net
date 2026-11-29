"""ghost15 at step 12,000: the liquid momentum balance term by term, exactly as the trained residual forms it
(naviernet.physics.residuals.brinkman_residuals: sharp phases, liquid points only, the model's own velocity rate), frames 1 to 10.

Stored per frame, x and y components on the grid: pressure gradient, wall friction, in-plane viscous, unsteady inertia, convective inertia
(all moved to one side so that their sum is the residual), in units of rho U_ref^2 / L_ref. Also the energy equation's terms.
usage: eval_momentum.py <out.npz>
"""
import os, sys
import numpy as np
os.environ.setdefault("TOL_UM", "5")
out_npz = sys.argv[1]
DL = "./studies/drain-loss"
CK = os.environ.get("CKPT", f"{DL}/ghost15/step12000/ckpt_step12000.pt"); CD = os.environ.get("CFGDIR", f"{DL}/ghost15/step12000")
sys.argv = [sys.argv[0], "/dev/null", CK]
exec(open(f"{DL}/v2/probe_shapes.py").read().split("shapes = {}")[0])
from naviernet.physics import residuals as RS
from naviernet.physics.heating import wall_flux_ratio

cfg, model, data, done = load(CK, CD)
g = compute_groups(cfg)
NX, NY = 432, 109
xs = np.linspace(data.domain.x_min, data.domain.x_view, NX); ys = np.linspace(data.y_lo, data.y_hi, NY)[1:-1]
store = {"xs": xs, "ys": ys}; CH = 4096
names = ("px", "fx", "vx", "tx", "cx", "py", "fy", "vy", "ty", "cy", "liq", "e_t", "e_adv", "e_dif", "e_heat", "e_liq")
for k in range(1, 11):
    t = (k - 1) / 3
    X, Y = np.meshgrid(xs, ys); pts = np.column_stack([X.ravel(), Y.ravel(), np.full(X.size, t)]).astype(np.float32)
    acc = {n: [] for n in names}
    for a in range(0, len(pts), CH):
        with torch.enable_grad():
            x = torch.tensor(pts[a:a + CH], requires_grad=True)
            liq = model.liquid_side(x).float()[:, None]
            u, v = model.velocity(x)
            p_x, p_y, _ = RS.gradients(RS.liquid_pressure(model, x, None), x)
            u_x, u_y, u_t = RS.gradients(u, x); v_x, v_y, v_t = RS.gradients(v, x)
            u_t, v_t = model.velocity_rate(x, u_t, v_t)
            lap_u, lap_v = RS._laplacian(u, x), RS._laplacian(v, x)
            C = RS.DEPTH_PROFILE_CONVECTION
            vals = dict(px=p_x, fx=g["hele_shaw"] * u, vx=-lap_u / g["Re"], tx=u_t, cx=C * (u * u_x + v * u_y),
                        py=p_y, fy=g["hele_shaw"] * v, vy=-lap_v / g["Re"], ty=v_t, cy=C * (u * v_x + v * v_y), liq=liq)
            alpha = model.alpha(x); theta = model.temperature(x); t_x, t_y, t_t = RS.gradients(theta, x)
            vals.update(e_t=t_t, e_adv=u * t_x + v * t_y, e_dif=-RS._laplacian(theta, x) / g["Pe"], e_heat=-g["q_wall_star"] * wall_flux_ratio(x, g) * (1 - alpha), e_liq=1 - alpha)
            for n in names: acc[n].append(vals[n].detach().numpy().ravel())
    for n in names: store[f"{k}/{n}"] = np.concatenate(acc[n]).reshape(len(ys), NX).astype(np.float32)
    L_ = store[f"{k}/liq"] > 0.5
    rx = sum(store[f"{k}/{n}"] for n in ("px", "fx", "vx", "tx", "cx")); ry = sum(store[f"{k}/{n}"] for n in ("py", "fy", "vy", "ty", "cy"))
    sx = sum(np.abs(store[f"{k}/{n}"]) for n in ("px", "fx", "vx", "tx", "cx")); sy = sum(np.abs(store[f"{k}/{n}"]) for n in ("py", "fy", "vy", "ty", "cy"))
    r = np.hypot(rx, ry)[L_]; s = np.hypot(sx, sy)[L_]
    print(f"frame {k}: residual rms {np.sqrt((r**2).mean()):.4f}, terms rms {np.sqrt((s**2).mean()):.4f}, ratio {np.sqrt((r**2).mean())/np.sqrt((s**2).mean()):.3f}, median ratio {np.median(r/s):.3f} | "
          + " ".join(f"{n} {np.sqrt((store[f'{k}/{n}'][L_]**2).mean()):.3f}" for n in ("px", "fx", "vx", "tx", "cx")), flush=True)
    np.savez_compressed(out_npz, **store)

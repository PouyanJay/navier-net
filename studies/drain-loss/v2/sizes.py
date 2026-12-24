"""The new loss's two charges per frame on a saved model trained without the flag (law fitted here)."""
import sys
import torch
from omegaconf import OmegaConf
from naviernet import training
from naviernet.models.depth_curve import DepthRootCurve
from naviernet.physics import depth_drain
from naviernet.physics.groups import compute_groups
from naviernet.physics.residuals import front_arc_lengths, laplace_jump_residual, root_cap_mask
from naviernet.utils.paths import RunPaths

run_dir, price_Pa = sys.argv[1], float(sys.argv[2])
cfg = OmegaConf.load(f"{run_dir}/.hydra/config.yaml")
cfg.paths.root = "."; cfg.paths.output_dir = run_dir; cfg.training.device = "cpu"
model, data, _ = training.load_model(cfg, RunPaths.from_config(cfg)); model.eval()
g = compute_groups(cfg); L = float(cfg.scales.L_ref_um); P = float(cfg.fluid.rho_l) * float(cfg.scales.U_ref) ** 2
view = float(data.domain.x_view)
model.depth_drain = True; model.depth_drain_tolerance = 10.0 / L; model.depth_drain_price = price_Pa / P
model.depth_root = DepthRootCurve(150.0 / L, 15); model.depth_root.bind_first_image(float(data.t[data.n_ghost]))
t = torch.linspace(0.0, float(data.domain.t_max), 64).reshape(-1, 1)
depth_drain.fit_root_curve(model, model.front(t, 64, 16), g, view)
print("law, Pa:", " ".join(f"{v*P:.0f}" for v in model.depth_root.knot_values.tolist()))
print("frame | old plain | new plain | second charge | drain size Pa | (loss units x 1e3, before the weight)")
tot = [0, 0, 0]
for k in range(1, 12):
    tk = torch.tensor([[(k - 1) / 3]], dtype=torch.float32)
    with torch.enable_grad():
        f = model.front(tk, 64, 16)
        sp = depth_drain.depth_split(model, f, g, view)
        m = laplace_jump_residual(model, f, g)
    w = front_arc_lengths(f) * (~root_cap_mask(f)).float() * (f.points[:, 0:1] <= view).float()
    old = float((m.detach() ** 2 * w).sum() / w.sum()); new = float(((sp.kept + sp.drained).detach() ** 2 * w).sum() / w.sum())
    second = 2 * model.depth_drain_price * float(sp.needed.detach())
    tot = [tot[0] + old, tot[1] + new, tot[2] + second]
    print(f"{k:2d} | {1e3*old:7.2f} | {1e3*new:7.2f} | {1e3*second:7.2f} | {float(sp.needed.detach())*P:5.2f}")
print("mean over frames:", " ".join(f"{1e3*v/11:.2f}" for v in tot))

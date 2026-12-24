import sys, json
S95, N8a, run = sys.argv[1], sys.argv[2], sys.argv[3]
import numpy as np, torch
from omegaconf import OmegaConf
from naviernet import training
from naviernet.utils.paths import RunPaths
from naviernet.physics.groups import compute_groups
from naviernet.physics import depth_drain
from naviernet.physics.residuals import laplace_jump_residual
from naviernet.models.depth_curve import DepthRootCurve
cfg = OmegaConf.load(f"outputs/{run}/.hydra/config.yaml"); cfg.paths.root = "."; cfg.training.device = "cpu"
model, data, _ = training.load_model(cfg, RunPaths.from_config(cfg)); model.eval()
g = compute_groups(cfg)
L = float(cfg.scales.L_ref_um); P = float(cfg.fluid.rho_l)*float(cfg.scales.U_ref)**2
model.depth_drain = True; model.depth_drain_tolerance = 12.0/L; model.depth_drain_price = 0.1
model.depth_root = DepthRootCurve(150.0/L, 15); model.depth_root.bind_first_image(float(data.t[data.n_ghost]))
view = float(data.domain.x_view)
t = torch.linspace(model.depth_root.starts_at, float(data.domain.t_max), 64).reshape(-1, 1)
depth_drain.fit_root_curve(model, model.front(t, 64, 16), g, view)
print("view x (um)", view*L, " t_max", float(data.domain.t_max))
E = json.load(open(f"{S95}/edge_{run}.json"))
for k in range(1, 12):
    tk = torch.tensor([[(k-1)/3]], dtype=torch.float32)
    with torch.enable_grad():
        f = model.front(tk, 256, 128); sp = depth_drain.depth_split(model, f, g, view)
        mis = laplace_jump_residual(model, f, g).detach()
    ed = depth_drain.half_edges(f, 0.0); o = ed.order
    m = mis[o, 0].numpy()*P; rest = (mis - sp.root.detach())[o, 0].numpy()*P
    w = ed.cells.numpy()
    rms = lambda a, i: float(np.sqrt((w[i]*a[i]**2).sum()/w[i].sum()))
    x = ed.points[..., 0].numpy()*L
    off = E[str(k)]; od = np.array(off["dem"]) - np.array(off["fit"])
    print(f"f{k:2d} move before up/lo {L*float(sp.move_before[0]):6.1f} {L*float(sp.move_before[1]):6.1f} | mismatch rms Pa up/lo {rms(m,0):5.1f} {rms(m,1):5.1f} | after root curve {rms(rest,0):5.1f} {rms(rest,1):5.1f} | offline mismatch rms (with stress) {np.sqrt(np.mean(od**2)):5.1f} | nose x {x[0,0]:6.0f} out of view pts {(x[0]>view*L).sum()}")

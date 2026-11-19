"""Free check of the solver's drain split against the offline smallest-drain numbers, on ghost10's saved model."""
import sys, json
S95, N8a, run = sys.argv[1], sys.argv[2], sys.argv[3]
sys.path.insert(0, S95)
import numpy as np, torch
from omegaconf import OmegaConf
from naviernet import training
from naviernet.utils.paths import RunPaths
from naviernet.physics.groups import compute_groups
from naviernet.physics import depth_drain
from naviernet.models.depth_curve import DepthRootCurve

cfg = OmegaConf.load(f"outputs/{run}/.hydra/config.yaml"); cfg.paths.root = "."; cfg.training.device = "cpu"
model, data, _ = training.load_model(cfg, RunPaths.from_config(cfg)); model.eval()
g = compute_groups(cfg)
L = float(cfg.scales.L_ref_um); P = float(cfg.fluid.rho_l)*float(cfg.scales.U_ref)**2
model.depth_drain = True; model.depth_drain_tolerance = float(sys.argv[4])/L; model.depth_drain_price = 0.1
model.depth_root = DepthRootCurve(150.0/L, 15); model.depth_root.bind_first_image(float(data.t[data.n_ghost]))
view = float(data.domain.x_view)
t = torch.linspace(model.depth_root.starts_at, float(data.domain.t_max), 64).reshape(-1, 1)
depth_drain.fit_root_curve(model, model.front(t, 64, 16), g, view)
xi = torch.linspace(0, 150/L, 16).reshape(-1, 1)
print("root curve (Pa) at 0..150 um:", np.round((model.depth_root(xi).detach().numpy().ravel()*P), 0).tolist())
OFF = json.load(open(f"{N8a}/drainloss/min_drain_ghost10_0.85.json"))
print("frame | kept / drained / root % (solver, audit sampling) | same at training sampling | move before -> after um | offline kept/drained/root")
for k in range(1, 12):
    tk = torch.tensor([[(k-1)/3]], dtype=torch.float32)
    rows = []
    for nb, nc in ((256, 128), (64, 16)):
        with torch.enable_grad():
            sp = depth_drain.depth_split(model, model.front(tk, nb, nc), g, view)
        sh = depth_drain.force_shares(sp); rows.append((sh, sp))
    o = OFF[str(k)]; tot = o["force_e"] + o["force_root"]
    off = (100*(o["force_e"]-o["force_delta"])/tot, 100*o["force_delta"]/tot, 100*o["force_root"]/tot)
    a, b = rows
    print(f"{k:2d} | {100*a[0]['kept']:3.0f} / {100*a[0]['drained']:3.0f} / {100*a[0]['root']:3.0f} | {100*b[0]['kept']:3.0f} / {100*b[0]['drained']:3.0f} / {100*b[0]['root']:3.0f} | {L*float(a[1].move_before.max()):5.1f} -> {L*float(a[1].move_after.max()):5.1f} | {off[0]:3.0f} / {off[1]:3.0f} / {off[2]:3.0f}")

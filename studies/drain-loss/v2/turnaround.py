"""The pressure the outlines force on the liquid as it turns around the head, per frame, from the images alone.

usage: turnaround.py <ckpt> <config dir>
Mass conservation at the set inflow with the bubble filling the depth: the liquid ahead of the nose moves at
(inflow + the bubble's growth) / channel width; what the head sweeps beyond that goes through the gaps beside it.
In the nose's frame the liquid speeds up from w_ahead to w_gap: the pressure that takes is (w_gap^2 - w_ahead^2) / 2.
"""
import os, sys, tempfile
import numpy as np
import torch
from omegaconf import OmegaConf
from naviernet import training
from naviernet.physics import depth_drain
from naviernet.physics.groups import compute_groups
from naviernet.physics.residuals import IN_PLANE_WEIGHT
from naviernet.utils.paths import RunPaths

ckpt, config_dir = sys.argv[1], sys.argv[2]
cfg = OmegaConf.load(f"{config_dir}/.hydra/config.yaml")
tmp = tempfile.mkdtemp(); os.makedirs(f"{tmp}/checkpoints"); os.symlink(os.path.abspath(ckpt), f"{tmp}/checkpoints/ckpt.pt")
cfg.paths.root = "."; cfg.paths.output_dir = tmp; cfg.training.device = "cpu"
model, data, _ = training.load_model(cfg, RunPaths.from_config(cfg)); model.eval()
g = compute_groups(cfg); L = float(cfg.scales.L_ref_um); U = float(cfg.scales.U_ref); P = float(cfg.fluid.rho_l) * U**2
width = model.wall_span[1] - model.wall_span[0]
u_in = float(g["u_inlet_star"])
stiffness = IN_PLANE_WEIGHT / g["We"]
print(f"channel width {width*L:.0f} um, inlet {u_in*U:.4f} m/s, pressure unit {P:.1f} Pa, view ends at {float(data.domain.x_view)*L:.0f} um, t_max {float(data.domain.t_max):.3f}")
print("frame | nose x um | nose m/s | growth mL/h | half width um | ahead m/s | gap m/s | turnaround Pa | head capillary Pa | ratio")
for k in np.arange(1, 11.01, 0.5):
    t = torch.tensor([[(k - 1) / 3]], dtype=torch.float32)
    with torch.enable_grad():
        f = model.front(t, 256, 129)
    e = depth_drain.half_edges(f, 0.0)
    vn = f.normal_speed.detach().double()[e.order.cpu(), 0]                 # (2, n)
    growth = float((vn * e.cells).sum())                                    # area per time, both halves
    nose = float((vn[:, 0] / e.normal[:, 0, 0]).mean())
    half = float(e.points[..., 1].max(dim=1).values.mean())
    ahead = u_in + growth / width
    gap = (ahead * width - nose * 2 * half) / (width - 2 * half)
    q = 0.5 * abs((gap - nose) ** 2 - (ahead - nose) ** 2)
    cap = stiffness / half
    H = float(cfg.experiment.channel_height_um) * 1e-6
    print(f"{k:5.1f} | {float(e.points[:, 0, 0].mean())*L:6.0f} | {nose*U:6.3f} | {growth*U*(L*1e-6)*H*3.6e9:6.1f} | {half*L:6.1f} | {ahead*U:6.3f} | {gap*U:+6.3f} | {q*P:7.1f} | {cap*P:6.1f} | {q/cap:5.2f}")

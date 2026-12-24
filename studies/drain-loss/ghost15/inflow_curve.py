"""The inflow a save with model.unsteady_inflow has learned, at each frame, in mL/h.

usage: inflow_curve.py <ckpt> <run folder holding .hydra/config.yaml> [<out.json>]
"""

import json
import os
import sys
import tempfile

import torch
from omegaconf import OmegaConf

from naviernet import training
from naviernet.utils.paths import RunPaths

ckpt, run_dir = sys.argv[1], sys.argv[2]
cfg = OmegaConf.load(f"{run_dir}/.hydra/config.yaml")
tmp = tempfile.mkdtemp()
os.makedirs(f"{tmp}/checkpoints")
os.symlink(os.path.abspath(ckpt), f"{tmp}/checkpoints/ckpt.pt")
cfg.paths.root = "."
cfg.paths.output_dir = tmp
cfg.training.device = "cpu"
model, data, state = training.load_model(cfg, RunPaths.from_config(cfg))
set_rate = float(cfg.experiment.flow_rate_mL_hr)
frames = torch.as_tensor(data.t[data.n_ghost :], dtype=torch.float32).reshape(-1, 1)
with torch.no_grad():
    rate = (model.inflow_factor(frames)[:, 0].double() * set_rate).tolist()
    window = torch.linspace(float(data.t[data.n_ghost]), float(data.t[-1]), 200).reshape(-1, 1)
    fine = (model.inflow_factor(window)[:, 0].double() * set_rate).tolist()
print(f"step {int(state['done'])}: inflow mL/h at frames 1 to {len(rate)}")
print("   " + " ".join(f"{v:6.2f}" for v in rate))
print(f"   lowest {min(fine):.2f}, highest {max(fine):.2f} over the imaged window")
if len(sys.argv) > 3:
    with open(sys.argv[3], "w") as out:
        json.dump({"step": int(state["done"]), "frames_mL_h": rate, "window_mL_h": fine}, out, indent=2)

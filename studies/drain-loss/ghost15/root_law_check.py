"""The root law ghost15's part 2 would fit, against the one ghost14 held.

usage: root_law_check.py <save to fit on> [<save holding the reference law>]

Fits the law to the save's own pressure step exactly as the trainer does when
model.depth_drain switches on (training._fit_root_law, part 2's settings), and
prints it in Pa every 10 um from the root tip next to the reference law
(default: ghost14's step-10,000 save, which holds the law fitted on ghost10's
step 8,000). Writes root_law_check.json beside this script.
"""

import json
import os
import sys
import tempfile
from pathlib import Path

import torch
from hydra import compose, initialize_config_dir

from naviernet import training
from naviernet.config import register_configs
from naviernet.physics.groups import compute_groups
from naviernet.utils.paths import RunPaths

HERE = Path(__file__).resolve().parent
REPO = Path(".")
REFERENCE = HERE.parent / "ghost14_mid" / "ckpt_step10000.pt"

save = Path(sys.argv[1]).resolve()
reference = Path(sys.argv[2]).resolve() if len(sys.argv) > 2 else REFERENCE

tmp = tempfile.mkdtemp()
os.makedirs(f"{tmp}/checkpoints")
# A save made before the drain has no root law; it gets a placeholder the fit below replaces.
saved = torch.load(save, map_location="cpu", weights_only=False)
saved["model"].setdefault("depth_root.knot_values", torch.zeros(15))
torch.save(saved, f"{tmp}/checkpoints/ckpt.pt")
register_configs()
overrides = (HERE / "overrides_part2.txt").read_text().split()
with initialize_config_dir(config_dir=str(REPO / "configs"), version_base="1.3"):
    cfg = compose(
        config_name="config",
        overrides=[
            "dataset=Series-1-w300",
            "model=trusted",
            "training=trusted",
            *overrides,
            f"paths.root={REPO}",
            f"paths.output_dir={tmp}",
            "training.device=cpu",
        ],
    )
model, data, state = training.load_model(cfg, RunPaths.from_config(cfg))
model.eval()
training._fit_root_law(cfg, model, data, compute_groups(cfg), torch.device("cpu"))

pascal = float(cfg.fluid.rho_l) * float(cfg.scales.U_ref) ** 2
fitted = (model.depth_root.knot_values.double() * pascal).tolist()
held = torch.load(reference, map_location="cpu", weights_only=False)["model"]
held = (held["depth_root.knot_values"].double() * pascal).tolist()
reach_um = float(cfg.model.depth_root_reach_um)
spacing = reach_um / (len(fitted) - 1)

print(f"save fitted on: {save} (step {int(state['done'])})")
print(f"reference law:  {reference}")
print(" um from root tip:  " + " ".join(f"{i * spacing:5.0f}" for i in range(len(fitted))))
print(" fitted, Pa:        " + " ".join(f"{v:5.0f}" for v in fitted))
print(" ghost14 held, Pa:  " + " ".join(f"{v:5.0f}" for v in held))
print(" difference, Pa:    " + " ".join(f"{a - b:5.0f}" for a, b in zip(fitted, held, strict=True)))
gap = max(abs(a - b) for a, b in zip(fitted, held, strict=True))
print(f" largest difference {gap:.0f} Pa, at the root tip {fitted[0] - held[0]:+.0f} Pa")
(HERE / "root_law_check.json").write_text(
    json.dumps(
        {
            "save": str(save),
            "step": int(state["done"]),
            "reference": str(reference),
            "um": [i * spacing for i in range(len(fitted))],
            "fitted_Pa": fitted,
            "held_Pa": held,
        },
        indent=2,
    )
)

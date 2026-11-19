import sys, torch
from omegaconf import OmegaConf
from naviernet import training
from naviernet.audit import depth_drain_record
from naviernet.utils.paths import RunPaths
from naviernet.physics.groups import compute_groups
run = sys.argv[1]
cfg = OmegaConf.load(f"outputs/{run}/.hydra/config.yaml"); cfg.paths.root = "."; cfg.training.device = "cpu"
model, data, _ = training.load_model(cfg, RunPaths.from_config(cfg)); model.eval()
g = compute_groups(cfg)
print("ghost frame:", depth_drain_record(model, g, float(data.t[0]), float(data.domain.x_view)))
print("frame | kept / drained / root % | forces uN kept, drained, root | edge move um: undrained -> drained")
for row in data.image_rows() if callable(getattr(data, "image_rows", None)) else range(data.n_ghost, len(data.t)):
    r = depth_drain_record(model, g, float(data.t[row]), float(data.domain.x_view))
    print(f"{int(data.frame_numbers[row]):3d} t*={float(data.t[row]):5.2f} | {100*r['kept_share']:3.0f} / {100*r['drained_share']:3.0f} / {100*r['root_share']:3.0f} | {r['kept_force_uN']:5.2f} {r['drained_force_uN']:5.2f} {r['root_force_uN']:5.2f} | {r['edge_move_undrained_um']:6.1f} -> {r['edge_move_um']:5.1f}")

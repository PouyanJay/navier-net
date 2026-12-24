"""The drain's size and the price share at many instants through the imaged window, per save.

usage: drain_in_time.py <out.json> <law ckpt> <label>=<ckpt>=<config dir> ...
TOL_UM in the environment sets the shape tolerance (default 5). Same loading as probe_shapes.py.
Each save gets: t_ms, drain_Pa (mean of the two halves), price_share and turnaround_Pa, one value per instant.
"""
import json, os, sys, tempfile
import torch
from omegaconf import OmegaConf
from naviernet import training
from naviernet.models.depth_curve import DepthRootCurve
from naviernet.physics import depth_drain
from naviernet.physics.groups import compute_groups
from naviernet.utils.paths import RunPaths

out_path, law_ckpt = sys.argv[1], sys.argv[2]
TOL_UM = float(os.environ.get("TOL_UM", "5.0"))
INSTANTS = 91  # frame k sits at instant 9 (k - 1): every frame of 1 to 11 is one of them
law_values = torch.load(law_ckpt, map_location="cpu", weights_only=False)["model"]["depth_root.knot_values"]


def load(ckpt, config_dir):
    cfg = OmegaConf.load(f"{config_dir}/.hydra/config.yaml")
    tmp = tempfile.mkdtemp()
    os.makedirs(f"{tmp}/checkpoints")
    os.symlink(os.path.abspath(ckpt), f"{tmp}/checkpoints/ckpt.pt")
    cfg.paths.root = "."; cfg.paths.output_dir = tmp; cfg.training.device = "cpu"
    model, data, _ = training.load_model(cfg, RunPaths.from_config(cfg)); model.eval()
    L = float(cfg.scales.L_ref_um)
    if model.depth_root is None:
        model.depth_drain = True
        model.depth_drain_ease = 0.0  # a save made before the easing: nothing eased
        model.depth_drain_channel_width = float(cfg.experiment.channel_width_um) / L
        model.depth_root = DepthRootCurve(150.0 / L, 15)
        model.depth_root.bind_first_image(float(data.t[data.n_ghost]))
        model.depth_root.knot_values.copy_(law_values)
    model.depth_drain_tolerance = TOL_UM / L
    return cfg, model, data


results = {}
for spec in sys.argv[3:]:
    label, ckpt, config_dir = spec.split("=")
    cfg, model, data = load(ckpt, config_dir)
    g = compute_groups(cfg); P = float(cfg.fluid.rho_l) * float(cfg.scales.U_ref) ** 2
    t_max = float(data.domain.t_max)
    times = torch.linspace(0.0, t_max, INSTANTS).reshape(-1, 1)
    with torch.enable_grad():
        front = model.front(times, 128, 64)
        split = depth_drain.depth_split(model, front, g, float(data.domain.x_view))
    edges = depth_drain.half_edges(front, 0.0)
    per_half = depth_drain.drain_size(split.drained.double()[edges.order, 0], edges.cells) * P  # upper halves first
    # what the easing would charge at ease 1, whatever the save's own setting: read off the outline alone
    forced = depth_drain.turnaround(front, edges, float(g["u_inlet_star"]), float(model.depth_drain_channel_width), depth_drain.IN_PLANE_WEIGHT / g["We"])
    results[label] = {
        "t_ms": (times[:, 0] / t_max * 5.0).tolist(),  # frame k at 0.5 (k - 1) ms
        "drain_Pa": per_half.reshape(2, -1).mean(dim=0).tolist(),
        "price_share": (1.0 / (1.0 + forced.ratio.reshape(2, -1)[0])).tolist(),
        "turnaround_Pa": (forced.pressure.reshape(2, -1)[0] * P).tolist(),
    }
    d = results[label]["drain_Pa"]
    print(label, "drain Pa at frames 1 to 11:", " ".join(f"{d[9 * k]:.2f}" for k in range(11)), flush=True)
json.dump(results, open(out_path, "w"))

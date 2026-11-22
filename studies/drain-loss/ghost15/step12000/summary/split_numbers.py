"""Per frame, at the trained 5 um setting: the edge error outside the root law before the drain, the part left in 2D and the part moved to 3D (Pa, RMS along a half outline, mean of the two halves), and how far the bubble rebuilt from the forces sits from the real one before and after (um).

usage: split_numbers.py <out.json> <law ckpt> <label>=<ckpt>=<config dir> ...
"""
import json, os, sys
out_json = sys.argv[1]
sys.argv = [sys.argv[0], "/dev/null"] + sys.argv[2:]
os.environ["TOL_UM"] = "5"
exec(open("./studies/drain-loss/v2/probe_shapes.py").read().split("shapes = {}")[0])
from naviernet.physics.residuals import front_arc_lengths, root_cap_mask
res = {}
for spec in sys.argv[3:]:
    label, ckpt, cdir = spec.split("=")
    cfg, model, data, done = load(ckpt, cdir)
    g = compute_groups(cfg); L = float(cfg.scales.L_ref_um); P = float(cfg.fluid.rho_l) * float(cfg.scales.U_ref) ** 2
    view = float(data.domain.x_view); rows = {}
    for k in range(1, 11):
        tk = torch.tensor([[(k - 1) / 3]], dtype=torch.float32)
        with torch.enable_grad():
            f = model.front(tk, 256, 129); sp = depth_drain.depth_split(model, f, g, view)
        ed = depth_drain.half_edges(f, 0.0)
        seen = (f.points[:, 0:1].detach() <= view).double()
        size = lambda v: float(depth_drain.drain_size((v.detach().double() * seen)[ed.order, 0], ed.cells).mean()) * P
        wk = front_arc_lengths(f) * (~root_cap_mask(f)).float() * (f.points[:, 0:1] <= view).float()
        body = lambda v: float(((v.detach() ** 2 * wk).sum() / wk.sum()).sqrt()) * P  # root cap left out, as in the edge error reported so far
        rows[k] = {"body_before_Pa": body(sp.kept + sp.drained), "body_kept_Pa": body(sp.kept), "body_drained_Pa": body(sp.drained), "before_Pa": size(sp.kept + sp.drained), "kept_Pa": size(sp.kept), "drained_Pa": size(sp.drained),
                   "needed_Pa": float(sp.needed.detach()) * P,
                   "move_before_um": float(sp.move_before.max()) * L, "move_after_um": float(sp.move_after.max()) * L}
    res[label] = rows
    print(label)
    for key in ("body_before_Pa", "body_kept_Pa", "body_drained_Pa", "before_Pa", "kept_Pa", "drained_Pa", "needed_Pa", "move_before_um", "move_after_um"):
        print(f"   {key:15s}: " + " ".join(f"{rows[k][key]:6.2f}" for k in range(1, 11)), flush=True)
json.dump(res, open(out_json, "w"))

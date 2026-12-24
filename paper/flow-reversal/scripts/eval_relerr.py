"""ghost15 at step 12,000: each equation's residual and the summed magnitude of its terms on a grid (maps), and the repo's own
relative errors by region (naviernet.relative_error.relative_errors), frames 1 to 10.

usage: eval_relerr.py <out.npz> <out.json>
"""
import json, os, sys
import numpy as np
os.environ.setdefault("TOL_UM", "5")
out_npz, out_json = sys.argv[1], sys.argv[2]
DL = "./studies/drain-loss"
CK = os.environ.get("CKPT", f"{DL}/ghost15/step12000/ckpt_step12000.pt"); CD = os.environ.get("CFGDIR", f"{DL}/ghost15/step12000")
sys.argv = [sys.argv[0], "/dev/null", CK]
exec(open(f"{DL}/v2/probe_shapes.py").read().split("shapes = {}")[0])
from naviernet import relative_error as RE

cfg, model, data, done = load(CK, CD)
g = compute_groups(cfg); inertia = bool(cfg.model.momentum_inertia)
NX, NY = 384, 97
xs = np.linspace(data.domain.x_min, data.domain.x_view, NX); ys = np.linspace(data.y_lo, data.y_hi, NY)
store = {"xs": xs, "ys": ys}; table = {}
for k in range(1, 11):
    t = (k - 1) / 3
    table[k] = RE.relative_errors(model, g, data, t, int(cfg.evaluation.relative_error_nx), int(cfg.evaluation.relative_error_ny), int(cfg.evaluation.relative_error_random), seed=0)
    X, Y = np.meshgrid(xs, ys); pts = np.column_stack([X.ravel(), Y.ravel(), np.full(X.size, t)]).astype(np.float32)
    parts = {}
    with torch.enable_grad():
        for a in range(0, len(pts), RE.CHUNK):
            x = torch.tensor(pts[a:a + RE.CHUNK]).requires_grad_(True)
            for name, (res, scale) in RE._terms(model, x, g, inertia).items():
                parts.setdefault(name, []).append((res.numpy().ravel(), scale.numpy().ravel()))
    for name, chunks in parts.items():
        store[f"{k}/{name}/res"] = np.concatenate([c[0] for c in chunks]).reshape(NY, NX).astype(np.float32)
        store[f"{k}/{name}/scale"] = np.concatenate([c[1] for c in chunks]).reshape(NY, NX).astype(np.float32)
    print(k, json.dumps({n: {r: round(v, 4) for r, v in d.items()} for n, d in table[k].items() if isinstance(d, dict)}), flush=True)
    np.savez_compressed(out_npz, **store); json.dump(table, open(out_json, "w"), indent=1)

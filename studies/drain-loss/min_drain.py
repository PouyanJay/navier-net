"""Free step before touching the solver: what a drain term in the loss would give on ghost10 (fixed inflow).
Per frame, find the SMALLEST drain (least sum of drain^2 along the edge) such that the bubble rebuilt from the
kept forces stays at the chosen overlap with the real outline. The root keeps its one fixed curve.
Linear model of the rebuild: an error in the pressure step tilts the edge, and the tilt, carried along the edge,
moves it sideways. Each candidate is then checked with the full rebuild."""
import json, sys
import numpy as np
S, N, run, TARGET = sys.argv[1], sys.argv[2], sys.argv[3], float(sys.argv[4])
src = open(f"{N}/real_drain.py").read().split("out = {}\nfor mode")[0]
sys.argv = ["x", S, N, run]
exec(src)
F[11] = load(11)
UNI = json.load(open(f"{N}/share/share_root_{run}.json"))
def rest_error(a):
    d = a["P"] - a["fit"] - a["gap"]; root = np.where(a["tail"], np.interp(a["xi"], *LAW["place"]) - a["gap"], 0.0)
    return d - root, root
def cumtrap(s):
    n = len(s); C = np.zeros((n, n)); ds = np.diff(s)
    for i in range(1, n):
        C[i, :] = C[i-1, :]; C[i, i-1] += 0.5*ds[i-1]; C[i, i] += 0.5*ds[i-1]
    return C
def solve_drain(a, e, mu):
    s, x, h, w = a["s_um"], a["x_um"], a["h_um"], a["w"]; n = len(s)
    tx, ty = np.gradient(x, s), np.gradient(h, s); nx, ny = ty, -tx          # outward normal
    C = cumtrap(s)
    # tilt = C (kept + c)/KPA ; move = C (tilt * left normal) + stretch * (position - start)
    Lx, Ly = C @ (np.diag(-ty) @ C)/KPA, C @ (np.diag(tx) @ C)/KPA           # kept pressure -> sideways move (x, y)
    one = np.ones(n)
    Ux = np.c_[-Lx, Lx @ one, x - x[0]]; Uy = np.c_[-Ly, Ly @ one, h - h[0]]  # unknowns: drain (n), shift c, stretch
    u0x, u0y = Lx @ e, Ly @ e
    Dn = np.diag(nx) @ Ux + np.diag(ny) @ Uy; d0 = nx*u0x + ny*u0y            # normal move = Dn z + d0
    W = np.diag(w); R = np.zeros((n+2, n+2)); R[:n, :n] = W                   # drain energy
    H = R + mu*Dn.T @ W @ Dn + 1e-12*np.eye(n+2); g = -mu*Dn.T @ W @ d0
    Aeq = np.vstack([Ux[-1], Uy[-1]]); beq = -np.array([u0x[-1], u0y[-1]])    # the root tip stays pinned
    K = np.block([[H, Aeq.T], [Aeq, np.zeros((2, 2))]]); z = np.linalg.solve(K, np.r_[g, beq])[:n+2]
    return z[:n]
out = {}
print(f"{run}: smallest drain that keeps the rebuilt bubble at overlap {TARGET} (root on its fixed curve)")
print("frame | overlap with nothing drained | share of the remaining error drained: one share everywhere -> smallest drain | edge moved (rms um) | overlap reached | where the drain sits (share of it on nose+head)")
for k in range(1, 12):
    a = F[k]; e, root = rest_error(a); w = a["w"]; s = a["s_um"]
    fo = lambda v: float(np.sum(np.abs(v)*w))
    base = float(iou(*rebuild(a, e), a["x_um"], a["h_um"]))
    if base >= TARGET: delta = np.zeros_like(e); ov = base
    else:
        lo, hi = -8.0, 4.0                                                    # log10(mu)
        for _ in range(14):
            mid = 0.5*(lo+hi); d_ = solve_drain(a, e, 10**mid); ov_ = float(iou(*rebuild(a, e - d_), a["x_um"], a["h_um"]))
            if ov_ >= TARGET: hi = mid
            else: lo = mid
        delta = solve_drain(a, e, 10**hi); ov = float(iou(*rebuild(a, e - delta), a["x_um"], a["h_um"]))
    xr, yr = rebuild(a, e - delta)
    # sideways distance of the rebuilt edge from the real one
    dist = np.array([np.min(np.hypot(a["x_um"] - px, a["h_um"] - py)) for px, py in zip(xr, yr)]); move = float(np.sqrt(np.mean(dist**2)))
    iw = int(np.argmax(a["h_um"])); head = s <= s[iw] + 150
    share = fo(delta)/fo(e); uni = 1 - UNI[str(k)]["keep"][f"{TARGET}"]
    print(f"{k:2d} | {base:.2f} | {100*uni:3.0f}% -> {100*share:3.0f}% | {move:5.1f} | {ov:.2f} | {100*fo(delta[head])/max(fo(delta), 1e-12):3.0f}%")
    out[k] = dict(s=s.tolist(), sn=(s/s[-1]).tolist(), e=e.tolist(), root=root.tolist(), delta=delta.tolist(), share=share, uniform=uni, overlap=ov, base=base, move=move,
                  force_e=2*150*fo(e)*1e-6, force_delta=2*150*fo(delta)*1e-6, force_root=2*150*fo(root)*1e-6, head_end=float((s/s[-1])[head].max()),
                  real=[a["x_um"].tolist(), a["h_um"].tolist()], fit=[xr.tolist(), yr.tolist()])
json.dump(out, open(f"{N}/drainloss/min_drain_{run}_{TARGET}.json", "w"))

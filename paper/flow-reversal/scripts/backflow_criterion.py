"""Backflow criterion and its parts from the outlines alone (uses backflow.py's outputs).

D(x,t)   = -dV_up/dt                          drain: vapour volume leaving the region upstream of x per unit time
Q_l(x,t) = Q_in - D(x,t)                      liquid flux through the section; backward where D > Q_in
At the head (widest section, blockage beta = w_head/W), root pinned, length l = nose - root, mean blockage bbar = V/(H l W):
  D_head ~= U_n beta W H - Vdot                                   (head translating rigidly)
         =  Vdot (beta/bbar - 1) + (beta/bbar) H l W (-dbbar/dt)   (exact rearrangement for a pinned root)
usage: backflow_criterion.py <backflow.npz> <backflow.json> <inflow.json or -> <out.json>
"""
import json, sys
import numpy as np
z = np.load(sys.argv[1]); J = json.load(open(sys.argv[2])); rows = J["rows"]
W, H = 300e-6, 150e-6; A = W * H; MLH = 1e-6 / 3600.0; RHO = 0.0
t = np.array([r["t_ms"] for r in rows]); XG = z["XG"]; D = -z["QL_minus_Qin"]            # mL/h, (times, x)
HW = z["HW"]
Un = np.array([r["nose_speed_mm_s"] for r in rows]) * 1e-3
beta = np.array([r["beta"] for r in rows]); V = np.array([r["volume_nL"] for r in rows]) * 1e-12
Vdot = np.array([r["growth_mL_h"] for r in rows])                                          # mL/h, total (already without the (1-rho) factor)
X0 = 225.0   # fixed origin near the root tip (the traced root tip moves between 222 and 229 um), so that d(ell)/dt is the nose speed exactly
ell = (np.array([r["nose_um"] for r in rows]) - X0) * 1e-6
bbar = V / (H * ell * W); dbbar = np.gradient(bbar, t * 1e-3)
D_head = np.array([r["drain_at_head_mL_h"] for r in rows]); D_max = D.max(1)
rigid = Un * beta * A / MLH - Vdot
part_growth = Vdot * (beta / bbar - 1.0); part_thin = (beta / bbar) * H * ell * W * (-dbbar) / MLH
out = {"t_ms": t.tolist(), "D_head": D_head.tolist(), "D_max": D_max.tolist(), "rigid": rigid.tolist(), "part_growth": part_growth.tolist(),
       "part_thin": part_thin.tolist(), "beta": beta.tolist(), "bbar": bbar.tolist(), "Un": Un.tolist(), "Vdot": Vdot.tolist(), "ell_um": (ell * 1e6).tolist()}
def onset(q):  # first time the largest drain exceeds the inflow q (scalar or array over t)
    q = np.broadcast_to(q, t.shape); s = D_max - q
    i = np.where((s[:-1] <= 0) & (s[1:] > 0))[0]
    if s[0] > 0: return 0.0
    if len(i) == 0: return None
    i = i[0]; return float(t[i] - s[i] * (t[i + 1] - t[i]) / (s[i + 1] - s[i]))
out["onset_ms"] = {str(q): onset(q) for q in (5, 10, 14, 15, 16, 17, 18, 20, 22)}
gapA = 2 * (W / 2 - HW * 1e-6) * H                                                      # liquid area at each section, m^2
for q in (14, 15, 16, 20):
    u = (q - D) * MLH / gapA * 1e3                                                      # mean liquid speed at each section, mm/s
    out[f"gap_speed_head_{q}"] = [float(u[i, int(np.argmax(HW[i]))]) for i in range(len(t))]
    neg = (q - D) < 0
    out[f"extent_{q}"] = [[float(XG[n].min()), float(XG[n].max())] if n.any() else None for n in neg]
if sys.argv[3] != "-":
    inflow = json.load(open(sys.argv[3])); out["inflow_json"] = inflow
json.dump(out, open(sys.argv[4], "w"))
fr = lambda k: int(round((k - 1) * 0.5 / 0.025))
print("frame  D_head  rigid  growth-part thin-part  beta  bbar  Lambda15  Un/Uahead15  gap15(mm/s) extent15")
for k in range(1, 11):
    i = fr(k); Ua = (15 + Vdot[i]) * MLH / A
    print(f"{k:3d} {D_head[i]:7.2f} {rigid[i]:6.2f} {part_growth[i]:8.2f} {part_thin[i]:8.2f}  {beta[i]:.3f} {bbar[i]:.3f}  {beta[i]*Un[i]/Ua:6.3f}  {Un[i]/Ua:6.3f}  {out['gap_speed_head_15'][i]:7.1f}  {out['extent_15'][i]}")
print("onset (ms):", out["onset_ms"])

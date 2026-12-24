"""The arms' logged values on the same batches. usage: log_compare.py <probe dir> <arm> <arm> ..."""
import re, sys
import numpy as np
P, arms = sys.argv[1], sys.argv[2:]
def read(a):
    out = {}
    for l in open(f"{P}/{a}/train.log"):
        s = re.search(r"step +(\d+) \| lr", l)
        if s: out[int(s.group(1))] = {k: float(v) for k, v in re.findall(r"(\w+)=([0-9.e+-]+)", l)}
    return out
R = {a: read(a) for a in arms}
steps = sorted(set.intersection(*(set(r) for r in R.values())))
keys = ["edge_drain_Pa", "edge_drained", "brinkman", "interface_shear", "laplace", "div", "mass_bal", "energy_liquid", "bc"]
print("steps in common:", steps[0], "to", steps[-1], f"({len(steps)} logged)")
for k in keys:
    if not all(k in R[a][steps[0]] for a in arms): continue
    print(k)
    for lo, hi in ((8001, 8100), (8101, 8200), (8201, 8300), (8001, 8300)):
        sel = [s for s in steps if lo <= s <= hi]
        if not sel: continue
        print(f"   {lo}-{hi} ({len(sel):2d}): " + "  ".join(f"{a} {np.mean([R[a][s][k] for s in sel]):.4g}" for a in arms))

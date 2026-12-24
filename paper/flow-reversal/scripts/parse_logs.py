"""Training history of ghost15 from its three Modal logs: one row per logged step (later launches override earlier ones at the same step)."""
import json, re, sys
D = "./studies/drain-loss/ghost15"
rows = {}
for name in ("part1_modal.log", "part2_modal.log", "to12k_modal.log"):
    for line in open(f"{D}/{name}", errors="ignore"):
        m = re.search(r"step\s+(\d+) \| lr=", line)
        if not m: continue
        step = int(m.group(1)); rec = {"step": step, "log": name}
        for key, val in re.findall(r"(\w+)=([-+0-9.e]+)", line.split("|", 1)[1]): rec[key] = float(val)
        rows[step] = rec
        t = re.match(r"\[(\d+-\d+-\d+ \d+:\d+:\d+)", line); rec["time"] = t.group(1) if t else None
out = [rows[s] for s in sorted(rows)]
json.dump(out, open(sys.argv[1], "w"))
print(len(out), "rows, steps", out[0]["step"], "to", out[-1]["step"]); print(sorted(out[-1].keys()))
for r in out[::8]: print(r["step"], r.get("lr"), r.get("brinkman"), r.get("laplace"), r.get("energy_liquid"), r.get("edge_drain_Pa"), r.get("inflow_min_mL_hr"), r.get("inflow_max_mL_hr"))

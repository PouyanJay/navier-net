import pstats, sys
p = pstats.Stats(sys.argv[1]); n = int(sys.argv[2]) if len(sys.argv) > 2 else 45
rows = []
for (f, line, name), (cc, nc, tt, ct, callers) in p.stats.items():
    if "naviernet" in f:
        rows.append((ct, tt, nc, f.split("naviernet/")[-1], name))
rows.sort(reverse=True)
print(f"{'cum s':>8} {'own s':>7} {'calls':>7}  where")
for ct, tt, nc, f, name in rows[:n]:
    print(f"{ct:8.1f} {tt:7.1f} {nc:7d}  {f}:{name}")

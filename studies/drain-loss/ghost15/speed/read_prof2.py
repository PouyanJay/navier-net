import pstats, sys
p = pstats.Stats(sys.argv[1])
want = sys.argv[2:]
for (f, line, name), (cc, nc, tt, ct, callers) in sorted(p.stats.items(), key=lambda kv: -kv[1][3]):
    tag = f"{f.split('naviernet/')[-1] if 'naviernet' in f else f.split('/')[-1]}:{name}"
    if any(w in tag for w in want):
        print(f"{ct:8.1f} {tt:7.1f} {nc:7d}  {tag}")

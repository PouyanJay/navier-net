"""Builds every slide file and the index. usage: build.py"""
import json, os, sys, importlib
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lib

MODULES = [m for m in ("s0_cover", "s1_why", "s2_problem", "s3_method", "s4_results", "s5_model", "s6_close") if os.path.exists(os.path.join(lib.HERE, m + ".py"))]
for m in MODULES:
    importlib.import_module(m).build()

# the user moved the one-view system slide to right after the experiment slide (slide 10): keep it there
ORDER = [x for x in lib.ORDER if x != "pb-system"]
ORDER.insert(ORDER.index("pb-setup") + 1, "pb-system")

G = "https://fonts.googleapis.com/css2?family="
index = {
    "v": 5,
    "createdOnFiles": {"v": 1, "at": "2026-12-20T20:12:14Z"},
    "lists": "css",
    "format": {"v": 1, "shared": ["project/deck.css"]},
    "title": "Hidden flow reversal around a growing confined bubble",
    "cover": "cover",
    "order": ORDER,
    "sections": {k: v for k, v in {
        "intro": {"description": "The title of the paper and a one-slide summary of its contributions.", "start": "cover"},
        "why": {"description": "Why the liquid beside a confined bubble matters, and what is not known about it.", "start": "d-why"},
        "problem": {"description": "The experiment, what was measured, and the exact problem that was solved.", "start": "d-problem"},
        "method": {"description": "The governing equations, the neural network, and the decisions that make it work.", "start": "d-method"},
        "results": {"description": "What the reconstruction shows, when the flow turns, and how the results are checked.", "start": "d-results"},
        "model": {"description": "The control-volume model of the flow reversal and its reading as the start of pinch-off.", "start": "d-model"},
        "close": {"description": "Conclusions.", "start": "cl-conclusions"},
    }.items() if v["start"] in lib.ORDER},
    "faces": {
        "space-grotesk": {"family": "Space Grotesk", "href": G + "Space+Grotesk:wght@400..700&display=swap"},
        "inter": {"family": "Inter", "href": G + "Inter:wght@400;600&display=swap"},
        "stix-two-text": {"family": "STIX Two Text", "href": G + "STIX+Two+Text:ital,wght@0,400;0,600;1,400;1,600&display=swap"},
    },
    "designSystems": [],
}
json.dump(index, open(os.path.join(lib.ROOT, "project", "deck.json"), "w"), indent=1)
print(len(lib.ORDER), "slides:", " ".join(lib.ORDER))
for sid in lib.ORDER:
    n = os.path.getsize(os.path.join(lib.SLIDES, sid + ".html"))
    if n > 200000:
        print("LARGE", sid, n)

# local preview page (not part of the deck)
PRE = """<!DOCTYPE html><html><head><meta charset="utf-8"><title>preview</title>
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400..700&family=Inter:wght@400;600&family=STIX+Two+Text:ital,wght@0,400;0,600;1,400;1,600&display=swap">
<style>* { margin: 0 } body { font: 32px/1.2 sans-serif; background:#888 }
body > section { width: 1920px !important; height: 1080px !important; overflow: hidden !important; box-sizing: border-box !important; position: relative; isolation: isolate; margin-bottom: 20px }
aside { display: none !important }
h1 { font-size: 96px; font-weight: 600 } h2 { font-size: 64px; font-weight: 600 } h3 { font-size: 44px; font-weight: 600 }
p, li, h1, h2, h3, td, th { overflow-wrap: break-word; text-wrap: pretty }
table { width: 100%; border-collapse: separate; border-spacing: 0; border: solid #0003; border-width: 2px 0 0 2px }
th, td { padding: .35em .6em; text-align: left; border: solid #0003; border-width: 0 2px 2px 0 }
</style><link rel="stylesheet" href="project/deck.css"><style>.in{animation:none!important} body{zoom:Z}</style></head><body>
"""
only = sys.argv[1:]
ids = [s for s in lib.ORDER if not only or s in only]
body = "\n".join(open(os.path.join(lib.SLIDES, s + ".html")).read() for s in ids)
import re
body = re.sub(r'src="/_blob/', 'src="blob/', body)
for z, name in (("0.5", "preview.html"), ("1", "preview1.html")):
    open(os.path.join(lib.ROOT, name), "w").write(PRE.replace("zoom:Z", "zoom:" + z) + body + "</body></html>")
open(os.path.join(lib.ROOT, "check.js"), "w").write("""
[...document.querySelectorAll('body > section')].map(s => {
  const r = s.getBoundingClientRect(); const z = r.width / 1920; let maxb = 0, maxr = 0, who = '';
  s.querySelectorAll('*').forEach(e => { if (e.closest('.foot') || e.closest('svg') && e.tagName !== 'svg') return; const b = e.getBoundingClientRect(); if (!b.width) return;
    const bb = (b.bottom - r.top) / z, rr = (b.right - r.left) / z; if (bb > maxb) { maxb = bb; who = e.className || e.tagName; } if (rr > maxr) maxr = rr; });
  return s.id + ' bottom ' + Math.round(maxb) + ' right ' + Math.round(maxr) + (maxb > 922 || maxr > 1794 ? '  <-- OVER (' + who + ')' : '');
}).join('\\n')
""")

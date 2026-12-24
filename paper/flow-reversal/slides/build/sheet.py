"""Contact sheet of slide files for a look in the browser. usage: sheet.py <project dir> <out html> <zoom> id [id ...]"""
import os, re, sys
proj, out, zoom, ids = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:]
root = os.path.dirname(os.path.abspath(out))
rel = os.path.relpath(proj, root)
blob = os.path.relpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "deck", "blob"), root)
PRE = """<!DOCTYPE html><html><head><meta charset="utf-8"><title>sheet</title>
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400..700&family=Inter:wght@400;600&family=STIX+Two+Text:ital,wght@0,400;0,600;1,400;1,600&display=swap">
<style>* { margin: 0 } body { font: 32px/1.2 sans-serif; background:#888; display:flex; flex-wrap:wrap; gap:8px; zoom:ZOOM }
body > section { width: 1920px !important; height: 1080px !important; overflow: hidden !important; box-sizing: border-box !important; position: relative; isolation: isolate; flex:none }
aside { display: none !important }
h1 { font-size: 96px; font-weight: 600 } h2 { font-size: 64px; font-weight: 600 } h3 { font-size: 44px; font-weight: 600 }
p, li, h1, h2, h3, td, th { overflow-wrap: break-word; text-wrap: pretty }
</style><link rel="stylesheet" href="REL/deck.css"><style>.in{animation:none!important}</style></head><body>
""".replace("ZOOM", zoom).replace("REL", rel)
body = "\n".join(open(os.path.join(proj, "slides", s + ".html")).read() for s in ids)
body = re.sub(r'src="/_blob/', f'src="{blob}/', body)
open(out, "w").write(PRE + body + "</body></html>")

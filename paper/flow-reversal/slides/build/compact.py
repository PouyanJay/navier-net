"""Builds the short version of the deck (15 slides, no dividers) into ../compact/project.
Slides that are kept as they are come from ../live/project (a copy of the full deck as it is live, with the user's edits).
usage: compact.py"""
import json, os, shutil, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lib
from lib import *
import s1_why, s2_problem, s5_model

BASE = os.path.dirname(lib.HERE)
LIVE = os.path.join(BASE, "live", "project")
OUT = os.path.join(BASE, "compact", "project")
shutil.rmtree(OUT, ignore_errors=True)
os.makedirs(os.path.join(OUT, "slides"))
lib.SLIDES = os.path.join(OUT, "slides")
Fig.count = 200  # figure ids of the new slides stay clear of the ones in the kept slides

ORDER = ["cover", "why-short", "pb-data", "pb-system", "me-pinn", "me-builtin", "me-loop",
         "re-fields", "re-statement", "re-mass", "re-critical", "re-trust", "mo-model", "mo-pinch", "cl-conclusions"]
NEW = {"why-short", "pb-data", "mo-model"}
for sid in ORDER:
    if sid not in NEW:
        shutil.copy(os.path.join(LIVE, "slides", sid + ".html"), os.path.join(OUT, "slides", sid + ".html"))
shutil.copy(os.path.join(LIVE, "deck.css"), os.path.join(OUT, "deck.css"))

# cover: same picture and title, marked as the short version
p = os.path.join(OUT, "slides", "cover.html")
c = open(p).read()
assert c.count("Paper walkthrough") == 1
open(p, "w").write(c.replace("Paper walkthrough", "Paper walkthrough · short version"))


def note(cls, ttl, txt, flex="1"):
    return f'<div class="card tint {cls}" style="padding:18px 26px;gap:4px;flex:{flex}"><p class="sm strong">{ttl}</p><p class="sm c-ink">{txt}</p></div>'


# ---- why it matters, in one slide
slide("why-short", 1, "Why the liquid beside a bubble matters", f'''<div class="row" style="gap:24px">
{card('<p class="pill bg-blue c-blue">The thin liquid film cools the wall</p>' + s1_why.film_panel(False) + '<p class="sm">A bubble that fills a small channel is kept off the hot wall only by a thin liquid film. The film evaporates and carries the heat away. If it is used up faster than it is refilled, the wall dries and overheats.</p>', "grow", "padding:24px 26px;gap:14px")}
{card('<p class="pill bg-peach c-peach">The open question</p>' + s1_why.question_panel(True) + '<p class="sm">The liquid beside the bubble is pictured as at rest, or moving forward with the flow. Can it flow <span class="c-peach"><b>backward</b></span>, while the inlet flows forward and the bubble stays fixed at its root?</p>', "grow", "padding:24px 26px;gap:14px;justify-content:space-between")}
</div>
<div class="grow"></div>
<div class="row" style="gap:24px">
{note("bg-soft", "Where it matters", "Cooling of electronics, electrolysis, microfluidics.")}
{note("bg-lav", "What a camera sees", "Only the shape of the bubble. Velocity, pressure and temperature of the liquid stay hidden.", "1.5")}
{note("bg-mint", "What we do", "Reconstruct the hidden flow of one filmed bubble from its shape and the laws of physics.", "1.5")}
</div>''')

# ---- the experiment and the data, in one slide
K = 1100 / 1664
labs = ""
for k in range(1, 13):
    r, cc = (k - 1) // 3, (k - 1) % 3
    labs += f'<p class="lab sm" style="left:{cc * 563 * K:.0f}px;top:{r * 137 * K:.0f}px;width:330px;color:{INK}"><b>{k}</b> · {(k - 1) * 0.5:.1f} ms</p>'
specs = "".join(s2_problem.spec(*a) for a in [
    ("Droplet", "blue", "Liquid", "FC-72, boiling"),
    ("Ruler", "lav", "Channel", "300 µm wide, 150 µm deep"),
    ("Fire02", "peach", "Heating", "from the floor"),
    ("Pipeline", "butter", "Inlet flow", "14 to 20 mL/h"),
])
slide("pb-data", 2, "One bubble, twelve camera frames", f'''<div class="row" style="gap:44px">
<div class="fig" style="width:1100px;height:{30 + 502 * K:.0f}px">
<img src="{s2_problem.IMG["frames"]}" alt="The twelve high-speed camera images of the bubble seen from above, half a millisecond apart, each with its traced outline in orange: the bubble grows from a short drop shape into a long body with a wide head" style="position:absolute;left:0;top:30px;width:1100px;height:{502 * K:.0f}px;object-fit:contain">
{labs}
</div>
<div class="col grow" style="justify-content:space-between">{specs}</div>
</div>
<div class="grow"></div>
<div class="row" style="gap:24px">
{note("bg-mint", "Measured", 'Only the <span class="c-peach"><b>orange line</b></span>: the edge of the bubble, filmed from above.')}
{note("bg-butter", "Known only roughly", "The inlet flow, as a range: 14 to 20 mL/h.")}
{note("bg-peach", "Not measured", "Velocity, pressure and temperature of the liquid. The heat input.")}
</div>
<div class="card tint bg-blue" style="padding:20px 30px;margin-top:20px">
<p class="t c-ink"><span class="strong c-blue">The task:</span> find the velocity, pressure and temperature of the liquid that obey the conservation laws and follow the filmed, moving outline at every instant.</p>
</div>''')


# ---- the model and its main result, in one slide
def term(kind, tone, ttl, txt, eff):
    return (f'<div class="card" style="padding:16px 20px;flex-direction:row;align-items:center;gap:22px">{s5_model.term_scene(kind, 0.3)}'
            f'<div class="col" style="gap:6px"><div class="row mid" style="gap:14px"><p class="t strong" style="white-space:nowrap">{ttl}</p><p class="pill bg-{tone}" style="white-space:nowrap">{eff}</p></div><p class="sm">{txt}</p></div></div>')

slide("mo-model", 5, "A simple model points to necking", f'''<div class="row grow" style="gap:40px">
<div class="col" style="gap:14px;width:760px;flex:none">
<p class="sm">Bookkeeping of volume: a change of shape moves liquid in three ways. No assumption about flow, viscosity or pressure.</p>
{term("taper", "peach", "Taper", "The head moves on and leaves a thinner body behind.", "needs liquid")}
{term("neck", "peach", "Necking", "The body gets slimmer between its two ends.", "needs liquid")}
{term("head", "blue", "Head widening", "A head that still widens takes room.", "pushes liquid")}
<div class="grow"></div>
<div class="card tint bg-lav" style="padding:16px 24px">{eq("<i>D</i> = taper + necking + head widening", 32)}</div>
</div>
<div class="col grow" style="gap:14px">
{s5_model.split_plot(864, 470)}
<div class="grow"></div>
<div class="card tint bg-peach" style="padding:16px 26px;gap:2px"><p class="num2 c-peach" style="font-size:44px;margin-bottom:6px">20.7 of 23.5 mL/h</p><p class="sm c-ink">of the need in the last frame is due to necking. A bubble of steady shape would need only 4.9 to 6.4 mL/h and would never reverse the flow.</p></div>
</div>
</div>''')

# ---- the pictures are copies that belong to the short deck: swap in their addresses there
BLOBS = {
    "a58bb0913f0602eaa344de4737b98427": "5f104d601b3d8906e4835efbb496271b",  # cover photo
    "798aeaf4195a6cb9b0fdadc58200c1b6": "30effed33364904f8500e4be98060b03",  # twelve frames
    "0a7bda8df9195db21ab0cdb89077ff14": "2b1300de365605be96b998c91e2aaf5c",  # reconstructed fields
    "d34990107b37ca0554cd82a7ee293f59": "2c08f31a968b9468cf0f4ebf72a9fa2b",  # velocity map, frame 6
    "1de7629cd6b2084760314e795a441c63": "02b78bd06fc1b07d0c13d249d33487b0",  # velocity map, frame 10
}
for sid in ORDER:
    q = os.path.join(OUT, "slides", sid + ".html")
    t = open(q).read()
    for old, new in BLOBS.items():
        t = t.replace("/_blob/" + old, "/_blob/" + new)
    open(q, "w").write(t)

# ---- index
d = json.load(open(os.path.join(LIVE, "deck.json")))
d["createdOnFiles"] = {"v": 1, "at": "2026-12-20T23:48:17Z"}
d["title"] = "Hidden flow reversal around a growing confined bubble (short version)"
d["order"] = ORDER
d["sections"] = {
    "intro": {"description": "The title of the paper.", "start": "cover"},
    "why": {"description": "Why the liquid beside a confined bubble matters, and the open question.", "start": "why-short"},
    "problem": {"description": "The experiment, what was measured, and the exact problem that was solved.", "start": "pb-data"},
    "method": {"description": "The neural network, the key decision, and the closed loop on the shape.", "start": "me-pinn"},
    "results": {"description": "The reconstructed fields, the flow reversal, its criterion, and the checks.", "start": "re-fields"},
    "model": {"description": "The control-volume model of the flow reversal and its reading as the start of pinch-off.", "start": "mo-model"},
    "close": {"description": "Conclusions.", "start": "cl-conclusions"},
}
json.dump(d, open(os.path.join(OUT, "deck.json"), "w"), indent=1)
print(len(ORDER), "slides:", " ".join(ORDER))

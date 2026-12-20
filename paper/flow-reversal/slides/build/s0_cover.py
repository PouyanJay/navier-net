from lib import *

COVER_IMG = "/_blob/a58bb0913f0602eaa344de4737b98427"     # raw camera frame 10, mirrored so the flow runs left to right


def hub_scene():
    w, h, s = 520, 150, 0.27
    ox, cy = 26, 75
    f = Fig(w, h, "Small top view of the bubble with the backward flow beside its head")
    f.rect(0, cy - 150 * s - 8, w, 300 * s + 16, WALL, rx=10)
    f.rect(0, cy - 150 * s, w, 300 * s, LIQ)
    f.add(f'<path d="{outline_path(10, s, ox, cy)}" fill="{LAV}" stroke="{LAV_D}" stroke-width="3" stroke-linejoin="round"/>')
    for y in (-60, 0, 60):
        f.arrow(8, cy + y * s, 70, cy + y * s, BLUE_D, 4)
    for sg in (-1, 1):
        f.arrow(ox + 1640 * s, cy + sg * 134 * s, ox + 1340 * s, cy + sg * 134 * s, PEACH_D, 5)
    return f.html()


def build():
    write("cover", f'''<section id="cover" class="cover" data-transition="fade">
<img src="{COVER_IMG}" alt="High-speed camera image of the experiment, seen from above: a long vapor bubble with a thin neck and a wide head in the microchannel, over the gold heater lines of the chip" style="position:absolute;left:0;top:0;width:1920px;height:1080px;object-fit:cover">
<div style="position:absolute;left:0;top:0;width:1920px;height:700px;background:linear-gradient(180deg, rgba(27,32,48,0.97) 0%, rgba(27,32,48,0.93) 72%, rgba(27,32,48,0) 100%)"></div>
<div style="position:absolute;left:0;top:900px;width:1920px;height:180px;background:linear-gradient(0deg, rgba(27,32,48,0.97) 0%, rgba(27,32,48,0.9) 55%, rgba(27,32,48,0) 100%)"></div>
<div class="col" style="position:relative;gap:0">
<p class="ctag">Paper walkthrough</p>
<h1>Uncovering hidden flow reversal in the liquid film around a growing confined bubble</h1>
<p class="sub">How one filmed bubble reveals a flow that no camera can see.</p>
</div>
<div class="cfoot"><p>The bubble of this study, filmed from above · December 2026</p><p>Problem · Method · Results · Model · Pinch-off</p></div>
</section>''')

    def tile(ic, tone, ttl, txt, i):
        return card(f'<div class="row mid" style="gap:16px">{chip(ic, tone, 52, 30)}<p class="t strong" style="font-size:28px;line-height:1.2">{ttl}</p></div><p class="sm">{txt}</p>', "", "padding:14px 22px;gap:6px", i=i)
    def head(txt, tone):
        return f'<p class="sm strong c-{tone}" style="letter-spacing:2px">{txt}</p>'
    left = (head("WHAT WE FOUND", "peach")
            + tile("ArrowTurnBackward", "peach", "A hidden flow reversal", "Beside the head, the liquid runs backward at up to 213 mm/s.", 0)
            + tile("BalanceScale", "mint", "An exact criterion", "Backflow starts when the bubble needs more liquid than the inlet brings.", 1)
            + tile("Shrink", "butter", "The cause: necking", "The thinning body, not the confined head, drives it: 20.7 of 23.5 mL/h.", 2))
    right = (head("HOW WE FOUND IT", "lav")
             + tile("NeuralNetwork", "lav", "The PINN method", "A network taught by physics, with mass conservation built in.", 3)
             + tile("Repeat", "blue", "A closed loop on the shape", "The forces on the edge rebuild the filmed bubble: overlap 0.92 to 0.97.", 4)
             + tile("TrendingUp", "mint", "Blind tests and forecasting", "Hidden frame recovered within 0.5 µm. Next frame forecast at 0.97 to 0.99.", 5))
    val = lambda ic, txt: f'<div class="row mid grow" style="gap:14px">{icon(ic, 34, MINT_T)}<p class="sm c-ink">{txt}</p></div>'
    slide("ov-360", 3, "The paper at a glance", f'''<div class="row" style="gap:28px;align-items:stretch">
<div class="col" style="gap:10px;width:548px">{left}</div>
<div class="col grow" style="gap:14px;align-items:center;justify-content:center">
<p class="sm strong c-lav" style="text-align:center">ONE BUBBLE, FILMED FROM ABOVE</p>
{hub_scene()}
<p class="t strong" style="text-align:center;font-size:30px;line-height:1.25">The liquid beside a growing bubble can flow backward. We show it, explain it, and give a rule for it.</p>
<div class="card tint bg-butter" style="padding:14px 20px;gap:4px;align-self:stretch"><div class="row mid" style="gap:12px">{icon("Scissor01", 30, GOLD_T)}<p class="sm strong">A link to pinch-off</p></div><p class="sm c-ink">The backflow supplies the thinning neck. Three predictions can be tested.</p></div>
</div>
<div class="col" style="gap:10px;width:548px">{right}</div>
</div>
<div class="grow"></div>
<div class="card tint bg-mint" style="padding:14px 28px;gap:6px">
<p class="sm strong">Scientific value</p>
<div class="row" style="gap:28px">
{val("Route01", "A new route to flow reversal: the bubble need not grow toward the inlet.")}
{val("Search01", "A test for any filmed bubble. No simulation is needed to apply it.")}
{val("Ruler", "A design threshold in the boiling number.")}
</div>
</div>''', eyebrow="Overview")

import json
from lib import *

SC = "./studies"
CV = json.load(open(f"{SC}/report/evidence/cv_model.json"))
SER = CV["series"]["full"]
G = lambda k: np.array([r[k] for r in SER])
TS = G("t_ms")
UGAP = [CV["pinn"][str(k)]["u_field"] for k in range(1, 11)]
UMOD = [CV["pinn"][str(k)]["u_model"] for k in range(1, 11)]
PN = np.load(f"{SC}/pinchoff/pinch.npz")
TAB = {r["frame"]: r for r in json.load(open(f"{SC}/pinchoff/outline_table.json"))}
FT = np.arange(10) * 0.5


# ---------- synthetic bubbles for the three terms ----------
def syn_half(x, xr, xs, wb, wh):
    a = wh * 0.5
    if x < xr or x > xs + a:
        return 0.0
    if x < xr + 60:
        return wb / 2 * np.sqrt(max(0.0, 1 - ((xr + 60 - x) / 60) ** 2))
    if x < xs - 220:
        return wb / 2
    if x < xs:
        t = (x - (xs - 220)) / 220
        return wb / 2 + (wh - wb) / 2 * (t * t * (3 - 2 * t))
    return wh / 2 * np.sqrt(max(0.0, 1 - ((x - xs) / a) ** 2))


def syn_path(ox, cy, s, xr, xs, wb, wh):
    xg = np.r_[np.linspace(xr, xr + 60, 14), np.linspace(xr + 60, xs, 40), xs + wh * 0.5 * np.sin(np.linspace(0, np.pi / 2, 22))]
    up = [(ox + x * s, cy - syn_half(x, xr, xs, wb, wh) * s) for x in xg]
    lo = [(a, 2 * cy - b) for a, b in up[::-1]]
    return "M" + " L".join(f"{a:.1f} {b:.1f}" for a, b in up + lo) + " Z"


def term_scene(kind, s=0.55):
    k = s / 0.55
    w, h, ox, cy = round(500 * k), round(190 * k), 2, round(95 * k)
    cfg = {"taper": ((40, 500, 110, 234), (40, 660, 110, 234), 500, "Earlier and now: the head has moved forward and the fixed section now cuts the thinner body; liquid is drawn backward to fill the room"),
           "neck": ((40, 600, 160, 234), (40, 600, 84, 234), 600, "Earlier and now: the body has become slimmer upstream of the fixed section; liquid is drawn backward to fill the room"),
           "head": ((40, 600, 110, 170), (40, 600, 110, 234), 600, "Earlier and now: the head has become wider upstream of the fixed section and pushes liquid forward")}[kind]
    old, new, xsec, label = cfg
    f = Fig(w, h, label)
    f.rect(0, cy - 150 * s, w, 300 * s, LIQ, rx=10)
    f.add(f'<clipPath id="{f.uid}u"><rect x="0" y="0" width="{ox + xsec * s}" height="{h}"/></clipPath>')
    if kind == "head":
        f.add(f'<path d="{syn_path(ox, cy, s, *new)}" fill="{LAV}" stroke="none"/>')
        f.add(f'<path d="{syn_path(ox, cy, s, *new)}" fill="{MINT_D}" opacity="0.55" stroke="none" clip-path="url(#{f.uid}u)"/>')
        f.add(f'<path d="{syn_path(ox, cy, s, *old)}" fill="{LAV}" stroke="none" clip-path="url(#{f.uid}u)"/>')
    else:
        f.add(f'<path d="{syn_path(ox, cy, s, *old)}" fill="{PEACH_D}" opacity="0.6" stroke="none" clip-path="url(#{f.uid}u)"/>')
        f.add(f'<path d="{syn_path(ox, cy, s, *new)}" fill="{LAV}" stroke="none"/>')
    f.add(f'<path d="{syn_path(ox, cy, s, *new)}" fill="none" stroke="{LAV_D}" stroke-width="3"/>')
    f.add(f'<path d="{syn_path(ox, cy, s, *old)}" fill="none" stroke="{INK}" stroke-width="2" stroke-dasharray="6 6"/>')
    xp = ox + xsec * s
    f.line(xp, 4, xp, h - 4, INK, 3, dash="10 8")
    for sg in (-1, 1):
        y = cy + sg * 138 * s
        if kind == "head":
            f.arrow(xp - 40 * k, y, xp + 60 * k, y, BLUE_D, 5)
        else:
            f.arrow(xp + 86 * k, y, xp + 6, y, PEACH_D, 5)
    return f.html()


def idea_scene():
    s, ox, cy, k = 0.9, 55, 190, 8
    f = bubble_scene(1664, 400, k, s, ox, cy, "Top view of the bubble in frame 8 with the four numbers of the model: the length from the root tip to the shoulder, the cross-section at the root end, the cross-section at the shoulder, and the shape factor of the body between them")
    px = lambda x: ox + x * s
    xr, xsh = ROOT_UM, ROOT_UM + TAB[k]["shoulder"]
    wsh = float(width_profile(k, np.array([xsh]))[0])
    x1 = xr + 110.0
    w1 = float(width_profile(k, np.array([x1]))[0])
    yb = cy + 150 * s + 44
    f.line(px(xr), yb, px(xsh), yb, INK, 3)
    for x in (xr, xsh):
        f.line(px(x), yb - 12, px(x), yb + 12, INK, 3)
    f.lab((px(xr) + px(xsh)) / 2, yb + 28, "length x<sub>s</sub>: from the root tip to the shoulder", 24, INK, "c", 600)
    f.line(px(x1), cy - w1 / 2 * s, px(x1), cy + w1 / 2 * s, MINT_T, 5)
    f.line(px(xsh), cy - wsh / 2 * s, px(xsh), cy + wsh / 2 * s, PEACH_T, 5)
    f.line(px(x1), cy - w1 / 2 * s - 4, px(x1) - 30, cy - 150 * s - 26, MINT_T, 2)
    f.lab(px(xr) - 150, cy - 150 * s - 40, "A<sub>1</sub>: cross-section at the root end", 24, MINT_T, "l", 600)
    f.line(px(xsh), cy - wsh / 2 * s - 4, px(xsh) - 40, cy - 150 * s - 26, PEACH_T, 2)
    f.lab(px(xsh) - 50, cy - 150 * s - 40, "A<sub>2</sub>: cross-section at the shoulder", 24, PEACH_T, "r", 600)
    f.lab(px(xr + 560), cy, "shape factor I: how full the body is between the two ends", 24, LAV_T, "c", 600)
    return f.html()


def pi_scene(kind):
    w, h, s, ox, cy = 590, 170, 0.34, 0, 85
    if kind == "uniform":
        f = Fig(w, h, "A bubble of uniform width from root to nose")
        f.rect(0, cy - 150 * s, w, 300 * s, LIQ, rx=10)
        f.add(f'<path d="{syn_path(ox, cy, s, 225, 1100, 234, 234)}" fill="{LAV}" stroke="{LAV_D}" stroke-width="3"/>')
        return f.html()
    f = Fig(w, h, f"Measured outline of frame {kind}")
    f.rect(0, cy - 150 * s, w, 300 * s, LIQ, rx=10)
    f.add(f'<path d="{outline_path(kind, s, ox, cy)}" fill="{LAV}" stroke="{LAV_D}" stroke-width="3"/>')
    return f.html()


def split_plot(w=1040, h=520):
    p = Plot(w, h, (0, 4.6), (0, 26), "Stacked area chart against time of the liquid the bubble needs: the taper part rises from 5.7 to 13.8 millilitres per hour, the necking part from zero to 11.1; a bubble of steady shape would need only 4.9 to 6.4, below the inlet flow of 14 to 20", ml=84, mt=50, mb=80)
    p.band_y(14, 20, BLUE, 0.55)
    tap, nk = G("taper"), np.clip(G("necking"), 0, None)
    def area(lo, hi, col):
        up = [(float(p.X(t)), float(p.Y(v))) for t, v in zip(TS, hi)]
        dn = [(float(p.X(t)), float(p.Y(v))) for t, v in zip(TS[::-1], lo[::-1])]
        p.add(f'<path d="M{" L".join(f"{a:.1f} {b:.1f}" for a, b in up + dn)} Z" fill="{col}" opacity="0.9"/>')
    area(np.zeros_like(tap), tap, "#C9BEEA")
    area(tap, tap + nk, "#F3B696")
    p.axes([0, 1, 2, 3, 4], [0, 5, 10, 15, 20, 25], "time after frame 1 (ms)", "liquid the bubble needs (mL/h)", grid=False)
    p.series(TS, G("demand_direct"), INK, 5)
    p.series(TS, G("shape_number") * G("growth"), MINT_T, 4, dash="10 8")
    p.lab(float(p.X(4.05)), float(p.Y(9.0)), "taper", 24, LAV_T, "c", 600)
    p.lab(float(p.X(3.95)), float(p.Y(15.2)), "necking", 24, PEACH_T, "c", 600)
    p.lab(float(p.X(0.12)), float(p.Y(18.6)), "inlet flow: 14 to 20 mL/h", 24, BLUE_T, "l", 600)
    p.lab(float(p.X(2.55)), float(p.Y(24.2)), "total need", 24, INK, "c", 600)
    p.line(float(p.X(3.2)), float(p.Y(23.6)), float(p.X(4.0)), float(p.Y(20.6)), INK, 2)
    p.lab(float(p.X(1.2)), float(p.Y(3.3)), "dashed: a bubble of steady shape", 24, MINT_T, "l", 600)
    return p.html()


def compare_plot():
    p = Plot(800, 480, (0.4, 10.6), (-260, 320), "Mean liquid speed through the gaps for the ten frames: the model (line) and the reconstruction (dots) agree within 12 millimetres per second and both turn negative between frames 7 and 8", ml=96, mt=50, mb=78)
    p.axes(list(range(1, 11)), [-200, -100, 0, 100, 200, 300], "camera frame", "liquid speed in the gaps (mm/s)")
    y0 = float(p.Y(0)); p.line(p.x0, y0, p.x1, y0, INK, 2)
    ks = np.arange(1, 11)
    p.series(ks, UMOD, MINT_D, 5)
    p.dots(ks, UGAP, PEACH_D, 9)
    p.lab(float(p.X(5.3)), float(p.Y(262)), "line: the simple model", 24, MINT_T, "l", 600)
    p.lab(float(p.X(5.3)), float(p.Y(196)), "dots: the neural network", 24, PEACH_T, "l", 600)
    return p.html()


def speed_plot():
    p = Plot(800, 480, (0, 4.6), (60, 260), "Speed of the shoulder against time: the measured speed rises from 156 to 236 millimetres per second, while a bubble of frozen shape would slow from about 150 to about 100", ml=96, mt=50, mb=78)
    p.axes([0, 1, 2, 3, 4], [100, 150, 200, 250], "time after frame 1 (ms)", "speed of the shoulder (mm/s)")
    p.series(TS, G("steady_shape_speed"), MINT_D, 5, dash="10 8")
    p.series(TS, G("shoulder_speed"), LAV_D, 5)
    p.lab(float(p.X(2.2)), float(p.Y(205)), "measured", 24, LAV_T, "c", 600)
    p.lab(float(p.X(2.9)), float(p.Y(88)), "if the shape were frozen", 24, MINT_T, "c", 600)
    return p.html()


def neck_plot():
    p = Plot(1040, 520, (2.0, 5.6), (0, 160), "Width of the neck against time: it thins steadily at 22.5 micrometres per millisecond from 2.5 to 4.5 milliseconds, speeds up after crossing the band of 91 to 100 micrometres at 4.3 to 4.6 milliseconds, and the bubble has broken by 5.5 milliseconds", ml=84, mt=50, mb=80)
    p.band_y(91, 100, BUTTER, 1)
    p.axes([2, 3, 4, 5], [0, 50, 100, 150], "time after frame 1 (ms)", "width of the neck (µm)")
    fr = [k for k in range(6, 12)]
    tt = np.array([(k - 1) * 0.5 for k in fr]); ww = np.array([PN["rows"][k - 1][2] for k in fr])
    a, b = np.polyfit(tt[:5], ww[:5], 1)
    xs = np.array([2.3, 5.5]); p.series(xs, a * xs + b, MUTE, 3, dash="8 8")
    p.series(PN["tt"], PN["ww"], LAV_D, 6)
    p.dots(tt, ww, LAV_D, 9)
    x12 = float(p.X(5.5)); p.series(np.array([5.0, 5.5]), np.array([ww[-1], 0]), PEACH_D, 4, dash="4 9")
    p.circle(x12, float(p.Y(0)), 11, PEACH_D, CARD, 3)
    p.lab(float(p.X(2.1)), float(p.Y(108)), "trigger band: 91 to 100 µm", 24, GOLD_T, "l", 600)
    p.lab(float(p.X(3.05)), float(p.Y(142)), "steady thinning: 22.5 µm per ms", 24, LAV_T, "l", 600)
    p.lab(float(p.X(4.66)), float(p.Y(66)), "then at least twice as fast", 24, PEACH_T, "r", 600)
    p.lab(x12 - 34, float(p.Y(22)), "broken by frame 12", 24, PEACH_T, "r", 600)
    return p.html()


def supply_scene(k):
    w, h, s, ox, cy = 900, 170, 0.515, 6, 85
    r = TAB[k]
    f = bubble_scene(w, h, k, s, ox, cy, f"Frame {k}: liquid from the inlet moves forward past the neck, liquid from beside the head moves backward, and the two streams meet behind the head", wall=6)
    px = lambda x: ox + x * s
    xn, xm, xsh = ROOT_UM + r["neck_x"], ROOT_UM + r["meet_15"], ROOT_UM + r["shoulder"]
    wn = float(width_profile(k, np.array([xn]))[0])
    for sg in (-1, 1):
        y = cy + sg * 118 * s
        f.arrow(px(40), y, px(xm - 40), y, BLUE_D, 5)
        f.arrow(min(px(xsh + 60), w - 14), cy + sg * 136 * s, px(xm + 40), cy + sg * 136 * s, PEACH_D, 5)
        f.circle(px(xm), cy + sg * 127 * s, 9, GOLD_D, CARD, 3)
    f.line(px(xn), cy - wn / 2 * s, px(xn), cy + wn / 2 * s, INK, 4)
    f.lab(px(xn) + 14, cy, f"neck {r['neck_w']:.0f} µm", 24, INK, "l", 600)
    return f.html()


def share_plot():
    q = [10, 14, 15, 16, 20, 25, 30]
    s10 = [58, 41, 37, 32, 15, 0, 0]; s11 = [64, 51, 48, 44, 32, 16, 0]
    p = Plot(1040, 500, (8, 32), (0, 75), "Share of the liquid taken up by the thinning body that arrives backward, against the inlet flow: it falls from about 60 percent at 10 millilitres per hour to zero at 25 to 30; the experiment lies between 14 and 20", ml=84, mt=50, mb=80)
    p.band_x(14, 20, BLUE, 0.7)
    p.band_x(22, 25, BUTTER, 0.9)
    p.axes([10, 15, 20, 25, 30], [0, 25, 50, 75], "inlet flow (mL/h)", "share that arrives backward (%)")
    p.series(q, s11, PEACH_D, 5); p.dots(q, s11, PEACH_D, 8)
    p.series(q, s10, LAV_D, 5); p.dots(q, s10, LAV_D, 8)
    p.lab(float(p.X(17)), float(p.Y(70)), "the experiment", 24, BLUE_T, "c", 600)
    p.lab(float(p.X(23.5)), float(p.Y(70)), "threshold", 24, GOLD_T, "c", 600)
    p.lab(float(p.X(26.2)), float(p.Y(52)), "orange: after 5.0 ms", 24, PEACH_T, "l", 600)
    p.lab(float(p.X(26.2)), float(p.Y(43)), "purple: after 4.5 ms", 24, LAV_T, "l", 600)
    return p.html()


def hrow(ic, tone, ttl):
    return f'<div class="row mid" style="gap:16px">{chip(ic, tone, 56, 32)}<p class="t strong" style="font-size:28px;line-height:1.2">{ttl}</p></div>'


def build():
    divider("d-model", 5, "The model", "A simple control-volume model explains the reversal, and connects it to the pinch-off of the bubble.")

    def tile(sym, tone, txt):
        return f'<div class="card grow" style="padding:22px 26px;gap:6px"><p class="eq c-{tone}" style="font-size:40px">{sym}</p><p class="sm">{txt}</p></div>'
    slide("mo-idea", 5, "A model with four numbers", f'''{idea_scene()}
<div class="grow"></div>
<div class="row" style="gap:20px">
{tile("<i>x</i><sub>s</sub>", "ink", "Length of the body.")}
{tile("<i>A</i><sub>1</sub>, <i>A</i><sub>2</sub>", "ink", "Vapor cross-sections at its two ends.")}
{tile("<i>I</i>", "ink", "Shape factor: 1/2 for a straight taper, near 0 for a thin neck.")}
<div class="card tint bg-mint" style="padding:22px 26px;gap:6px;width:560px"><p class="sm strong">Bookkeeping of volume</p><p class="sm c-ink">How these numbers change in time gives the liquid the bubble needs. No assumption about flow, viscosity or pressure.</p></div>
</div>''')

    def term(kind, tone, ttl, sym, txt, eff, i):
        return card(term_scene(kind) + f'<div class="row mid" style="gap:14px;justify-content:space-between"><h3>{ttl}</h3><p class="pill bg-{tone}">{eff}</p></div>{eq(sym, 32)}<p class="t" style="font-size:27px">{txt}</p>', "", "padding:22px;gap:10px;width:544px", i=i)
    slide("mo-terms", 5, "Three ways a change of shape moves liquid", f'''<div class="row" style="gap:16px;justify-content:space-between">
{term("taper", "peach", "Taper", "(1 − <i>I</i>) Δ<i>A</i> · d<i>x</i><sub>s</sub>/d<i>t</i>", "The head moves on and leaves a thinner body behind.", "needs liquid", 0)}
{term("neck", "peach", "Necking", "− <i>x</i><sub>s</sub> Δ<i>A</i> · d<i>I</i>/d<i>t</i>", "The body gets slimmer between its two ends.", "needs liquid", 1)}
{term("head", "blue", "Head widening", "− <i>x</i><sub>s</sub> <i>I</i> · d<i>A</i><sub>2</sub>/d<i>t</i>", "A head that still widens takes room and pushes liquid forward.", "pushes liquid", 2)}
</div>
<div class="grow"></div>
<div class="row mid" style="gap:28px">
<p class="sm" style="width:760px">Dashed: the bubble a moment earlier. Solid: the bubble now. Vertical line: a section fixed in space. Orange: room that opened upstream. Green: room that was taken.</p>
<div class="card tint bg-lav grow" style="padding:20px 28px">{eq("<i>D</i> = taper + necking + head widening", 36)}</div>
</div>''')

    def pirow(kind, val, txt):
        return f'<div class="row mid" style="gap:28px">{pi_scene(kind)}<div class="col" style="gap:2px"><p class="num2" style="font-size:44px">Π = {val}</p><p class="sm">{txt}</p></div></div>'
    slide("mo-shape", 5, "A steady shape: one number decides", f'''<div class="row grow" style="gap:48px">
<div class="col" style="gap:20px;width:900px">
{pirow("uniform", "0", "Uniform width: no backflow at any inlet flow.")}
{pirow(1, "0.41", "The recorded bubble, first frame.")}
{pirow(10, "0.86", "The recorded bubble, last frame.")}
<p class="sm">The shape number Π is large for a thin body behind a wide head.</p>
</div>
<div class="col grow" style="gap:20px">
<div class="card tint bg-lav" style="padding:26px 30px;gap:8px">
<div class="eqrow">{eq("<i>Q</i><sub>in</sub> &lt; Π · <i>V̇</i>", 44)}</div>
<p class="sm c-ink">Backflow if the inlet flow is smaller than the shape number times the vapor production.</p>
</div>
<div class="card" style="padding:26px 30px;gap:8px">
<p class="sm strong">In a heated channel: a threshold in the boiling number</p>
<div class="eqrow">{eq("<i>Bl</i> &gt;", 36)}{frac("<i>ρ</i><sub>v</sub>", "<i>ρ</i><sub>l</sub>", 32)}{eq("·", 36)}{frac("<i>W H</i>", "<i>P</i><sub>h</sub> <i>L</i><sub>h</sub>", 32)}{eq("·", 36)}{frac("1", "<i>η</i><sub>q</sub> Π", 32)}</div>
<p class="sm">Heat flux compared with the flow. The threshold is set by the density ratio, the channel geometry, the shape of the bubble and the share of the heat that makes vapor.</p>
</div>
<div class="grow"></div>
<p class="sm">This is a limiting case. The recorded bubble changes its shape and does not reach it.</p>
</div>
</div>''')

    slide("mo-split", 5, "Necking causes the reversal", f'''<div class="row grow" style="gap:44px">
{split_plot()}
<div class="col grow" style="gap:18px">
<div class="col" style="gap:4px"><p class="num2 c-peach">20.7 of 23.5 mL/h</p><p class="sm">of the need in the last frame is due to necking. It acts twice: it opens room itself, and it makes the bubble lengthen faster.</p></div>
<div class="grow"></div>
<div class="card tint bg-soft" style="padding:22px 28px;gap:6px"><p class="sm strong">How to read it</p><p class="sm">The height of the colored area is the liquid the bubble needs. Purple is the part from taper, orange the part from necking. Above the blue band, the inlet cannot keep up.</p></div>
<div class="card tint bg-peach" style="padding:22px 28px;gap:6px"><p class="sm strong">What it tells us</p><p class="sm c-ink">A bubble of steady shape would need only 4.9 to 6.4 mL/h and would never reverse the flow. The head is confined from the first frame. The reversal comes when the body necks.</p></div>
</div>
</div>''')

    slide("mo-compare", 5, "The model agrees with the reconstruction", f'''<div class="row" style="gap:64px">{compare_plot()}{speed_plot()}</div>
<div class="grow"></div>
<div class="row" style="gap:64px">
<div class="card tint bg-mint" style="padding:22px 28px;gap:6px;width:800px"><p class="sm strong">Flow through the gaps</p><p class="sm c-ink">The four-number model and the neural network give the same speed, within 12 mm/s in every frame. Both reverse between frames 7 and 8.</p></div>
<div class="card tint bg-lav" style="padding:22px 28px;gap:6px;width:800px"><p class="sm strong">Speed of the bubble</p><p class="sm c-ink">With a frozen shape the bubble would slow down, because it makes less vapor. It speeds up instead: the change of shape accelerates it.</p></div>
</div>''')

    slide("mo-pinch", 5, "Necking is the first stage of pinch-off", f'''<div class="row grow" style="gap:44px">
{neck_plot()}
<div class="col grow" style="gap:14px">
<div class="card tint bg-butter" style="padding:20px 28px;gap:6px">
<p class="sm strong">A known trigger for confined gas threads</p>
<div class="eqrow">{eq("<i>w</i><sub>crit</sub> =", 36)}{frac("<i>h</i> · <i>w</i>", "<i>h</i> + <i>w</i>", 32)}{eq("= 91 to 100 µm", 36)}</div>
<p class="sm c-ink">h: channel depth, w: width at the tip. Below this width, capillarity pulls liquid toward the neck (van Steijn, Kleijn, Kreutzer, 2009).</p>
</div>
<div class="grow"></div>
<div class="card tint bg-soft" style="padding:22px 28px;gap:6px"><p class="sm strong">How to read it</p><p class="sm">Each dot is the narrowest width of the body in one frame. The dashed line continues the steady thinning.</p></div>
<div class="card tint bg-peach" style="padding:22px 28px;gap:6px"><p class="sm strong">What it tells us</p><p class="sm c-ink">The neck thins steadily, then collapses. The speed-up starts at 4.3 to 4.6 ms, just where the neck reaches the known trigger width.</p></div>
</div>
</div>''')

    def srow(k):
        return f'<div class="row mid" style="gap:20px"><p class="sm strong" style="width:110px">frame {k}</p>{supply_scene(k)}</div>'
    slide("mo-supply", 5, "The backflow feeds the thinning body", f'''<div class="row grow" style="gap:40px">
<div class="col" style="gap:14px;width:1030px">{srow(8)}{srow(10)}{srow(11)}
<p class="sm">Blue: liquid from the inlet. Orange: liquid coming backward. Yellow dots: where the two streams meet (inlet flow 15 mL/h).</p>
</div>
<div class="col grow" style="gap:18px">
{card(hrow("Droplet", "blue", "The inlet feeds the neck") + '<p class="sm">12 to 13 of the 15 mL/h still pass the neck forward.</p>', "", "padding:22px 26px;gap:10px", i=0)}
{card(hrow("ArrowTurnBackward", "peach", "The backflow fills the rest") + '<p class="sm">It meets the forward stream 300 to 445 µm past the neck, in the room that opens behind the head.</p>', "", "padding:22px 26px;gap:10px", i=1)}
{card(hrow("Timer01", "butter", "It starts before the trigger") + '<p class="sm">By 0.2 to 1.6 ms. A gas thread is squeezed by the incoming liquid. This bubble thins by itself, faster than the inlet can follow.</p>', "", "padding:22px 26px;gap:10px", i=2)}
</div>
</div>''')

    slide("mo-inlet", 5, "The inlet flow sets how much comes backward", f'''<div class="row grow" style="gap:44px">
{share_plot()}
<div class="col grow" style="gap:18px">
<div class="row" style="gap:24px">
<div class="col grow" style="gap:4px"><p class="num2">+0.2 ms</p><p class="sm">later start of the backflow for each extra mL/h.</p></div>
<div class="col grow" style="gap:4px"><p class="num2">12.9 nL</p><p class="sm">needed by the thinning body. The inlet brings 9.7 to 13.9 nL.</p></div>
</div>
<div class="grow"></div>
<div class="card tint bg-soft" style="padding:22px 28px;gap:6px"><p class="sm strong">How to read it</p><p class="sm">We keep the measured outlines and change only the inlet flow in the mass balance. Each curve is the share of the liquid taken up by the body that arrives backward.</p></div>
<div class="card tint bg-butter" style="padding:22px 28px;gap:6px"><p class="sm strong">What it tells us</p><p class="sm c-ink">More inlet flow gives a later and weaker backflow. Above about 22 to 25 mL/h it would start only at the trigger, as for a gas thread. This is a prediction from one event.</p></div>
</div>
</div>''')

    def pred(n, ic, tone, ttl, txt, i):
        return card(f'<div class="row mid" style="gap:20px">{chip(ic, tone, 72, 40)}<p class="num2 c-mute">{n}</p></div><h3>{ttl}</h3><p class="t">{txt}</p>', "", "padding:36px;gap:16px;flex:1", i=i)
    slide("mo-predict", 5, "Three predictions that can be tested", f'''<div class="row" style="gap:28px">
{pred("1", "Ruler", "butter", "The trigger width stays the same", "Near 91 to 100 µm, because it depends on the channel and the tip, not on the flow.", 0)}
{pred("2", "Timer01", "blue", "The lead time shrinks", "The time between the start of the backflow and the trigger gets shorter as the inlet flow rises.", 1)}
{pred("3", "Flag01", "peach", "A threshold exists", "Above about 22 to 25 mL/h there is no backflow before the trigger.", 2)}
</div>
<div class="grow"></div>
<div class="card tint bg-soft" style="padding:26px 32px"><p class="t">The backflow shows how the neck is supplied. The test needs recordings at two or three other inlet flows.</p></div>''')

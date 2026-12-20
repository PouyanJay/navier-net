import json, pickle
from lib import *

CV = json.load(open("./paper/flow-reversal/evidence/cv_model.json"))
SER = CV["series"]["full"]
TS = np.array([r["t_ms"] for r in SER])
QC = np.array([r["demand_direct"] for r in SER])
QIN = np.array([CV["pinn"][str(k)]["q_in"] for k in range(1, 11)])
UGAP = [CV["pinn"][str(k)]["u_field"] for k in range(1, 11)]
UMOD = [CV["pinn"][str(k)]["u_model"] for k in range(1, 11)]
FT = np.arange(10) * 0.5
DL = "./studies/drain-loss/ghost15/step12000"
SHAPES = pickle.load(open(f"{DL}/shapes_tol5.pkl", "rb"))["ghost15_12k"]["frames"]
DRAIN = [json.load(open(f"{DL}/summary/split.json"))["ghost15_12k"][str(k)]["drained_Pa"] for k in range(1, 11)]
OV_DRAIN = [float(SHAPES[k]["drain"][2]) for k in range(1, 11)]
OV_NONE = [float(SHAPES[k]["none"][2]) for k in range(1, 11)]


def statement_fig():
    w, h, top = 1664, 370, 60
    f = Fig(w, h, "Reconstructed velocity of the liquid in frame 10: forward almost everywhere, and backward in the two narrow gaps beside the head of the bubble")
    f.line(1447, 40, 1447, top + 22, "#F3C3A5", 3); f.circle(1447, top + 22, 6, "#F3C3A5")
    f.lab(1660, 22, "backward, in the gaps beside the head", 24, "#F3C3A5", "r", 600)
    f.line(330, 44, 330, top + 40, "#BBD3F0", 3); f.circle(330, top + 40, 6, "#BBD3F0")
    f.lab(330, 22, "forward", 24, "#BBD3F0", "c", 600)
    out = f.html()
    img = f'<img src="{IMG["vel10"]}" alt="Map of the reconstructed liquid velocity around the bubble in frame 10, with flow lines: blue where the liquid moves forward, orange where it moves backward beside the head" style="position:absolute;left:0;top:{top}px;width:1664px;height:290px;object-fit:fill">'
    return out.replace("<svg ", img + "<svg ", 1)


def regime_map():
    """When is there backflow: time (stage of growth) against inlet flow, split by the liquid the bubble needs."""
    p = Plot(760, 384, (0, 4.6), (0, 30), "Map of when the liquid beside the head flows backward, with time after the first image on the horizontal axis and inlet flow on the vertical axis. A rising curve, the liquid the bubble needs, splits the map: above it the flow is forward everywhere, below it the flow is backward beside the head. For the inlet flow of the experiment, 14 to 20 millilitres per hour, the curve is crossed between 3.0 and 4.1 milliseconds", ml=74, mr=16, mt=44, mb=74)
    X, Y = p.X, p.Y
    cur = " L".join(f"{float(X(t)):.1f} {float(Y(q)):.1f}" for t, q in zip(TS, QC))
    xa, xb = float(X(TS[0])), float(X(TS[-1]))
    p.rect(p.x0, p.y1, p.x1 - p.x0, p.y0 - p.y1, "#E3ECF8")
    p.add(f'<path d="M{xa:.1f} {p.y0:.1f} L{cur} L{xb:.1f} {p.y0:.1f} Z" fill="{PEACH}"/>')
    p.rect(xb, p.y1, p.x1 - xb, p.y0 - p.y1, "#FFFEFB")
    p.axes([0, 1, 2, 3, 4], [0, 10, 20, 30], "time after the first image (ms): the bubble grows", "inlet flow (mL/h)", grid=False)
    for q in (14, 20):
        p.line(p.x0, float(Y(q)), xb, float(Y(q)), BLUE_T, 2, dash="8 7")
    p.add(f'<path d="M{cur}" fill="none" stroke="{INK}" stroke-width="5" stroke-linejoin="round" stroke-linecap="round"/>')
    for t, q, lab_ in ((3.04, 14.0, "3.0 ms"), (4.08, 20.0, "4.1 ms")):
        p.circle(float(X(t)), float(Y(q)), 9, PEACH_D, CARD, 3)
    p.lab(float(X(0.12)), float(Y(26.5)), "forward everywhere", 26, BLUE_T, "l", 600)
    p.lab(float(X(0.12)), float(Y(17.0)), "this experiment: 14 to 20 mL/h", 24, BLUE_T, "l")
    p.lab(float(X(4.45)), float(Y(4.6)), "backward beside the head", 26, PEACH_T, "r", 600)
    p.lab(float(X(0.12)), float(Y(12.5)), "what the bubble needs", 24, INK, "l", 600)
    return p.html()


def gap_bars():
    p = Plot(1000, 500, (0.3, 10.7), (-260, 330), "Bar chart of the mean liquid speed in the gaps beside the head for the ten frames: 271, 146, 135, 115, 86, 75 and 45 millimetres per second forward in frames 1 to 7, then 19, 97 and 213 millimetres per second backward in frames 8 to 10", ml=100, mt=50, mb=80)
    for v in (-200, -100, 100, 200, 300):
        y = float(p.Y(v)); p.line(p.x0, y, p.x1, y, "#ECE6DA", 2); p.lab(p.x0 - 14, y, f"{v}", 24, MUTE, "r")
    y0 = float(p.Y(0))
    for k, u in enumerate(UGAP, 1):
        x = float(p.X(k)); y = float(p.Y(u))
        col = BLUE_D if u > 0 else PEACH_D
        p.rect(x - 30, min(y, y0), 60, abs(y - y0), col, rx=6)
        p.lab(x, y - 20 if u > 0 else y + 22, f"{u:+.0f}".replace("+", "").replace("-", "−"), 24, BLUE_T if u > 0 else PEACH_T, "c", 600)
        p.lab(x, p.y0 + 26, str(k), 24, MUTE, "c")
    p.line(p.x0, y0, p.x1, y0, INK, 3)
    p.lab(p.x0 - 14, y0, "0", 24, INK, "r", 600)
    p.lab((p.x0 + p.x1) / 2, p.h - 16, "camera frame (one every 0.5 ms)", 24, MUTE, "c")
    p.lab(p.x0 - 86, 16, "mean liquid speed in the gaps beside the head (mm/s)", 24, MUTE, "l")
    p.lab(p.x1 - 6, float(p.Y(250)), "forward", 24, BLUE_T, "r", 600)
    p.lab(p.x0 + 16, float(p.Y(-200)), "backward", 24, PEACH_T, "l", 600)
    return p.html()


def mass_scene():
    s, ox, cy = 0.9, 55, 190
    f = Fig(1664, 380, "Top view of the bubble a moment earlier (dashed) and now (solid), with a fixed section across the channel: upstream of the section the bubble has become thinner, liquid must fill the room that opened, and what the inlet cannot bring arrives backward through the gaps")
    px = lambda x: ox + x * s
    channel(f, ox, cy - 135, VIEW_UM * s, 270)
    xsec = 1157.0 + ROOT_UM
    f.add(f'<clipPath id="{f.uid}a"><rect x="{ox}" y="{cy - 135}" width="{xsec * s}" height="270"/></clipPath>')
    f.add(f'<clipPath id="{f.uid}b"><rect x="{ox}" y="{cy - 135}" width="{VIEW_UM * s}" height="270"/></clipPath>')
    f.add(f'<path d="{outline_path(9, s, ox, cy)}" fill="{PEACH}" stroke="none" clip-path="url(#{f.uid}a)"/>')
    f.add(f'<path d="{outline_path(10, s, ox, cy)}" fill="{LAV}" stroke="{LAV_D}" stroke-width="3" clip-path="url(#{f.uid}b)"/>')
    f.add(f'<path d="{outline_path(9, s, ox, cy)}" fill="none" stroke="{INK}" stroke-width="2" stroke-dasharray="8 8"/>')
    f.line(px(xsec), cy - 150, px(xsec), cy + 150, INK, 3, dash="12 9")
    for y in (cy - 70, cy, cy + 70):
        f.arrow(px(20), y, px(150), y, BLUE_D, 5)
    for sg in (-1, 1):
        f.arrow(px(xsec + 190), cy + sg * 122, px(xsec + 20), cy + sg * 122, PEACH_D, 5)
    f.lab(px(xsec), cy - 170, "fixed section", 24, INK, "c", 600)
    f.lab(px(20), cy + 168, "the inlet brings Q<sub>in</sub>", 24, BLUE_T, "l", 600)
    xr = 1000.0
    f.line(px(xr), cy - 92, px(xr - 60), cy - 160, PEACH_T, 2); f.circle(px(xr), cy - 92, 5, PEACH_T)
    f.lab(px(xr - 60), cy - 176, "room that opened as the bubble got thinner: D", 24, PEACH_T, "c", 600)
    f.lab(px(xsec + 30), cy + 168, "the rest comes backward", 24, PEACH_T, "l", 600)
    f.lab(px(620), cy, "bubble now", 24, LAV_T, "c", 600)
    f.lab(px(800), cy + 168, "dashed outline: the bubble 0.5 ms earlier", 24, INK, "c")
    return f.html()


def critical_plot():
    p = Plot(1040, 520, (0, 4.6), (0, 30), "Line chart against time: the liquid the bubble needs upstream of its head rises from about 5 to 23.5 millilitres per hour, and crosses the inlet flow of 14 to 20 millilitres per hour between 3.0 and 4.1 milliseconds", ml=84, mt=50, mb=80)
    p.band_y(14, 20, BLUE, 0.85)
    p.axes([0, 1, 2, 3, 4], [0, 10, 20, 30], "time after frame 1 (ms)", "flow rate (mL/h)")
    p.series(FT, QIN, LAV_D, 4, dash="3 9")
    p.series(TS, QC, INK, 6)
    p.dots(FT, np.interp(FT, TS, QC), INK, 7)
    for t, q in ((3.04, 14.0), (4.08, 20.0)):
        x, y = float(p.X(t)), float(p.Y(q))
        p.line(x, y, x, p.y0, PEACH_D, 3, dash="8 8")
        p.circle(x, y, 10, PEACH_D, CARD, 3)
    p.lab(float(p.X(0.12)), float(p.Y(17.9)), "what the inlet brings: 14 to 20 mL/h", 24, BLUE_T, "l", 600)
    p.lab(float(p.X(2.5)), float(p.Y(7.6)), "what the bubble needs", 24, INK, "c", 600)
    p.lab(float(p.X(3.56)), float(p.Y(3.2)), "backflow starts", 24, PEACH_T, "c", 600)
    p.lab(float(p.X(3.56)), float(p.Y(1.2)), "3.0 to 4.1 ms", 24, PEACH_T, "c", 600)
    p.lab(float(p.X(0.12)), float(p.Y(12.2)), "dotted: inflow learned by the network", 24, LAV_T, "l")
    return p.html()


def shape_scene(k):
    w, h, s, ox, cy = 780, 164, 0.51, 12, 82
    f = Fig(w, h, f"Frame {k}: the measured bubble, the outline rebuilt from the reconstructed edge pressure with the small correction, and the outline rebuilt without it")
    sh = SHAPES[k]
    def path(x, y):
        up = [(ox + (a - 200) * s, cy - b * s) for a, b in zip(x, y)]
        lo = [(a, 2 * cy - b) for a, b in up[::-1]]
        return "M" + " L".join(f"{a:.1f} {b:.1f}" for a, b in up + lo) + " Z"
    f.rect(0, 0, w, h, LIQ, rx=14)
    f.add(f'<path d="{path(*sh["real"][:2])}" fill="{LAV}" stroke="none"/>')
    f.add(f'<path d="{path(*sh["none"][:2])}" fill="none" stroke="{BLUE_D}" stroke-width="3" stroke-dasharray="9 7"/>')
    f.add(f'<path d="{path(*sh["drain"][:2])}" fill="none" stroke="{PEACH_D}" stroke-width="4"/>')
    return f.html()


def overlap_plot():
    p = Plot(840, 300, (0.5, 10.5), (0.7, 1.0), "Line chart of the overlap between the rebuilt and the measured bubble for the ten frames: with the correction it stays between 0.92 and 0.97; without it, it falls to 0.89, 0.83 and 0.78 in frames 8, 9 and 10", ml=84, mt=46, mb=74)
    p.axes(list(range(1, 11)), [0.7, 0.8, 0.9, 1.0], "camera frame", "overlap of rebuilt and real shape (1 = identical)")
    ks = np.arange(1, 11)
    p.series(ks, OV_NONE, BLUE_D, 4, dash="9 7"); p.dots(ks, OV_NONE, BLUE_D, 6)
    p.series(ks, OV_DRAIN, PEACH_D, 5); p.dots(ks, OV_DRAIN, PEACH_D, 7)
    p.lab(float(p.X(7.9)), float(p.Y(0.985)), "with the correction", 24, PEACH_T, "c", 600)
    p.lab(float(p.X(7.0)), float(p.Y(0.78)), "without it", 24, BLUE_T, "c", 600)
    return p.html()


def meter(n):
    dots = "".join(f'<div style="width:26px;height:26px;border-radius:50%;background:{MINT_D if i < n else "#E6DFD2"}"></div>' for i in range(4))
    return f'<div class="row mid" style="gap:10px;flex:none">{dots}</div>'


def build():
    divider("d-results", 4, "Results", "What the reconstruction shows, when and why the flow turns, and how every result is checked.")

    # fields sheet: 3 columns of 500 px, gaps 32; 4 rows of 87 px, gaps 14; drawn at left 100, top 44
    labs = ""
    for c, t in enumerate(("Pressure of the liquid", "Velocity along the channel", "Temperature above boiling")):
        labs += f'<p class="lab sm strong" style="left:{100 + c * 532}px;top:0;width:500px;text-align:center">{t}</p>'
    for r, k in enumerate((2, 5, 8, 10)):
        labs += f'<p class="lab sm" style="left:0;top:{44 + r * 101 + 28}px;width:90px">frame {k}</p>'
    def bar(c, grad, lo, hi):
        return (f'<div class="row mid" style="position:absolute;left:{100 + c * 532}px;top:446px;width:500px;gap:14px;justify-content:center">'
                f'<p class="sm">{lo}</p><div style="width:200px;height:16px;border-radius:8px;background:linear-gradient(90deg,{grad})"></div><p class="sm">{hi}</p></div>')
    bars = (bar(0, "#3F6FAE,#8FB2DE,#EEF3FA", "−240 Pa", "−60 Pa")
            + bar(1, "#D9703F,#F3B696,#FBF9F5,#A9C6E8,#4F7FBF", "backward", "forward")
            + bar(2, "#FFFCF2,#F6DB95,#DC962F", "0 K", "1.4 K"))
    def note(c, tone, txt):
        return f'<div class="card tint bg-{tone}" style="width:500px;padding:20px 24px;margin-left:{100 if c == 0 else 0}px"><p class="sm c-ink">{txt}</p></div>'
    slide("re-fields", 4, "The reconstructed fields", f'''<div class="fig" style="width:1664px;height:490px">
<img src="{IMG["fields"]}" alt="Twelve maps of the liquid around the bubble in frames 2, 5, 8 and 10: pressure, velocity along the channel with flow lines, and temperature above boiling" style="position:absolute;left:100px;top:44px;width:1564px;height:390px;object-fit:fill">
{labs}{bars}
</div>
<div class="grow"></div>
<div class="row" style="gap:32px">
{note(0, "blue", "Darker = lower pressure. The liquid is everywhere below the vapor pressure, and its pressure follows the curvature of the edge.")}
{note(1, "peach", "Blue = forward, orange = backward. From frame 8 on, an orange zone appears beside the head.")}
{note(2, "butter", "Darker = warmer. The liquid warms up downstream, by up to 1.4 K above boiling.")}
</div>''')

    def vel(img, ttl, sub, col, alt):
        return (f'<div class="col" style="gap:8px"><div class="row mid" style="gap:14px"><p class="sm strong" style="color:{col}">{ttl}</p><p class="sm" style="color:#C9D0E0">{sub}</p></div>'
                f'<img src="{IMG[img]}" alt="{alt}" style="width:800px;height:139px;object-fit:fill;border-radius:10px"></div>')
    def cond(ic, tone, ttl, txt):
        return f'<div class="card tint bg-{tone} grow" style="padding:16px 24px;gap:4px"><div class="row mid" style="gap:12px">{icon(ic, 32, INK)}<p class="sm strong">{ttl}</p></div><p class="sm c-ink">{txt}</p></div>'
    write("re-statement", f'''<section id="re-statement" class="p4 dark" data-transition="fade">
<p class="eyebrow">The discovery</p>
<h2 style="margin-bottom:10px">Beside the head, the liquid flows backward</h2>
<p class="t" style="color:#C9D0E0;margin-bottom:22px">Not always: it depends on the stage of growth and on the inlet flow.</p>
<div class="row" style="gap:40px;align-items:stretch">
<div class="col" style="gap:20px;width:800px;justify-content:space-between">
{vel("vel06", "Early in the growth", "frame 6, 2.5 ms: forward everywhere", "#BBD3F0", "Map of the reconstructed liquid velocity around the bubble in frame 6, with flow lines: blue everywhere, the liquid moves forward on all sides of the bubble")}
{vel("vel10", "Late in the growth", "frame 10, 4.5 ms: backward beside the head", "#F3C3A5", "Map of the reconstructed liquid velocity around the bubble in frame 10, with flow lines: blue where the liquid moves forward, orange where it moves backward in the two gaps beside the head")}
</div>
<div class="card grow" style="padding:14px 18px 10px">{regime_map()}</div>
</div>
<div class="grow"></div>
<div class="row" style="gap:20px">
{cond("Clock01", "soft", "Stage of growth", "Early: forward everywhere. Backflow comes late, once the body necks.")}
{cond("TrendingUp", "blue", "More inlet flow", "Later and weaker. At 20 mL/h it starts at 4.1 ms. Above 23.5 mL/h: none in these frames.")}
{cond("ArrowTurnBackward", "peach", "Less inlet flow", "Earlier and stronger. At 14 mL/h it starts at 3.0 ms.")}
</div>
{foot()}
</section>''')

    slide("re-backflow", 4, "When the flow turns", f'''<div class="row grow" style="gap:48px">
{gap_bars()}
<div class="col grow" style="gap:20px">
<div class="col" style="gap:6px"><p class="num c-peach">−213</p><p class="t">mm/s in frame 10: as fast backward as the nose moves forward.</p></div>
<div class="grow"></div>
<div class="card tint bg-soft" style="padding:24px 28px;gap:6px"><p class="sm strong">How to read it</p><p class="sm">Each bar is one camera frame. A bar pointing up means the liquid in the gaps moves forward. A bar pointing down means it moves backward.</p></div>
<div class="card tint bg-peach" style="padding:24px 28px;gap:6px"><p class="sm strong">What it tells us</p><p class="sm c-ink">The liquid slows down from frame to frame, stops between frames 7 and 8, and then runs backward faster and faster.</p></div>
</div>
</div>''')

    slide("re-mass", 4, "Why it must happen: mass conservation", f'''{mass_scene()}
<div class="grow"></div>
<div class="row" style="gap:24px">
<div class="card tint bg-blue" style="padding:26px 32px;gap:8px;width:700px">
{eq("<i>Q</i><sub>liquid</sub> = <i>Q</i><sub>in</sub> − <i>D</i>", 44)}
<p class="sm c-ink">liquid through the section = what the inlet brings − what the thinning bubble takes up. If the bubble needs more than the inlet brings, the result is negative: backflow.</p>
</div>
<div class="card grow" style="padding:26px 32px;gap:10px">
{head_row("Idea01", "butter", "Think of a syringe")}
<p class="sm">A bubble that gets thinner makes room, like a plunger being pulled. Liquid must fill that room. If the inlet cannot deliver fast enough, the rest is drawn in from the other side.</p>
</div>
</div>''')

    slide("re-critical", 4, "The critical inflow", f'''<div class="row grow" style="gap:44px">
{critical_plot()}
<div class="col grow" style="gap:18px">
<div class="card tint bg-soft" style="padding:22px 28px;gap:6px"><p class="sm strong">How to read it</p><p class="sm">The dark curve is the liquid that the bubble needs upstream of its head. The blue band is what the inlet can bring. Where the curve climbs above the inlet flow, the missing liquid has to come backward.</p></div>
<div class="card tint bg-peach" style="padding:22px 28px;gap:6px"><p class="sm strong">What it tells us</p><p class="sm c-ink">The need grows from 5 to 23.5 mL/h. For every inlet flow in the measured range, backflow starts between 3.0 and 4.1 ms.</p></div>
<div class="card tint bg-mint" style="padding:22px 28px;gap:6px"><p class="sm strong">Robust</p><p class="sm c-ink">It uses only the outlines and mass conservation: no network, no force model. Shifting the whole outline by 10 µm changes it by less than 0.3%.</p></div>
</div>
</div>''')

    tiles = "".join(f'<div class="col" style="gap:2px"><p class="num2" style="font-size:38px">{n}</p><p class="sm">{t}</p></div>' for n, t in [("≤ 0.2 Pa", "frames 1 to 7"), ("0.5 and 0.9 Pa", "frames 8 and 9"), ("8.3 Pa", "frame 10")])
    slide("re-forces", 4, "Do the forces agree with the shape?", f'''<div class="row" style="gap:44px">
<div class="col" style="gap:8px">
<p class="sm strong">Frame 5: the rebuilt outline lies on the real bubble</p>
{shape_scene(5)}
<p class="sm strong" style="margin-top:6px">Frame 10: a small correction puts the head in place</p>
{shape_scene(10)}
</div>
<div class="col grow" style="gap:8px">
{overlap_plot()}
<p class="sm strong">Size of the correction that is needed (pressure on the edge)</p>
<div class="row" style="gap:56px">{tiles}</div>
</div>
</div>
<div class="grow"></div>
{read_strip("We take the reconstructed liquid pressure on the edge and rebuild the shape that this pressure would give. Orange: rebuilt with a small pressure correction. Dashed blue: rebuilt without it.", "Up to frame 7 the forces of the flat model explain the shape almost perfectly. In frame 10 a correction of 8.3 Pa completes the picture: it is the share carried by the third dimension.", "mint")}''')

    def chk(ic, tone, ttl, how, num, unit, i):
        return card(f'<div class="row mid" style="gap:26px">{chip(ic, tone, 60, 34)}<div class="col" style="width:440px"><p class="t strong" style="line-height:1.2">{ttl}</p></div><p class="t grow" style="font-size:27px">{how}</p><div class="col" style="width:370px;gap:0;align-items:flex-end"><p class="num2 c-mint" style="font-size:44px">{num}</p><p class="sm" style="text-align:right">{unit}</p></div></div>', "", "padding:11px 30px", i=i)
    rows = (chk("BalanceScale", "peach", "Backward flow beside the head", "Follows from the outlines and mass conservation alone. The flow found by the network agrees with it.", "0.5 mm/s", "largest difference", 0)
            + chk("Repeat", "lav", "Forces on the edge", "The forces found by the network rebuild the filmed bubble in all ten frames.", "0.92 to 0.97", "overlap of the shapes", 1)
            + chk("Calculator01", "butter", "The cause: necking", "An independent, simple model gives the same gap flow as the network, frame by frame.", "12 mm/s", "largest difference", 2)
            + chk("Ruler", "blue", "The rule for backflow", "Shifting the whole traced outline by 10 µm barely moves the critical inflow.", "under 0.3%", "change of the result", 3)
            + chk("ViewOffSlash", "mint", "A blinded frame", "Frame 6 was hidden from the solver. The motion it follows still passes through that outline.", "0.5 µm", "from the hidden outline", 4))
    slide("re-trust", 4, "Every result is checked from more than one side", f'''<div class="col" style="gap:10px">{rows}</div>
<div class="grow"></div>
<div class="card tint bg-mint" style="padding:14px 30px"><div class="row mid" style="gap:18px">{icon("Microscope", 38, MINT_T)}<p class="t c-ink" style="font-size:27px">Natural next step: a direct velocity measurement beside the head. The criterion says exactly where and when to look.</p></div></div>''')

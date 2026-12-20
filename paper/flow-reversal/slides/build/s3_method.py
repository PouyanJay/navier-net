from lib import *

SERIF = "'STIX Two Text',Georgia,serif"


def depth_scene():
    w, h = 520, 470
    f = Fig(w, h, "Side view across the depth of the channel: the real velocity is fastest in the middle and zero at the floor and the cover; the model keeps only its average over the depth")
    f.rect(20, 60, 480, 16, WALL, rx=4)
    f.rect(20, 76, 480, 170, LIQ)
    f.rect(20, 246, 480, 16, PEACH_D, rx=4)
    x0 = 70
    f.line(x0, 82, x0, 240, BLUE_D, 3)
    for i in range(7):
        y = 92 + i * 23
        t = (y - 161) / 85.0
        ln = 250 * (1 - t * t)
        f.arrow(x0, y, x0 + max(ln, 26), y, BLUE_D, 4)
    f.lab(260, 30, "real velocity across the depth", 24, BLUE_T, "c", 600)
    f.line(455, 84, 455, 238, INK, 2); f.circle(455, 84, 4, INK); f.circle(455, 238, 4, INK)
    f.lab(260, 290, "cover above, heated floor below, 150 µm apart", 24, MUTE, "c")
    f.arrow(260, 318, 260, 356, INK, 4)
    f.rect(20, 372, 480, 60, LIQ, rx=10)
    f.line(x0, 382, x0, 422, BLUE_D, 3)
    f.arrow(x0, 402, x0 + 170, 402, BLUE_D, 6)
    f.lab(270, 402, "one average value", 24, BLUE_T, "l", 600)
    f.lab(260, 454, "what the model computes", 24, MUTE, "c")
    return f.html()


def law(ic, tone, name, equation, words, i):
    return card(f'<div class="row mid" style="gap:22px">{chip(ic, tone, 64, 36)}<div class="col grow" style="gap:4px"><p class="sm strong">{name}</p>{eq(equation, 36)}</div></div><p class="sm">{words}</p>', "", "padding:22px 30px;gap:10px", i=i)


def curvature_scene():
    w, h = 760, 330
    f = Fig(w, h, "Two views of the curved edge of the bubble: seen from above the edge curves in the plane of the image, and seen from the side it curves between the floor and the cover")
    # top view
    f.rect(0, 40, 350, 230, LIQ, rx=14)
    f.add(f'<path d="M0 93 L238 93 A62 62 0 0 1 238 217 L0 217 Z" fill="{LAV}" stroke="{LAV_D}" stroke-width="3"/>')
    f.add(f'<circle cx="238" cy="155" r="62" fill="none" stroke="{INK}" stroke-width="2" stroke-dasharray="6 7"/>')
    f.line(238, 155, 300, 155, INK, 2); f.circle(238, 155, 4, INK)
    f.lab(175, 16, "seen from above", 24, INK, "c", 600)
    f.lab(175, 300, "curvature in the image plane", 24, MUTE, "c")
    # side view
    f.rect(410, 40, 350, 16, WALL, rx=4)
    f.rect(410, 56, 350, 198, LIQ)
    f.rect(410, 254, 350, 16, WALL, rx=4)
    f.add(f'<path d="M410 56 L510 56 A100 99 0 0 1 510 254 L410 254 Z" fill="{LAV}" stroke="{LAV_D}" stroke-width="3"/>')
    f.add(f'<circle cx="510" cy="155" r="100" fill="none" stroke="{INK}" stroke-width="2" stroke-dasharray="6 7"/>')
    f.line(510, 155, 610, 155, INK, 2); f.circle(510, 155, 4, INK)
    f.lab(585, 16, "seen from the side", 24, INK, "c", 600)
    f.lab(585, 300, "curvature across the depth", 24, MUTE, "c")
    f.lab(110, 155, "vapor", 24, LAV_T, "c", 600)
    f.lab(470, 110, "vapor", 24, LAV_T, "c", 600)
    f.lab(700, 155, "liquid", 24, BLUE_T, "c", 600)
    return f.html()


def nn_system():
    """The whole solver drawn as a network: inputs, three field networks, built-in physics, derivatives, loss, and the training loop."""
    W, H = 1664, 580
    f = Fig(W, H, "Design of the solver. Position x, y and time t enter three neural networks: the stream network (6 layers of 112 neurons), the temperature network and the pressure network (8 layers of 149 neurons each). Each network starts with a layer of fixed wave features. The output of the stream network is added to the inlet flow and to the motion of the filmed outline to give the velocity. The output of the temperature network is tied to the filmed outline to give the temperature. The pressure network gives the pressure directly. Automatic derivatives of these fields enter five physics checks: momentum law, energy law, forces on the edge, inlet and walls, growth of the bubble. Together they form the loss, which is used to adjust all 610,000 weights, 12,000 times.")
    rows = [136, 290, 444]
    nets = [
        ("Stream network", "6 layers × 112 neurons", LAV, LAV_D, LAV_T, 5, 22, [300, 385, 525, 610]),
        ("Temperature network", "8 layers × 149 neurons", PEACH, PEACH_D, PEACH_T, 6, 18, [290, 360, 430, 540, 610]),
        ("Pressure network", "8 layers × 149 neurons", BLUE, BLUE_D, BLUE_T, 6, 18, [290, 360, 430, 540, 610]),
    ]
    XF, XO, R = 215, 705, 7.5
    ins = [(48, 222, "x"), (48, 290, "y"), (48, 358, "t")]

    def col(yc, n, sp):
        return [yc + (k - (n - 1) / 2) * sp for k in range(n)]

    # connections first, neurons on top
    for yc, (nm, sz, fill, dark, txt, n, sp, xs) in zip(rows, nets):
        ys = col(yc, n, sp)
        for _, yi, _ in ins:
            for y in ys:
                f.add(f'<line x1="74" y1="{yi}" x2="{XF - R}" y2="{y:.1f}" stroke="{INK}" stroke-width="1" opacity="0.16"/>')
        cols = [XF] + xs
        gap = len(xs) - 2  # the dots stand for the layers not drawn, between this column and the next
        for k in range(len(cols) - 1):
            if k == gap:
                continue
            for ya in ys:
                for yb in ys:
                    f.add(f'<line x1="{cols[k] + R}" y1="{ya:.1f}" x2="{cols[k + 1] - R}" y2="{yb:.1f}" stroke="{dark}" stroke-width="1.1" opacity="0.34"/>')
        xm = (cols[gap] + cols[gap + 1]) / 2
        for dx in (-14, 0, 14):
            f.circle(xm + dx, yc, 3.2, dark)
        for y in ys:
            f.add(f'<line x1="{cols[-1] + R}" y1="{y:.1f}" x2="{XO - 13}" y2="{yc}" stroke="{dark}" stroke-width="1.1" opacity="0.4"/>')
        for y in ys:
            f.circle(XF, y, R, BUTTER, GOLD_D, 2)
        for x in xs:
            for y in ys:
                f.circle(x, y, R, fill, dark, 2)
        f.circle(XO, yc, 13, dark, CARD, 3)
        f.lab(460, yc - 72, f'<b style="font-weight:600;color:{txt}">{nm}</b> · {sz}', 24, BODY, "c", 400, 600)
    for x, y, ch in ins:
        f.circle(x, y, 26, BLUE, BLUE_D, 2.5)
        f.lab(x, y - 2, ch, 30, INK, "c", 400, 52, "'STIX Two Text', Georgia, serif", True)

    # built-in physics: the outputs are tied to what is known before a field comes out
    XP, XQ = 850, 1030
    y1, y2, y3 = rows
    f.arrow(XO + 16, y1, XP - 32, y1, LAV_D, 3.5)
    f.arrow(XP + 22, y1, XQ - 50, y1, INK, 3.5)
    f.arrow(XO + 16, y2, XP - 32, y2, PEACH_D, 3.5)
    f.arrow(XP + 22, y2, XQ - 50, y2, INK, 3.5)
    f.arrow(XO + 16, y3, XQ - 50, y3, BLUE_D, 3.5)
    f.arrow(XP, 77, XP, y1 - 32, BLUE_D, 3, "2 7")
    f.arrow(XP, 180, XP, y1 + 34, GOLD_D, 3, "2 7")
    f.arrow(XP, 252, XP, y2 - 32, GOLD_D, 3, "2 7")
    f.circle(XP, 62, 13, BLUE, BLUE_D, 2.5)
    f.lab(XP + 24, 62, "inlet flow (learned)", 24, BLUE_T, "l", 600)
    s = 0.1
    f.add(f'<path d="{outline_path(9, s, XP - 0.5 * (225 + 1420) * s, 200, 4)}" fill="{BUTTER}" stroke="{GOLD_D}" stroke-width="2.5" stroke-linejoin="round"/>')
    f.lab(XP, 234, "filmed outline", 24, GOLD_T, "c", 600)
    for y, ch in ((y1, "+"), (y2, "×")):
        f.circle(XP, y, 21, CARD, INK, 2.5)
        f.lab(XP, y - 1, ch, 30, INK, "c", 600, 44)
    fields = [(y1, "<i>u</i>, <i>v</i>", "velocity", LAV, LAV_D, LAV_T), (y2, "<i>T</i>", "temperature", PEACH, PEACH_D, PEACH_T), (y3, "<i>p</i>", "pressure", BLUE, BLUE_D, BLUE_T)]
    # derivatives and the physics checks
    XD, ders = 1180, [(170, "∂<sub><i>t</i></sub>"), (250, "∂<sub><i>x</i></sub>"), (330, "∂<sub><i>y</i></sub>"), (410, "∇<sup>2</sup>")]
    PX, PW, PH = 1254, 272, 48
    checks = [(120, "momentum law"), (205, "energy law"), (290, "forces on the edge"), (375, "inlet and walls"), (460, "growth of the bubble")]
    XL, YL, RL = 1602, 290, 46
    for yf, *_ in fields:
        for yd, _ in ders:
            f.add(f'<line x1="{XQ + 36}" y1="{yf}" x2="{XD - 24}" y2="{yd}" stroke="{INK}" stroke-width="1.3" opacity="0.3"/>')
    for yd, _ in ders:
        for yp, _ in checks:
            f.add(f'<line x1="{XD + 24}" y1="{yd}" x2="{PX}" y2="{yp}" stroke="{INK}" stroke-width="1.3" opacity="0.3"/>')
    for yp, _ in checks:
        f.add(f'<line x1="{PX + PW}" y1="{yp}" x2="{XL - RL}" y2="{YL}" stroke="{MINT_D}" stroke-width="2" opacity="0.8"/>')
    for yf, sym, nm, fill, dark, txt in fields:
        f.circle(XQ, yf, 36, fill, dark, 3)
        f.lab(XQ, yf - 1, sym, 30, INK, "c", 400, 70, "'STIX Two Text', Georgia, serif")
        f.lab(XQ, yf + 55, nm, 24, txt, "c", 600)
    for yd, sym in ders:
        f.circle(XD, yd, 24, CARD, INK, 2.5)
        f.lab(XD, yd - 1, sym, 26, INK, "c", 400, 48, "'STIX Two Text', Georgia, serif")
    f.lab(XD, 466, "derivatives", 24, BODY, "c")
    for yp, nm in checks:
        f.rect(PX, yp - PH / 2, PW, PH, MINT, PH / 2, MINT_D, 2)
        f.lab(PX + PW / 2, yp, nm, 24, MINT_T, "c", 600, PW)
    f.circle(XL, YL, RL, MINT, MINT_D, 4)
    f.lab(XL, YL - 1, "loss", 28, MINT_T, "c", 600, 90)
    # training loop
    f.curve(f"M{XL} {YL + RL + 6} L{XL} 538 L460 538 L460 514", MINT_D, 4)
    f.lab(1030, 562, "adjust all 610,000 weights and repeat, 12,000 times", 24, MINT_T, "c", 600)
    # stage names
    f.lab(0, 14, "Where, when", 24, BLUE_T, "l", 600)
    f.lab(460, 14, "1 · Three networks propose the hidden fields", 24, LAV_T, "c", 600)
    f.lab(XP + 90, 14, "2 · Physics is built in", 24, GOLD_T, "c", 600)
    f.lab(1400, 14, "3 · Physics grades the result", 24, MINT_T, "c", 600)
    return f.html()


def part_scene(kind):
    w, h = 440, 170
    lab = {"inlet": "Channel with the developed inlet velocity profile, fastest in the middle",
           "edge": "The edge of the bubble moves outward and pushes the liquid away from it",
           "swirl": "Closed swirls of liquid that add no liquid and remove none"}[kind]
    f = Fig(w, h, lab)
    f.rect(0, 10, w, 150, LIQ, rx=12)
    if kind == "inlet":
        f.line(40, 22, 40, 148, BLUE_D, 3)
        for i in range(5):
            y = 35 + i * 25
            t = (y - 85) / 63.0
            f.arrow(40, y, 40 + 300 * (1 - t * t) + 30, y, BLUE_D, 4)
    elif kind == "edge":
        f.add(f'<path d="M0 55 L190 55 Q270 58 270 85 Q270 112 190 115 L0 115 Z" fill="{LAV}" stroke="{LAV_D}" stroke-width="3"/>')
        f.add(f'<path d="M0 45 L200 45 Q300 50 300 85 Q300 120 200 125 L0 125" fill="none" stroke="{LAV_D}" stroke-width="2" stroke-dasharray="6 6"/>')
        for (x1, y1, x2, y2) in ((305, 85, 380, 85), (285, 55, 345, 30), (285, 115, 345, 140), (150, 40, 150, 22), (150, 130, 150, 148)):
            f.arrow(x1, y1, x2, y2, BLUE_D, 4)
    else:
        for cx, r in ((120, 44), (320, 36)):
            f.add(f'<path d="M{cx + r} 85 A{r} {r} 0 1 1 {cx} {85 - r}" fill="none" stroke="{BLUE_D}" stroke-width="4" stroke-linecap="round" marker-end="url(#{f.marker(BLUE_D)})"/>')
            f.add(f'<path d="M{cx + r * 0.5} 85 A{r * 0.5} {r * 0.5} 0 1 1 {cx} {85 - r * 0.5}" fill="none" stroke="{BLUE_D}" stroke-width="3" stroke-linecap="round" opacity="0.6"/>')
    return f.html()

import pickle as _pk
_SH = _pk.load(open("./studies/drain-loss/ghost15/step12000/shapes_tol5.pkl", "rb"))["ghost15_12k"]["frames"]


def loop_fig():
    """The closed loop between shape and flow: filmed outline -> flow -> forces on the edge -> rebuilt outline -> compared with the filmed one."""
    W_, H_ = 1664, 392
    bw, bh, top = 372, 280, 0
    lefts = [0, 431, 861, 1292]
    f = Fig(W_, H_, "Closed loop of the method: the filmed outline moves the liquid, the solver finds the flow and the pressure, the pressure gives the forces on the edge, the forces rebuild the outline, and the rebuilt outline is compared with the filmed one, where they overlap by 0.92 to 0.97")
    for a in lefts[:-1]:
        f.arrow(a + bw + 8, top + bh / 2, a + bw + 51, top + bh / 2, INK, 5)
    yb = top + bh + 50
    f.curve(f"M{lefts[3] + bw / 2} {top + bh + 8} L{lefts[3] + bw / 2} {yb} L{lefts[0] + bw / 2} {yb} L{lefts[0] + bw / 2} {top + bh + 18}", MINT_D, 5)
    f.lab(W_ / 2, yb + 42, "the loop closes: the rebuilt outline overlaps the filmed one by 0.92 to 0.97", 28, MINT_T, "c", 600)
    f.rect(W_ / 2 - 250, yb - 22, 500, 44, "#FBF9F5")
    f.lab(W_ / 2, yb, "compare with the filmed outline", 24, MINT_T, "c", 600)
    # mini drawings inside the four boxes
    s, cy = 0.208, 122
    def mini_ch(a):
        f.rect(a + 24, cy - 150 * s - 5, bw - 48, 300 * s + 10, WALL, rx=6)
        f.rect(a + 24, cy - 150 * s, bw - 48, 300 * s, LIQ)
    def real(a, fill=LAV, stroke=LAV_D, sw=3, dash=""):
        d = outline_path(6, s, a + 30, cy)
        da = f' stroke-dasharray="{dash}"' if dash else ""
        f.add(f'<path d="{d}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}" stroke-linejoin="round"{da}/>')
    P = OUT[5]
    X = lambda a, x: a + 30 + x * s
    # 1 filmed outline
    a = lefts[0]; mini_ch(a); real(a)
    # 2 flow
    a = lefts[1]; mini_ch(a); real(a)
    for y in (-110, 0, 110):
        f.arrow(a + 30, cy + y * s, a + 30 + (40 if y else 34), cy + y * s, BLUE_D, 3)
    for y in (-125, 125):
        f.arrow(X(a, 1300), cy + y * s, X(a, 1560), cy + y * s, BLUE_D, 3)
    f.arrow(X(a, 1250), cy, X(a, 1420), cy, BLUE_D, 3)
    # 3 forces on the edge
    a = lefts[2]; mini_ch(a); real(a)
    for i in (40, 100, 160, 220, 280, 360, 420, 480, 540, 600):
        x, y = P[i]
        sg = -1 if y < 0 else 1
        f.arrow(X(a, x), cy + y * s + sg * 24, X(a, x), cy + y * s + sg * 5, PEACH_T, 3)
    f.arrow(X(a, P[:, 0].max()) + 26, cy, X(a, P[:, 0].max()) + 6, cy, PEACH_T, 3)
    # 4 rebuilt outline over the filmed one
    a = lefts[3]; mini_ch(a); real(a, stroke="none", sw=0)
    x, y, _ = _SH[6]["drain"]
    up = [(X(a, xx), cy - yy * s) for xx, yy in zip(x, y)]
    lo = [(u, 2 * cy - v) for u, v in up[::-1]]
    f.add('<path d="M' + " L".join(f"{u:.1f} {v:.1f}" for u, v in up + lo) + f' Z" fill="none" stroke="{PEACH_D}" stroke-width="4" stroke-linejoin="round"/>')
    boxes = [
        ("Camera01", "lav", "1. Filmed shape", "The outline of the bubble, traced from the images."),
        ("Wave", "blue", "2. Flow around it", "The moving outline pushes the liquid. The network finds velocity and pressure."),
        ("BalanceScale", "peach", "3. Edge forces", "Liquid pressure, vapor pressure and surface tension must balance."),
        ("Repeat", "mint", "4. Shape rebuilt", "The forces alone give back an outline (orange) that lies on the filmed bubble."),
    ]
    hb = ""
    for a, (ic, tone, ttl, txt) in zip(lefts, boxes):
        hb += (f'<div class="card" style="position:absolute;left:{a}px;top:{top}px;width:{bw}px;height:{bh}px;padding:18px 22px;gap:0">'
               f'<div class="row mid" style="gap:14px;height:52px">{chip(ic, tone, 52, 30)}<p class="t strong" style="font-size:28px;line-height:1.2">{ttl}</p></div>'
               f'<p class="sm" style="margin-top:98px">{txt}</p></div>')
    out = f.html()
    # cards first, then the drawings on top of them
    return out.replace('<svg ', hb + '<svg ', 1)


FC_OV = [0.975, 0.983, 0.985, 0.981, 0.993, 0.971, 0.988, 0.965]      # forecast of frames 4 to 11, overlap with the traced outline


def forecast_plot():
    p = Plot(800, 310, (3.4, 11.6), (0.7, 1.0), "Bar chart of how well the outline of the next frame is forecast from the earlier frames only, for frames 4 to 11: the overlap with the real outline is between 0.965 and 0.993, far above the range 0.78 to 0.84 obtained by simply keeping the last frame", ml=84, mt=46, mb=74)
    p.axes(list(range(4, 12)), [0.7, 0.8, 0.9, 1.0], "frame that is forecast", "overlap with the real outline")
    p.band_y(0.78, 0.84, "#E6DFD2")
    for k, v in zip(range(4, 12), FC_OV):
        x0_, x1_ = float(p.X(k - 0.3)), float(p.X(k + 0.3))
        p.rect(x0_, float(p.Y(v)), x1_ - x0_, float(p.Y(0.7)) - float(p.Y(v)), MINT_D, rx=5)
    p.rect(float(p.X(7.5)) - 262, float(p.Y(0.81)) - 19, 524, 38, "#FBF9F5", rx=19, opacity=0.94)
    p.lab(float(p.X(7.5)), float(p.Y(0.81)), "just keeping the last frame: 0.78 to 0.84", 24, INK, "c", 600)
    return p.html()


def hidden_scene():
    w, h, s, cy = 760, 190, 0.5, 95
    x0 = 150.0
    f = Fig(w, h, "Outlines of frames 5 and 7, which the solver was given, and of frame 6, which was hidden from it: the motion found by the solver passes through the hidden outline")
    f.rect(0, cy - 150 * s - 6, w, 300 * s + 12, WALL, rx=8)
    f.rect(0, cy - 150 * s, w, 300 * s, LIQ)
    for k in (5, 7):
        f.add(f'<path d="{outline_path(k, s, 0, cy, x0=x0)}" fill="none" stroke="{LAV_D}" stroke-width="3" stroke-linejoin="round"/>')
    f.add(f'<path d="{outline_path(6, s, 0, cy, x0=x0)}" fill="{MINT}" fill-opacity="0.55" stroke="{MINT_T}" stroke-width="4" stroke-dasharray="10 7" stroke-linejoin="round"/>')
    f.lab((700 - x0) * s, cy, "frame 6: hidden", 24, MINT_T, "c", 600)
    f.lab(w - 14, cy - 54, "5", 24, LAV_T, "r", 600)
    f.lab(w - 14, cy + 54, "7", 24, LAV_T, "r", 600)
    return f.html()


def build():
    divider("d-method", 3, "The method", "A model of the liquid averaged over the depth of the channel, solved by a neural network that cannot break mass conservation.")

    laws = (law("Droplet", "blue", "Mass", "∇ · <b>u</b> = 0", "Liquid is neither created nor lost.", 0)
            + law("Rocket01", "lav", "Momentum", "<i>ρ</i> ( ∂<b>u</b>/∂<i>t</i> + 6/5 <b>u</b> · ∇<b>u</b> ) = −∇<i>p</i> − (12<i>μ</i>/<i>H</i><sup>2</sup>) <b>u</b> + <i>μ</i>∇<sup>2</sup><b>u</b>", "Pressure pushes the liquid. Its inertia and the friction on floor, cover and walls resist.", 1)
            + law("Fire02", "peach", "Energy", "<i>ρc</i> ( ∂<i>T</i>/∂<i>t</i> + <b>u</b> · ∇<i>T</i> ) = <i>k</i>∇<sup>2</sup><i>T</i> + <i>q″</i>/<i>H</i>", "Heat from the floor warms the liquid, and the flow carries it along.", 2))
    slide("me-model", 3, "Depth-averaged model", f'''<div class="row grow" style="gap:48px">
<div class="col" style="justify-content:center">{depth_scene()}</div>
<div class="col grow" style="gap:18px">{laws}
<div class="grow"></div>
<p class="sm"><span class="c-ink"><b>u</b></span> velocity, <span class="c-ink"><i>p</i></span> pressure, <span class="c-ink"><i>T</i></span> temperature of the liquid. Reynolds number 215: inertia matters and is kept. The vapor is 120 times lighter than the liquid and only sets a uniform pressure.</p>
</div>
</div>''')

    slide("me-edge", 3, "The rule at the edge of the bubble", f'''<div class="row grow" style="gap:48px">
<div class="col" style="width:760px;gap:26px">
{curvature_scene()}
<div class="card tint bg-lav" style="padding:24px 30px;gap:8px">
{eq("<i>p</i><sub>vapor</sub> − <i>p</i><sub>liquid</sub> = <i>σ</i> ( π/4 · <i>κ</i><sub>plane</sub> + <i>κ</i><sub>depth</sub> )", 38)}
<p class="sm c-ink">pressure jump = surface tension × curvature of the edge</p>
</div>
</div>
<div class="col grow" style="gap:16px">
{card(head_row("Idea01", "butter", "A curved edge holds a pressure jump") + '<p class="t">Like the skin of a balloon, a curved liquid surface keeps the pressure inside higher than outside. The more curved, the larger the jump.</p>', "", "padding:26px 30px", i=0)}
{card(head_row("Search01", "blue", "The shape reveals the pressure") + '<p class="t">The vapor pressure is the same everywhere in the bubble. So the shape of the edge tells what the liquid pressure must be at every point of it.</p>', "", "padding:26px 30px", i=1)}
<div class="grow"></div>
<p class="sm">With the shape given by the images, this rule is one extra condition at every point of the edge. How well it can be met is a result in itself.</p>
</div>
</div>''')

    dot = f'<svg data-alt="decorative" width="22" height="22" viewBox="0 0 22 22" style="flex:none"><circle cx="11" cy="11" r="8.5" fill="{BUTTER}" stroke="{GOLD_D}" stroke-width="2.5"/></svg>'
    slide("me-pinn", 3, "Physics-informed neural network", f'''{nn_system()}
<div class="grow"></div>
<div class="row" style="gap:24px">
<div class="card tint bg-mint grow" style="padding:18px 28px"><p class="sm c-ink"><span class="strong">Physics is the teacher.</span> No measured velocity or pressure is needed.</p></div>
<div class="card tint bg-butter" style="padding:18px 28px;flex-direction:row;align-items:center;gap:12px;flex:none">{dot}<p class="sm c-ink" style="white-space:nowrap"><span class="strong">Fixed, not trained:</span> wave features and the filmed outline.</p></div>
</div>''')

    sign = '<p class="num2 c-mute" style="align-self:center">+</p>'
    def part(kind, tone, ttl, sym, txt, i):
        return card(part_scene(kind) + f'<h3>{ttl}</h3>{eq(sym, 32)}<p class="sm">{txt}</p>', "", "padding:24px;gap:10px;width:490px", i=i)
    slide("me-builtin", 3, "Key decision: mass conservation is built in", f'''<p class="t" style="margin-bottom:24px">The velocity is not a free output of the network. It is put together from three parts:</p>
<div class="row" style="gap:16px;justify-content:space-between">
{part("inlet", "blue", "Inlet profile", "<i>f</i>(<i>t</i>) <i>U</i><sub>in</sub>(<i>y</i>)", "Brings in exactly the inlet flow.", 0)}
{sign}
{part("edge", "lav", "Flow pushed by the edge", "∇Φ", "Moves the liquid out of the way of the measured, moving outline.", 1)}
{sign}
{part("swirl", "mint", "Swirls from the network", "∇<sup>⊥</sup><i>ψ</i>", "The only free part. It can stir the liquid, but cannot add or remove any.", 2)}
</div>
<div class="grow"></div>
<div class="row" style="gap:24px">
<div class="card tint bg-soft grow" style="padding:22px 30px;gap:6px"><p class="sm strong">Standard PINN</p><p class="sm">Mass conservation is a penalty: approximately true.</p></div>
<div class="card tint bg-mint grow" style="padding:22px 30px;gap:6px"><p class="sm strong">Here</p><p class="sm c-ink">Mass conservation, the walls and the moving edge are exact, whatever the network does.</p></div>
</div>''')

    slide("me-loop", 3, "Shape and flow are tied in a closed loop", f'''<p class="lead" style="width:1560px;margin-bottom:26px">We take the shape from the camera and solve the flow around it. Then we ask the reverse question: do the forces we found give that same shape back?</p>
{loop_fig()}
<div class="grow"></div>
<div class="row" style="gap:24px">
<div class="card tint bg-lav grow" style="padding:18px 28px;gap:4px"><p class="sm strong">Semi-coupled</p><p class="sm c-ink">The shape drives the flow, and the flow is then tested against the shape.</p></div>
<div class="card tint bg-mint grow" style="padding:18px 28px;gap:4px"><p class="sm strong">Small error</p><p class="sm c-ink">Edge pressure off by 2 to 3 Pa on a jump of 100 to 190 Pa (frames 1 to 8).</p></div>
</div>''')

    def dec(ic, tone, ttl, txt, i):
        return card(f'<div class="row mid" style="gap:18px">{chip(ic, tone, 60, 34)}<p class="t strong" style="font-size:28px;line-height:1.2">{ttl}</p></div><p class="t" style="font-size:27px">{txt}</p>', "", "padding:28px 30px;gap:14px", i=i)
    decs = [
        ("Repeat", "lav", "The shape closes the loop", "The filmed outline guides the flow. The forces found then give the same outline back, within a small error."),
        ("FilterHorizontal", "blue", "The inflow is learned inside its range", "Allowed between 14 and 16 mL/h, so it can respond to the bubble. It rises from 14.0 to 16.0."),
        ("Clock01", "butter", "Training follows time", "Early instants are learned first, so that errors cannot travel backward in time."),
        ("StopWatch", "peach", "It starts before the first image", "Frame 1 has a history that was not filmed. The run starts 5 ms earlier with ten start-up outlines."),
        ("Layers01", "mint", "The third dimension is measured", "The small share of the edge force carried by the depth of the channel is measured frame by frame, not hidden."),
        ("Shield01", "blue", "Checked from several sides", "Every result is tested against the images, the conservation laws and an independent model."),
    ]
    grid = "".join(dec(*d, i) for i, d in enumerate(decs))
    slide("me-decisions", 3, "More decisions that make it work", f'''<div style="display:grid;grid-template-columns:repeat(3, 1fr);gap:24px">{grid}</div>''')

    slide("me-predict", 3, "Blind tests: frames the method never saw", f'''<div class="row" style="gap:44px">
<div class="col" style="gap:12px;width:760px">
{head_row("ViewOffSlash", "mint", "A frame hidden from the solver")}
{hidden_scene()}
<div class="row mid" style="gap:28px"><p class="num c-mint">0.5 µm</p><p class="t grow">between the motion the solver follows and the hidden outline of frame 6.</p></div>
</div>
<div class="col grow" style="gap:12px">
{head_row("TrendingUp", "mint", "The next frame, called in advance")}
{forecast_plot()}
</div>
</div>
<div class="grow"></div>
{read_strip("Left: frames 5 and 7 were given, frame 6 was held back. Right: each bar is a frame forecast from the earlier frames only (every edge point keeps its speed). 1 = perfect match.", "The method captures how the bubble moves, not just single pictures. A blinded frame is recovered, with its flow, and the next shape is forecast with an overlap of 0.97 to 0.99.", "mint")}''')

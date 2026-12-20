from lib import *
import numpy as np

LINK3D = "../page3d/index.html"


def iso_scene(w=1090, h=620, frame=7):
    """Oblique 3D drawing of the channel with the real bubble of one frame, to scale."""
    f = Fig(w, h, "Three-dimensional drawing of the microchannel, to scale: a heated floor, two side walls, liquid flowing in from the left, and the flat vapor bubble that fills most of the cross-section")
    x0, x1, H = 100.0, 1420.0, 150.0
    s, ox, oy = 0.58, 80, 372

    def pr(x, y, z):
        return ox + s * ((x - x0) * 0.97 + (y + 150) * 0.45), oy + s * (-(x - x0) * 0.14 + (y + 150) * 0.55 - z)

    def quad(pts, fill, stroke=None, op=1.0, sw=2):
        d = "M" + " L".join(f"{a:.1f} {b:.1f}" for a, b in (pr(*p) for p in pts)) + " Z"
        st = f' stroke="{stroke}" stroke-width="{sw}" stroke-linejoin="round"' if stroke else ""
        f.add(f'<path d="{d}" fill="{fill}" fill-opacity="{op}"{st}/>')

    quad([(x0, -150, 0), (x1, -150, 0), (x1, 150, 0), (x0, 150, 0)], "#F9DCCB", "#E3B79C")
    quad([(x0, -150, 0), (x1, -150, 0), (x1, -150, H), (x0, -150, H)], "#DDE0E8", WALL, 0.75)
    xg = np.arange(ROOT_UM, 1500.0, 5.0)
    wd = width_profile(frame, xg) / 2
    keep = wd > 0.5
    xg, wd = xg[keep], wd[keep]
    film, nz = 5.0, 16
    Rm = H / 2 - film
    for i in range(nz):
        z = film + (H - 2 * film) * i / (nz - 1)
        R = np.minimum(Rm, wd)
        dz = np.abs(z - H / 2)
        hw = np.where(dz < R, wd - R + np.sqrt(np.maximum(R ** 2 - dz ** 2, 0)), 0.0)
        ok = hw > 0.3
        if ok.sum() < 3:
            continue
        up = [pr(x, -a, z) for x, a in zip(xg[ok], hw[ok])]
        lo = [pr(x, a, z) for x, a in zip(xg[ok][::-1], hw[ok][::-1])]
        t = i / (nz - 1)
        col = "#%02X%02X%02X" % tuple(int(a + (b - a) * t) for a, b in zip((0xB9, 0xAB, 0xE2), (0xE9, 0xE3, 0xF8)))
        last = i == nz - 1
        st = f' stroke="{LAV_D}" stroke-width="2.5" stroke-linejoin="round"' if last else ""
        f.add(f'<path d="M{" L".join(f"{a:.1f} {b:.1f}" for a, b in up + lo)} Z" fill="{col}"{st}/>')
    quad([(x0, -150, H), (x1, -150, H), (x1, 150, H), (x0, 150, H)], "#BFD5F0", None, 0.16)
    quad([(x0, 150, 0), (x1, 150, 0), (x1, 150, H), (x0, 150, H)], "#DDE0E8", WALL, 0.28)
    quad([(x0, -150, H), (x1, -150, H), (x1, 150, H), (x0, 150, H)], "none", WALL)
    # inlet arrows
    for y in (-80, 0, 80):
        a, b = pr(x0 - 210, y, 75), pr(x0 - 30, y, 75)
        f.arrow(a[0], a[1], b[0], b[1], BLUE_D, 5)
    # dimensions
    a, b = pr(x1 + 40, -150, H), pr(x1 + 40, 150, H)
    f.line(a[0], a[1], b[0], b[1], INK, 2); f.circle(a[0], a[1], 4, INK); f.circle(b[0], b[1], 4, INK)
    f.lab(b[0] + 18, (a[1] + b[1]) / 2 - 14, "300 µm wide", 24, INK, "l", 600)
    a, b = pr(x1 + 40, 150, 0), pr(x1 + 40, 150, H)
    f.line(a[0], a[1], b[0], b[1], INK, 2); f.circle(a[0], a[1], 4, INK)
    f.lab(a[0] + 18, (a[1] + b[1]) / 2 + 22, "150 µm deep", 24, INK, "l", 600)
    # callouts
    def call(p3, lx, ly, text, color=INK, anchor="c", dy=0):
        px, py = pr(*p3)
        f.line(px, py, lx, ly + dy, color, 2); f.circle(px, py, 5, color)
        f.lab(lx, ly + (-18 if dy > 0 else 18) if dy else ly, text, 24, color, anchor, 600)
    root = (ROOT_UM, 0, H)
    nose = (float(xg[-1]), 0, H)
    call(root, 250, 120, "root: stays fixed at the cavity", LAV_T, "c", dy=18)
    call(nose, 640, 50, "nose: moves forward", LAV_T, "c", dy=18)
    call((700, 150, 0), 560, 580, "heated floor", PEACH_T, "c", dy=-18)
    call((1330, -150, 75), 940, 60, "side wall", BODY, "c", dy=18)
    call((1385, 60, H), 900, 520, "glass cover: the camera looks from above", BODY, "c", dy=-18)
    a = pr(x0 - 120, 0, 75)
    f.lab(a[0] - 50, a[1] + 78, "liquid in, 14 to 20 mL/h", 24, BLUE_T, "l", 600)
    return f.html()


def spec(ic, tone, k, v):
    return f'<div class="row mid" style="gap:20px">{chip(ic, tone, 64, 36)}<div class="col"><p class="sm c-mute">{k}</p><p class="t strong">{v}</p></div></div>'


def anatomy():
    fr, s, x0 = 8, 0.955, -8.0
    cy = 215
    f = bubble_scene(1664, 430, fr, s, 0, cy, "Top view of the traced bubble of frame 8 with its parts named: root, body, neck, head, shoulder, nose and the gaps beside the head", x0=x0, x1=x0 + 1664 / s)
    px = lambda x: (x - x0) * s
    xg = np.arange(ROOT_UM, 1700.0, 1.0)
    w = width_profile(fr, xg)
    js = int(np.argmax(w)); xs, ws = xg[js], w[js]
    i0 = int(np.searchsorted(xg, ROOT_UM + 150)); i1 = int(np.searchsorted(xg, ROOT_UM + 330))
    b = i0 + int(np.argmax(w[i0:i1])); kn = b + int(np.argmin(w[b:js])); xn, wn = xg[kn], w[kn]
    xnose = xg[np.nonzero(w > 0)[0][-1]]
    top, bot = cy - 150 * s - 10, cy + 150 * s + 10

    def up(x, y, text, lx=None, color=INK):
        f.line(px(x), y, px(lx if lx is not None else x), top - 22, color, 2); f.circle(px(x), y, 5, color)
        f.lab(px(lx if lx is not None else x), top - 40, text, 24, color, "c", 600)

    def down(x, y, text, lx=None, color=INK):
        f.line(px(x), y, px(lx if lx is not None else x), bot + 22, color, 2); f.circle(px(x), y, 5, color)
        f.lab(px(lx if lx is not None else x), bot + 42, text, 24, color, "c", 600)

    up(ROOT_UM + 4, cy, "root", lx=ROOT_UM - 60)
    down((ROOT_UM + xn) / 2 - 120, cy + 30, "body")
    f.line(px(xn), cy - wn / 2 * s, px(xn), cy + wn / 2 * s, BLUE_D, 4)
    up(xn, cy - wn / 2 * s, "neck: narrowest part of the body")
    f.line(px(xs), cy - 150 * s, px(xs), cy + 150 * s, PEACH_D, 3, dash="10 8")
    down(xs, cy + 150 * s, "shoulder: widest section", color=PEACH_T)
    up(xs - 60, cy - 40, "head", lx=xs - 60)
    down(xnose - 2, cy, "nose", lx=xnose + 70)
    gy = cy - (ws / 2 + (150 - ws / 2) / 2) * s
    f.line(px(xs + 50), gy, px(xs + 190), top - 22, INK, 2); f.circle(px(xs + 50), gy, 5, INK)
    f.lab(px(xs + 190), top - 40, "gap beside the head", 24, INK, "c", 600)
    return f.html()


def system_scene():
    w, h, s, x0 = 1664, 290, 0.7, -260.0
    cy = 145
    f = bubble_scene(w, h, 6, s, 0, cy, "Top view of the computed domain with the conditions applied at the inlet, the side walls, the outlet and the moving edge of the bubble", x0=x0, x1=x0 + w / s)
    px = lambda x: (x - x0) * s
    # inlet profile (parabola-like arrows)
    for y, ln in ((-110, 70), (-60, 120), (0, 140), (60, 120), (110, 70)):
        f.arrow(14, cy + y * s, 14 + ln, cy + y * s, BLUE_D, 4)
    f.line(14, cy - 140 * s, 14, cy + 140 * s, BLUE_D, 3)
    # outlet arrows
    for y in (-90, 0, 90):
        f.arrow(w - 130, cy + y * s, w - 24, cy + y * s, BLUE_D, 4)
    # centreline
    f.line(px(-180), cy, px(ROOT_UM - 20), cy, MUTE, 2, dash="14 8")
    f.line(px(1300), cy, w - 150, cy, MUTE, 2, dash="14 8")
    # normal velocity arrows on the edge
    P = OUT[5]
    for i in (40, 90, 140, 520, 570, 620):
        x, y = P[i]
        f.arrow(px(x), cy + y * s, px(x) + 4, cy + y * s + (-26 if y < 0 else 26), LAV_T, 4)
    xs = P[:, 0].max()
    f.arrow(px(xs) + 4, cy, px(xs) + 44, cy, LAV_T, 4)
    # leaders from the cards above (centres 267, 832, 1397) and below (359, 966, 1440)
    def lead(x1_, y1_, x2_, y2_):
        f.line(x1_, y1_, x2_, y2_, INK, 2); f.circle(x2_, y2_, 5, INK)
    lead(267, 0, 120, cy - 120 * s)
    lead(832, 0, 832, cy - 150 * s - 5)
    lead(1397, 0, w - 90, cy - 100 * s)
    lead(393, h, px(520), cy + 56)
    lead(1018, h, px(1250), cy + 110 * s)
    lead(1456, h, 1456, cy)
    f.lab(px(700), cy, "vapor: one pressure, at boiling temperature", 24, LAV_T, "c", 600)
    return f.html()


def system_view():
    """Everything that defines the solved problem in one drawing: top view, side view and the floor heat flux, on one x axis."""
    W_, H_, s, ox, LEN = 1664, 492, 0.55, 150, 2726.0
    X = lambda x: ox + x * s
    WARM, COLD, HOT = "#F3C8AC", "#DCDFE7", "#F6CDB3"
    f = Fig(W_, H_, "The solved problem in three aligned views. Top view: inlet with a developed profile on the left, side walls with no slip, the moving edge of the bubble traced from the images, the cavity where the root is pinned, the end of the camera view and the free outlet. Side view: cover, liquid, heated floor and the liquid film under the bubble. Below: the floor heat flux along the channel, zero before the cavity, 6.5 watts per square centimetre in a hot zone from 233 to 600 micrometres, and 0.75 after it")
    P = OUT[5]
    nose = float(P[:, 0].max())
    # ---------- top view ----------
    ty, ch = 64, 300 * s
    cy = ty + ch / 2
    channel(f, ox, ty, LEN * s, ch, wall=8)
    f.rect(X(233), ty, (600 - 233) * s, ch, HOT)
    f.rect(X(VIEW_UM), ty, (LEN - VIEW_UM) * s, ch, "#F0F4FB")
    f.line(X(VIEW_UM), ty - 8, X(VIEW_UM), ty + ch + 8, MUTE, 2, dash="4 7")
    f.add(f'<path d="{outline_path(10, s, ox, cy)}" fill="none" stroke="{LAV_D}" stroke-width="2" stroke-dasharray="7 6"/>')
    f.add(f'<path d="{outline_path(6, s, ox, cy)}" fill="{LAV}" stroke="{LAV_D}" stroke-width="3" stroke-linejoin="round"/>')
    f.add(f'<path d="{outline_path(1, s, ox, cy)}" fill="none" stroke="{LAV_D}" stroke-width="2" stroke-dasharray="7 6"/>')
    for y in (-116, -62, 0, 62, 116):
        f.arrow(ox + 8, cy + y * s, ox + 8 + 14 + 56 * (1 - (y / 150) ** 2), cy + y * s, BLUE_D, 4)
    f.line(ox + 8, ty + 6, ox + 8, ty + ch - 6, BLUE_D, 3)
    for y in (-90, 0, 90):
        f.arrow(X(LEN) - 78, cy + y * s, X(LEN) - 12, cy + y * s, BLUE_D, 4)
    for i in (60, 120, 180, 460, 520, 580):
        x, y = P[i]
        f.arrow(X(x), cy + y * s, X(x) + 3, cy + y * s + (-20 if y < 0 else 20), LAV_T, 3)
    f.arrow(X(nose) + 3, cy, X(nose) + 30, cy, LAV_T, 3)
    f.circle(X(233), cy, 6, INK)
    f.lab(X(900), cy, "vapor: one uniform pressure", 24, LAV_T, "c", 600)
    f.lab(X(1790), cy - 30, "beyond the camera view:", 24, BODY, "l")
    f.lab(X(1790), cy + 30, "computed, not filmed", 24, BODY, "l")
    # labels above the top view
    f.lab(0, 12, "Inlet: developed profile, f(t) × 15 mL/h", 24, INK, "l", 600)
    f.lab(0, 40, "f(t) is learned between 0.933 and 1.067", 24, BODY, "l")
    f.lab(700, 12, "Moving edge: traced from the images", 24, LAV_T, "c", 600)
    f.lab(700, 40, "frames 1, 6 and 10 shown", 24, BODY, "c")
    hw = float(width_profile(6, np.array([(940 - ox) / s]))[0]) / 2
    f.line(940, 30, 940, cy - hw * s - 3, LAV_T, 2); f.circle(940, cy - hw * s - 3, 4, LAV_T)
    f.lab(1170, 12, "Side walls: no slip, no heat", 24, INK, "c", 600)
    f.lab(1170, 40, "symmetric about the centerline", 24, BODY, "c")
    f.lab(X(LEN), 12, "Outlet: left free", 24, INK, "r", 600)
    f.lab(X(LEN), 40, "no condition imposed", 24, BODY, "r")
    # ---------- side view ----------
    st = 268                       # top of the cover
    lt, lb = st + 10, st + 10 + 150 * s
    for x in (233, 600):
        f.line(X(x), ty + ch + 8, X(x), st, PEACH_D, 2, dash="4 6")
    f.rect(ox, st, LEN * s, 10, WALL, rx=3)
    f.rect(ox, lt, LEN * s, lb - lt, LIQ)
    f.rect(ox, lb, 233 * s, 14, COLD)
    f.rect(X(233), lb, (600 - 233) * s, 14, PEACH_D)
    f.rect(X(600), lb, (LEN - 600) * s, 14, WARM)
    r = (lb - lt - 10) / 2
    xa, xb = X(310), X(nose) - r
    f.rect(X(250), lb - 6, xb - X(250) + r * 0.5, 6, BLUE_D, opacity=0.8)
    f.add(f'<path d="M{X(230):.1f} {lb - 1:.1f} Q{X(236):.1f} {lt + 4:.1f} {xa:.1f} {lt + 4:.1f} L{xb:.1f} {lt + 4:.1f} A{r:.1f} {r:.1f} 0 0 1 {xb:.1f} {lb - 6:.1f} L{xa:.1f} {lb - 6:.1f} L{X(250):.1f} {lb - 1:.1f} Z" fill="{LAV}" stroke="{LAV_D}" stroke-width="3" stroke-linejoin="round"/>')
    for x in (290, 370, 450, 530):
        f.arrow(X(x), lb + 30, X(x), lb - 26, PEACH_T, 5)
    for x in (760, 1000, 1400, 1800, 2200, 2600):
        f.arrow(X(x), lb + 28, X(x), lb + (-10 if x < nose else 2), PEACH_D, 3)
    for z in (0.2, 0.5, 0.8):
        f.arrow(ox + 8, lt + z * (lb - lt), ox + 8 + 14 + 40 * (1 - (2 * z - 1) ** 2), lt + z * (lb - lt), BLUE_D, 3)
    f.lab(X(900), (lt + lb) / 2 - 6, "vapor at boiling point", 24, LAV_T, "c", 600)
    fx = X(nose) + 60
    f.lab(fx, (lt + lb) / 2 + 8, "liquid film: boiled by the floor heat", 24, BLUE_T, "l", 600)
    f.line(fx - 8, (lt + lb) / 2 + 12, xb - 6, lb - 3, BLUE_T, 2); f.circle(xb - 6, lb - 3, 4, BLUE_T)
    f.lab(X(2300), (lt + lb) / 2, "cover: not heated", 24, BODY, "l")
    f.line(X(2300) - 8, (lt + lb) / 2 - 4, X(2240), st + 5, BODY, 2); f.circle(X(2240), st + 5, 4, BODY)
    # ---------- floor heat flux ----------
    base = 452
    for x in (233, 600):
        f.line(X(x), lb + 14, X(x), base - 52, PEACH_D, 2, dash="4 6")
    f.rect(X(233), base - 52, (600 - 233) * s, 52, PEACH_D)
    f.rect(X(600), base - 6, (LEN - 600) * s, 6, WARM)
    f.line(ox, base, X(LEN), base, INK, 2)
    f.lab((X(233) + X(600)) / 2, base - 26, "6.5 W/cm²", 24, INK, "c", 600)
    f.lab(X(116), base - 18, "0", 24, BODY, "c")
    f.lab(X(640), base - 26, "0.75 W/cm²", 24, PEACH_T, "l", 600)
    f.lab(X(LEN), base - 26, "hot zone starts at the cavity, where the bubble is born", 24, BODY, "r")
    for x, t, a in ((0, "0", "c"), (233, "233 µm: cavity", "c"), (600, "600", "c"), (VIEW_UM, "1726: end of camera view", "c"), (LEN, "2726 µm", "r")):
        f.line(X(x), base, X(x), base + 8, INK, 2)
        f.lab(X(x), base + 26, t, 24, BODY, a)
    # row names
    f.lab(0, cy - 15, "Top view", 24, INK, "l", 600)
    f.lab(0, cy + 15, "300 µm wide", 24, BODY, "l")
    f.lab(0, (lt + lb) / 2 - 15, "Side view", 24, INK, "l", 600)
    f.lab(0, (lt + lb) / 2 + 15, "150 µm deep", 24, BODY, "l")
    f.lab(0, base - 41, "Floor heat", 24, INK, "l", 600)
    f.lab(0, base - 11, "inferred", 24, BODY, "l")
    return f.html()


def mini(title, lines, cls="bg-soft", flex="1"):
    body = f'<p class="sm">{" ".join(lines)}</p>'
    return f'<div class="card tint {cls}" style="flex:{flex};padding:16px 22px;gap:4px"><p class="sm strong">{title}</p>{body}</div>'


def build():
    divider("d-problem", 2, "The problem", "One bubble, filmed from above while it grows in a heated microchannel. We know its shape in every image, and almost nothing else.")

    specs = "".join(spec(*a) for a in [
        ("Droplet", "blue", "Liquid", "FC-72, boiling"),
        ("Ruler", "lav", "Channel", "300 µm wide, 150 µm deep"),
        ("Fire02", "peach", "Heating", "from the floor"),
        ("Camera01", "mint", "Camera, from above", "12 images, 0.5 ms apart"),
        ("Pipeline", "butter", "Inlet flow", "14 to 20 mL/h"),
    ])
    slide("pb-setup", 2, "The experiment", f'''<div class="row grow" style="gap:40px">
{iso_scene()}
<div class="col grow" style="justify-content:space-between;padding:10px 0 20px">{specs}</div>
</div>''')

    slide("pb-3d", 2, "The bubble in 3D: growth and pinch-off", f'''<div data-artifact="{LINK3D}" data-live style="position:absolute;left:128px;top:236px;width:1664px;height:680px">
<h3><a href="{LINK3D}">Live 3D view: the bubble grows, necks and breaks</a></h3>
<p class="t">The channel, the heated floor and the bubble, to scale. The body is round about its center axis. At the end the neck closes and the bubble breaks. Drag to turn it.</p>
</div>''')

    # frames sheet: 3 x 4 panels of 538 x 91 px with gaps 25 and 46
    labs = ""
    for k in range(1, 13):
        r, c = (k - 1) // 3, (k - 1) % 3
        note = "" if k <= 10 else (" · nose leaves the view" if k == 11 else " · next cycle")
        labs += f'<p class="lab sm" style="left:{c * 563}px;top:{r * 137}px;width:500px;color:{INK}"><b>{k}</b> · {(k - 1) * 0.5:.1f} ms{note}</p>'
    slide("pb-frames", 2, "Twelve camera frames", f'''<div class="fig" style="width:1664px;height:540px">
<img src="{IMG["frames"]}" alt="The twelve high-speed camera images of the bubble seen from above, half a millisecond apart, each with its traced outline in orange: the bubble grows from a short drop shape into a long body with a wide head" style="position:absolute;left:0;top:36px;width:1664px;height:502px;object-fit:contain">
{labs}
</div>
<div class="grow"></div>
<div class="row mid" style="gap:40px">
<p class="t grow">Liquid flows from left to right. The <span class="c-peach"><b>orange line</b></span> is the traced edge of the bubble, the only thing that is measured. Frames 1 to 10 are analyzed.</p>
<p class="pill bg-blue c-blue" style="align-self:center">4.5 ms in total</p>
</div>''')

    tiles = "".join(f'<div class="col grow" style="gap:6px"><p class="num2">{n}</p><p class="sm">{t}</p></div>' for n, t in [
        ("1.40 mm", "length after 4.5 ms. It started at 0.58 mm."),
        ("229 mm/s", "speed of the nose at the end. It started at 155 mm/s."),
        ("234 µm", "width of the head, in a channel 300 µm wide."),
        ("33 µm", "gap left between the head and each side wall."),
    ])
    slide("pb-anatomy", 2, "Anatomy of the bubble", f'''{anatomy()}
<div class="grow"></div>
<div class="row" style="gap:40px">{tiles}</div>''')

    def col(ic, tone, ttl, items, i):
        li = "".join(f"<li>{x}</li>" for x in items)
        return card(head_row(ic, tone, ttl) + f'<ul class="t" style="padding-left:30px">{li}</ul>', "grow", i=i)
    slide("pb-known", 2, "What is known and what is not", f'''<div class="row">
{col("CheckmarkCircle01", "mint", "Measured", ["Outline of the bubble in every frame", "Size of the channel", "Time between frames"], 0)}
{col("HelpCircle", "butter", "Known only roughly", ["Inlet flow: a range, 14 to 20 mL/h", "The outline is the middle of a dark band 54 to 62 µm thick"], 1)}
{col("ViewOffSlash", "peach", "Not measured", ["Velocity, pressure and temperature of the liquid", "Heat input and inlet temperature", "System pressure"], 2)}
</div>
<div class="grow"></div>
<div class="card tint bg-blue" style="padding:30px 36px;gap:10px">
<p class="sm strong c-blue">THE TASK</p>
<p class="lead">Find the velocity, pressure and temperature of the liquid that obey the conservation laws and follow the measured, moving outline at every instant.</p>
</div>''')

    slide("pb-system", 2, "The system we solved, in one view", f'''{system_view()}
<div class="grow"></div>
<div class="row" style="gap:20px">
{mini("On the moving edge", ["Liquid moves with the edge. No shear. Boiling temperature. Pressure jump = surface tension × curvature."], "bg-lav", "1.6")}
{mini("Start", ["5 ms before frame 1, from ten start-up outlines."], "bg-soft", "1")}
{mini("Heat", ["Not measured: three zones inferred from the growth. Inlet liquid at boiling point."], "bg-peach", "1.25")}
{mini("Solved for", ["Liquid velocity, pressure, temperature, vapor pressure and inflow f(t)."], "bg-mint", "1.15")}
</div>''')

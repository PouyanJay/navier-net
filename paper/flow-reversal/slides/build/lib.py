"""Helpers for the deck builder: colours, icons, real bubble outlines, figures with text labels, slide wrappers."""
import json, os, html
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(os.path.dirname(HERE), "deck")
SLIDES = os.path.join(ROOT, "project", "slides")
os.makedirs(SLIDES, exist_ok=True)

# palette
INK, BODY, MUTE, PAPER, CARD, RULE = "#283044", "#515B73", "#666F88", "#FBF9F5", "#FFFEFB", "#E6DFD2"
BLUE, BLUE_D, BLUE_T = "#D6E4F6", "#5B8DCB", "#3E6AA8"       # liquid, forward
PEACH, PEACH_D, PEACH_T = "#FADCC8", "#E08A5B", "#B05428"    # backward, heat
LAV, LAV_D, LAV_T = "#E1DAF4", "#8D7CC6", "#6553A3"          # vapour
MINT, MINT_D, MINT_T = "#D2EBDD", "#5BAA88", "#2F7A5B"       # model, checks
BUTTER, GOLD_D, GOLD_T = "#F6E9BC", "#C9A33A", "#8A6A12"     # pinch-off, highlight
LIQ = "#E6EEF9"
WALL = "#B9C0CF"

ICONS = json.load(open(os.path.join(HERE, "icons.json")))
ATTR = {"strokeLinejoin": "stroke-linejoin", "strokeLinecap": "stroke-linecap", "strokeWidth": "stroke-width", "fillRule": "fill-rule", "clipRule": "clip-rule"}


def icon(name, size=40, color=INK, sw=None):
    parts = []
    for tag, at in ICONS[name + "Icon"]:
        a = []
        for k, v in at.items():
            if k == "key":
                continue
            if v == "currentColor":
                v = color
            if k == "strokeWidth" and sw:
                v = str(sw)
            a.append(f'{ATTR.get(k, k)}="{v}"')
        parts.append(f"<{tag} {' '.join(a)}/>")
    return f'<svg data-alt="decorative" width="{size}" height="{size}" viewBox="0 0 24 24" fill="none">{"".join(parts)}</svg>'


def chip(name, tone, size=76, isz=42):
    bg, col = {"blue": (BLUE, BLUE_T), "peach": (PEACH, PEACH_T), "lav": (LAV, LAV_T), "mint": (MINT, MINT_T), "butter": (BUTTER, GOLD_T), "ink": (INK, "#F4F1EA")}[tone]
    return f'<div class="chip" style="background:{bg};width:{size}px;height:{size}px">{icon(name, isz, col)}</div>'


# ---------- real outlines ----------
_arc = np.load("./data/processed/Series-1-w300/outline.npz")
L_UM, H_UM, ROOT_UM, VIEW_UM = 300.0, 150.0, 225.0, 1725.8
_axis = float(_arc["axis_star"])
OUT = np.stack([_arc["stations"][..., 0] * L_UM, (_arc["stations"][..., 1] - _axis) * L_UM], -1)  # (11, 640, 2) um, y centred
TIMES = _arc["t_star"] * 1.5


def outline_path(frame, s, ox, oy, step=2, x0=0.0):
    """SVG path of frame (1-based); px = ox + (x_um - x0) * s, py = oy + y_um * s (oy = centreline)."""
    P = OUT[frame - 1][::step]
    pts = [f"{ox + (x - x0) * s:.1f} {oy + y * s:.1f}" for x, y in P]
    return "M" + " L".join(pts) + " Z"


def width_profile(frame, xg):
    P = OUT[frame - 1]
    up = P[:321]
    x, y = up[::-1, 0], np.abs(up[::-1, 1])
    keep = np.r_[True, np.diff(x) > 0]
    return 2 * np.interp(xg, x[keep], y[keep], left=0, right=0)


# ---------- figures ----------
def tw(text, size):
    import re
    plain = re.sub(r"<[^>]+>", "", html.unescape(text))
    return int(len(plain) * size * 0.56 + 14)


class Fig:
    count = 0

    def __init__(self, w, h, label):
        self.w, self.h, self.label = w, h, label
        self.svg, self.labs, self.markers = [], [], {}
        Fig.count += 1
        self.uid = f"f{Fig.count}"

    def add(self, s):
        self.svg.append(s)
        return self

    def marker(self, color):
        mid = self.uid + "m" + color.strip("#")
        self.markers[mid] = f'<marker id="{mid}" orient="auto" markerWidth="5" markerHeight="5" refX="2" refY="2" overflow="visible"><path d="M0 0 L4.4 2 L0 4 Z" fill="{color}" stroke="none"/></marker>'
        return mid

    def arrow(self, x1, y1, x2, y2, color, width=5, dash=None, opacity=1):
        mid = self.marker(color)
        d = f' stroke-dasharray="{dash}"' if dash else ""
        self.add(f'<path d="M{x1:.1f} {y1:.1f} L{x2:.1f} {y2:.1f}" fill="none" stroke="{color}" stroke-width="{width}" stroke-linecap="round" marker-end="url(#{mid})"{d} opacity="{opacity}"/>')
        return self

    def curve(self, d, color, width=5, dash=None, head=True):
        me = f' marker-end="url(#{self.marker(color)})"' if head else ""
        ds = f' stroke-dasharray="{dash}"' if dash else ""
        self.add(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="{width}" stroke-linecap="round" stroke-linejoin="round"{me}{ds}/>')
        return self

    def line(self, x1, y1, x2, y2, color, width=2, dash=None):
        ds = f' stroke-dasharray="{dash}"' if dash else ""
        self.add(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{color}" stroke-width="{width}" stroke-linecap="round"{ds}/>')
        return self

    def rect(self, x, y, w, h, fill, rx=0, stroke=None, sw=2, opacity=1):
        st = f' stroke="{stroke}" stroke-width="{sw}"' if stroke else ""
        self.add(f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{rx}" fill="{fill}"{st} opacity="{opacity}"/>')
        return self

    def circle(self, x, y, r, fill, stroke=None, sw=2):
        st = f' stroke="{stroke}" stroke-width="{sw}"' if stroke else ""
        self.add(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" fill="{fill}"{st}/>')
        return self

    def poly(self, xs, ys, color, width=5, dash=None, fill="none"):
        d = "M" + " L".join(f"{x:.1f} {y:.1f}" for x, y in zip(xs, ys))
        ds = f' stroke-dasharray="{dash}"' if dash else ""
        self.add(f'<path d="{d}" fill="{fill}" stroke="{color}" stroke-width="{width}" stroke-linecap="round" stroke-linejoin="round"{ds}/>')
        return self

    def lab(self, x, y, text, size=24, color=BODY, anchor="l", weight=400, w=None, family=None, italic=False):
        """y is the vertical centre of the line."""
        w = w or tw(text, size)
        left = {"l": x, "c": x - w / 2, "r": x - w}[anchor]
        al = {"l": "left", "c": "center", "r": "right"}[anchor]
        top = y - size * 0.6
        fam = f"font-family:{family};" if family else ""
        it = "font-style:italic;" if italic else ""
        self.labs.append(f'<p class="lab" style="left:{left:.0f}px;top:{top:.0f}px;width:{w:.0f}px;text-align:{al};font-size:{size}px;color:{color};font-weight:{weight};{fam}{it}">{text}</p>')
        return self

    def html(self, style="", cls=""):
        defs = f'<defs>{"".join(self.markers.values())}</defs>' if self.markers else ""
        lab = html.escape(self.label, quote=True)
        return (f'<div class="fig {cls}" style="width:{self.w}px;height:{self.h}px;{style}">'
                f'<svg aria-label="{lab}" style="position:absolute;left:0;top:0" width="{self.w}" height="{self.h}" viewBox="0 0 {self.w} {self.h}">{defs}{"".join(self.svg)}</svg>'
                f'{"".join(self.labs)}</div>')


class Plot(Fig):
    def __init__(self, w, h, xlim, ylim, label, ml=84, mr=24, mt=44, mb=74):
        super().__init__(w, h, label)
        self.xlim, self.ylim = xlim, ylim
        self.x0, self.x1, self.y0, self.y1 = ml, w - mr, h - mb, mt

    def X(self, x):
        return self.x0 + (np.asarray(x, float) - self.xlim[0]) / (self.xlim[1] - self.xlim[0]) * (self.x1 - self.x0)

    def Y(self, y):
        return self.y0 + (np.asarray(y, float) - self.ylim[0]) / (self.ylim[1] - self.ylim[0]) * (self.y1 - self.y0)

    def axes(self, xticks, yticks, xlabel, ylabel, xfmt="{:g}", yfmt="{:g}", grid=True):
        for v in yticks:
            y = float(self.Y(v))
            if grid:
                self.line(self.x0, y, self.x1, y, "#ECE6DA", 2)
            self.lab(self.x0 - 14, y, yfmt.format(v), 24, MUTE, "r")
        for v in xticks:
            x = float(self.X(v))
            self.line(x, self.y0, x, self.y0 + 8, "#B8B2A6", 2)
            self.lab(x, self.y0 + 28, xfmt.format(v), 24, MUTE, "c")
        self.line(self.x0, self.y0, self.x1, self.y0, "#B8B2A6", 2)
        self.lab((self.x0 + self.x1) / 2, self.h - 14, xlabel, 24, MUTE, "c")
        self.lab(self.x0 - 60, 14, ylabel, 24, MUTE, "l")
        return self

    def series(self, xs, ys, color, width=5, dash=None):
        return self.poly(self.X(xs), self.Y(ys), color, width, dash)

    def dots(self, xs, ys, color, r=8, ring=CARD):
        for x, y in zip(self.X(xs), self.Y(ys)):
            self.circle(float(x), float(y), r, color, ring, 3)
        return self

    def band_y(self, y0, y1, color, opacity=1):
        a, b = float(self.Y(y1)), float(self.Y(y0))
        return self.rect(self.x0, a, self.x1 - self.x0, b - a, color, opacity=opacity)

    def band_x(self, xa, xb, color, opacity=1):
        a, b = float(self.X(xa)), float(self.X(xb))
        return self.rect(a, self.y1, b - a, self.y0 - self.y1, color, opacity=opacity)


# ---------- slides ----------
PARTS = {1: ("Why it matters", "p1"), 2: ("The problem", "p2"), 3: ("The method", "p3"), 4: ("Results", "p4"), 5: ("The model", "p5"), 6: ("Wrap-up", "p6")}
SHORT = "Hidden flow reversal around a growing confined bubble"
ORDER = []


def foot():
    return f'<div class="foot"><p>{SHORT}</p><div class="pg"></div></div>'


def write(sid, content):
    ORDER.append(sid)
    with open(os.path.join(SLIDES, sid + ".html"), "w") as f:
        f.write(content.strip() + "\n")


def slide(sid, part, title, body, cls="", eyebrow=None):
    name, pc = PARTS[part]
    write(sid, f'<section id="{sid}" class="{pc} {cls}" data-transition="fade">\n<p class="eyebrow">{eyebrow or name}</p>\n<h2>{title}</h2>\n{body}\n{foot()}\n</section>')


def divider(sid, part, title, text):
    name, pc = PARTS[part]
    steps = "".join(f'<p class="step {"on" if k == part else ""}">{PARTS[k][0]}</p>' for k in (1, 2, 3, 4, 5))
    write(sid, f'<section id="{sid}" class="{pc} divider" data-transition="fade">\n<p class="dnum">0{part}</p>\n<h2 class="dtitle">{title}</h2>\n<p class="dtext">{text}</p>\n<div class="steps">{steps}</div>\n</section>')


def card(inner, cls="", style="", i=None):
    st = f"--i:{i};" if i is not None else ""
    c = "card in" if i is not None else "card"
    return f'<div class="{c} {cls}" style="{st}{style}">{inner}</div>'


def frac(num, den, size=40):
    return f'<div class="frac"><p class="eq" style="font-size:{size}px">{num}</p><p class="eq den" style="font-size:{size}px">{den}</p></div>'


def eq(text, size=40, color=None):
    c = f";color:{color}" if color else ""
    return f'<p class="eq" style="font-size:{size}px{c}">{text}</p>'


def channel(fig, x, y, w, h, wall=10, liq=LIQ):
    """Top view of the channel: liquid band with two side walls. (x, y) is the top-left of the liquid."""
    fig.rect(x, y, w, h, liq)
    fig.rect(x, y - wall, w, wall, WALL, rx=3)
    fig.rect(x, y + h, w, wall, WALL, rx=3)
    return fig

IMG = {"frames": "/_blob/798aeaf4195a6cb9b0fdadc58200c1b6", "fields": "/_blob/0a7bda8df9195db21ab0cdb89077ff14", "vel06": "/_blob/d34990107b37ca0554cd82a7ee293f59", "vel10": "/_blob/1de7629cd6b2084760314e795a441c63"}


def bubble_scene(w, h, frame, s, ox, cy, label, wall=10, x0=0.0, x1=VIEW_UM, liq=LIQ, fill=LAV, stroke=LAV_D, sw=3):
    """Channel top view with the real outline of one frame; px(x_um) = ox + (x_um - x0) * s."""
    f = Fig(w, h, label)
    channel(f, ox, cy - 150 * s, (x1 - x0) * s, 300 * s, wall, liq)
    f.add(f'<clipPath id="{f.uid}c"><rect x="{ox}" y="{cy - 150 * s}" width="{(x1 - x0) * s}" height="{300 * s}"/></clipPath>')
    f.add(f'<path d="{outline_path(frame, s, ox, cy, x0=x0)}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}" stroke-linejoin="round" clip-path="url(#{f.uid}c)"/>')
    return f


def head_row(icon_name, tone, title):
    return f'<div class="row mid" style="gap:20px">{chip(icon_name, tone)}<h3>{title}</h3></div>'


def read_strip(how, what, tone="mint"):
    """Two plain-language boxes under a graph: how to read it, and what it tells us."""
    bg = {"mint": "bg-mint", "blue": "bg-blue", "peach": "bg-peach", "lav": "bg-lav", "butter": "bg-butter"}[tone]
    return (f'<div class="row" style="gap:24px"><div class="card tint bg-soft grow" style="padding:24px 30px;gap:6px"><p class="sm strong">How to read it</p><p class="sm">{how}</p></div>'
            f'<div class="card tint {bg} grow" style="padding:24px 30px;gap:6px"><p class="sm strong">What it tells us</p><p class="sm c-ink">{what}</p></div></div>')

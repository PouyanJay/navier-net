"""Write tex/fig_setup.tex: the problem schematic in TikZ, in-plane geometry at true scale, with the traced outlines of frames 1, 6 and 10."""
import numpy as np
arc = np.load("./data/processed/Series-1-w300/outline.npz")
L = 300.0; Y0 = 4.2135                       # shift so that the side walls sit at y = 0 and y = 300 um
XV, XC, XH = 1725.8, 233.0, 600.0
XE = 1990.0                                  # drawn end; the channel continues to 2726 um behind a break
S = 13.3 / XE                                # cm per um
c = lambda v: f"{v * S:.3f}"


def path(k, step=4):
    st = arc["stations"][k - 1] * L
    return " -- ".join(f"({c(st[i, 0])},{c(st[i, 1] + Y0)})" for i in range(0, 640, step)) + " -- cycle"


def brk(y0, y1):
    """A break mark across the channel at the drawn end."""
    x = XE - 55
    return rf"\fill[white] ({c(x - 9)},{c(y0 - 6)}) rectangle ({c(x + 9)},{c(y1 + 6)}); \draw[mut,line width=0.4pt] ({c(x - 9)},{c(y0 - 10)}) -- ({c(x - 9)},{c(y1 + 10)}); \draw[mut,line width=0.4pt] ({c(x + 9)},{c(y0 - 10)}) -- ({c(x + 9)},{c(y1 + 10)});"


st6 = arc["stations"][5] * L; nose6, root6 = st6[0, 0], st6[320, 0]
h6 = st6[:321, 1].max() - (float(arc["axis_star"]) * L); xh6 = st6[np.argmax(st6[:321, 1]), 0]
T = []; A = T.append
A(r"\begin{tikzpicture}[font=\footnotesize,>=Latex,line cap=round,line join=round]")
A(r"\definecolor{hot}{HTML}{E9A06B}\definecolor{warm}{HTML}{F8E3CC}\definecolor{liq}{HTML}{EAF1F8}\definecolor{ink}{HTML}{1C2430}\definecolor{mut}{HTML}{5B6675}\definecolor{acc}{HTML}{2F6FB5}\definecolor{org}{HTML}{D9631E}")
# ---------------- (a) plan view
A(r"\begin{scope}")
A(rf"\fill[liq] (0,0) rectangle ({c(XE)},{c(300)});")
A(rf"\fill[pattern=north east lines,pattern color=mut!60] (0,{c(300)}) rectangle ({c(XE)},{c(326)}); \fill[pattern=north east lines,pattern color=mut!60] (0,{c(-26)}) rectangle ({c(XE)},0);")
A(rf"\draw[ink,line width=0.9pt] (0,0) -- ({c(XE)},0); \draw[ink,line width=0.9pt] (0,{c(300)}) -- ({c(XE)},{c(300)});")
A(rf"\draw[mut,dash dot,line width=0.4pt] (0,{c(150)}) -- ({c(XE)},{c(150)});")
A(rf"\draw[acc,densely dashed,line width=0.5pt] {path(1)}; \draw[acc,densely dashed,line width=0.5pt] {path(10)};")
A(rf"\fill[white] {path(6)}; \draw[ink,line width=0.9pt] {path(6)};")
A(rf"\draw[acc,densely dashed,line width=0.5pt] {path(1)}; \draw[acc,densely dashed,line width=0.5pt] {path(10)};")
A(rf"\fill[ink] ({c(XC)},{c(150)}) circle (1.3pt);")
for y in (30, 70, 110, 150, 190, 230, 270):
    k = 6.928 / 300.0; prof = (1 - np.cosh(k * (y - 150)) / np.cosh(k * 150)) / (1 - np.tanh(k * 150) / (k * 150))
    A(rf"\draw[acc,->,line width=0.5pt] ({c(-135)},{c(y)}) -- ({c(-135 + 85 * prof)},{c(y)});")
A(rf"\node[acc,anchor=east,align=right,inner sep=1pt] at ({c(-150)},{c(150)}) {{inlet:\\$Q_{{\mathrm{{in}}}}(t)$,\\$T=T_{{\mathrm{{sat}}}}$}};")
A(rf"\draw[mut,line width=0.4pt,densely dotted] ({c(XV)},{c(-26)}) -- ({c(XV)},{c(326)});")
A(brk(0, 300))
A(rf"\node[mut,anchor=south,inner sep=1.5pt] at ({c(XE)},{c(330)}) {{outlet}};")
A(rf"\node[ink,anchor=south,inner sep=1.5pt] at ({c(XC)},{c(330)}) {{cavity}}; \draw[mut,line width=0.3pt] ({c(XC)},{c(330)}) -- ({c(XC)},{c(157)});")
A(rf"\node[ink,anchor=south,inner sep=1.5pt] at ({c(xh6)},{c(330)}) {{gap $g$}}; \draw[ink,-{{Latex[length=3pt,width=2.4pt]}},line width=0.4pt] ({c(xh6)},{c(330)}) -- ({c(xh6)},{c(300)}); \draw[ink,-{{Latex[length=3pt,width=2.4pt]}},line width=0.4pt] ({c(xh6)},{c(150 + h6 - 45)}) -- ({c(xh6)},{c(150 + h6)});")
A(rf"\node[ink,anchor=south,inner sep=1.5pt] at ({c(1500)},{c(330)}) {{frame 10}}; \draw[mut,line width=0.3pt] ({c(1500)},{c(330)}) -- ({c(1500)},{c(268)});")
A(rf"\node[ink,anchor=south,inner sep=1.5pt] at ({c(640)},{c(330)}) {{frame 1}}; \draw[mut,line width=0.3pt] ({c(640)},{c(330)}) -- ({c(660)},{c(268)});")
A(rf"\node[ink,anchor=south,inner sep=1.5pt] at ({c(908)},{c(330)}) {{neck}}; \draw[mut,line width=0.3pt] ({c(908)},{c(330)}) -- ({c(908)},{c(200)});")  # frame 10: neck at x = 908 um, 94 um wide
A(rf"\node[ink] at ({c(585)},{c(150)}) {{vapour: $p_v(t)$, $T_{{\mathrm{{sat}}}}$}};")
A(rf"\node[ink,anchor=north,inner sep=1.5pt] at ({c(root6 + 10)},{c(-30)}) {{root (pinned)}}; \draw[mut,line width=0.3pt] ({c(root6 + 10)},{c(-30)}) -- ({c(root6 + 3)},{c(145)});")
A(rf"\node[ink,anchor=north,inner sep=1.5pt] at ({c(xh6 - 30)},{c(-30)}) {{head (frame 6)}}; \draw[mut,line width=0.3pt] ({c(xh6 - 30)},{c(-30)}) -- ({c(xh6 - 5)},{c(150 - h6)});")
A(rf"\node[ink,anchor=north,inner sep=1.5pt] at ({c(nose6 + 60)},{c(-30)}) {{nose}}; \draw[mut,line width=0.3pt] ({c(nose6 + 60)},{c(-30)}) -- ({c(nose6 + 1)},{c(140)});")
A(rf"\draw[org,->,line width=0.7pt] ({c(nose6 + 8)},{c(150)}) -- ({c(nose6 + 120)},{c(150)}) node[anchor=south,pos=0.62,inner sep=3pt] {{$U_{{\mathrm{{n}}}}$}};")
A(rf"\node[mut,anchor=north,inner sep=1.5pt] at ({c(650)},{c(-30)}) {{walls: no slip, adiabatic}};")
A(rf"\node[mut,anchor=south west,inner sep=2.5pt,font=\scriptsize] at ({c(28)},{c(150)}) {{symmetry}};")
A(rf"\node[ink,anchor=north,inner sep=1.5pt] at ({c(1560)},{c(-30)}) {{liquid: $\vect{{u}}$, $p_l$, $T$}}; \draw[mut,line width=0.3pt] ({c(1560)},{c(-30)}) -- ({c(1560)},{c(28)});")
A(rf"\draw[ink,<->,line width=0.4pt] ({c(XV + 70)},0) -- ({c(XV + 70)},{c(300)}) node[pos=0.25,fill=liq,inner sep=1pt] {{$W$}};")
A(rf"\draw[ink,->,line width=0.5pt] (0,0) -- ({c(110)},0) node[anchor=south,inner sep=1.5pt] {{$x$}}; \draw[ink,->,line width=0.5pt] (0,0) -- (0,{c(110)}) node[anchor=west,inner sep=1.5pt] {{$y$}};")
A(rf"\node[anchor=south west,font=\small\bfseries,inner sep=0pt] at ({c(-370)},{c(385)}) {{(a) plan view: what the camera sees}};")
A(r"\end{scope}")
# ---------------- heater strip
A(r"\begin{scope}[yshift=-1.25cm]")
A(rf"\fill[white] (0,0) rectangle ({c(XC)},0.26); \fill[hot] ({c(XC)},0) rectangle ({c(XH)},0.26); \fill[warm] ({c(XH)},0) rectangle ({c(XE)},0.26); \draw[mut,line width=0.3pt] (0,0) rectangle ({c(XE)},0.26); \draw[mut,line width=0.3pt] ({c(XC)},0) -- ({c(XC)},0.26); \draw[mut,line width=0.3pt] ({c(XH)},0) -- ({c(XH)},0.26);")
A(brk(-2, 44).replace(str(c(-2 - 6)), "-0.03").replace(str(c(44 + 6)), "0.29").replace(str(c(-2 - 10)), "-0.05").replace(str(c(44 + 10)), "0.31"))
A(rf"\node[anchor=east,align=right,inner sep=1pt] at ({c(-150)},0.13) {{$q''(x)$ (\si{{\watt\per\centi\metre\squared}})}};")
A(rf"\node[mut] at ({c(0.5 * XC)},0.13) {{$0$}}; \node[ink] at ({c(0.5 * (XC + XH))},0.13) {{$q_h=6.5$}}; \node[ink] at ({c(0.5 * (XH + XV))},0.13) {{$q_w=0.75$}};")
for x, lab in ((0, "0"), (XC, "233"), (XH, "600"), (XV, "1726")):
    A(rf"\draw[mut,line width=0.3pt] ({c(x)},0) -- ({c(x)},-0.07); \node[mut,anchor=north,inner sep=1.5pt] at ({c(x)},-0.07) {{{lab}}};")
A(rf"\node[mut,anchor=north,inner sep=1.5pt] at ({c(XE)},-0.07) {{2726}}; \draw[mut,line width=0.3pt] ({c(XE)},0) -- ({c(XE)},-0.07); \node[mut,anchor=east,inner sep=1pt] at ({c(-150)},-0.24) {{$x$ (\si{{\micro\metre}})}};")
A(rf"\draw[mut,decorate,decoration={{brace,mirror,amplitude=3pt}}] (0,-0.47) -- ({c(XV)},-0.47) node[midway,anchor=north,yshift=-3pt] {{camera view: outlines known}};")
A(rf"\draw[mut,decorate,decoration={{brace,mirror,amplitude=3pt}}] ({c(XV)},-0.47) -- ({c(XE)},-0.47) node[midway,anchor=north,yshift=-3pt] {{model only}};")
A(r"\end{scope}")
# ---------------- (b) section along the centreline
A(r"\begin{scope}[yshift=-4.25cm]")
H = 150.0; d = 9.0
A(rf"\fill[liq] (0,0) rectangle ({c(XE)},{c(H)});")
A(rf"\fill[pattern=north east lines,pattern color=mut!60] (0,{c(H)}) rectangle ({c(XE)},{c(H + 26)});")
A(rf"\fill[mut!25] (0,{c(-26)}) rectangle ({c(XC)},0); \fill[hot] ({c(XC)},{c(-26)}) rectangle ({c(XH)},0); \fill[warm] ({c(XH)},{c(-26)}) rectangle ({c(XE)},0);")
A(rf"\draw[ink,line width=0.9pt] (0,0) -- ({c(XE)},0); \draw[ink,line width=0.9pt] (0,{c(H)}) -- ({c(XE)},{c(H)});")
r = (H - 2 * d) / 2
shape = rf"({c(XC)},{c(1)}) .. controls ({c(XC + 6)},{c(d)}) .. ({c(XC + 50)},{c(d)}) -- ({c(nose6 - r)},{c(d)}) arc (-90:90:{c(r)}) -- ({c(XC + 70)},{c(H - d)}) .. controls ({c(XC + 15)},{c(H - d)}) and ({c(XC - 8)},{c(70)}) .. ({c(XC)},{c(1)})"
A(rf"\fill[acc!50] ({c(XC + 50)},0) rectangle ({c(nose6 - r)},{c(d)});")
A(rf"\fill[white] {shape} -- cycle; \draw[ink,line width=0.9pt] {shape};")
A(rf"\node[ink] at ({c(0.5 * (XC + nose6))},{c(H / 2)}) {{vapour}};")
A(rf"\node[acc,anchor=north west,align=left,inner sep=1pt] at ({c(nose6 + 40)},{c(-36)}) {{liquid film left on the floor (thickness $\delta_\mu$,\\drawn thicker than it is), evaporated by $q''$}}; \draw[acc,line width=0.3pt] ({c(nose6 + 38)},{c(-46)}) -- ({c(nose6 - 190)},{c(d / 2)});")
for zz in (25, 50, 75, 100, 125):
    prof = 6 * (zz / H) * (1 - zz / H) / 1.5
    A(rf"\draw[acc,->,line width=0.5pt] ({c(-135)},{c(zz)}) -- ({c(-135 + 85 * prof)},{c(zz)});")
A(rf"\node[acc,anchor=east,align=right,inner sep=1pt] at ({c(-150)},{c(75)}) {{profile\\across\\the depth}};")
A(brk(0, H))
A(rf"\draw[ink,<->,line width=0.4pt] ({c(XV + 70)},0) -- ({c(XV + 70)},{c(H)}) node[midway,fill=liq,inner sep=1pt] {{$H$}};")
A(rf"\node[mut,anchor=south,inner sep=1.5pt] at ({c(1380)},{c(H + 28)}) {{cover (not heated)}}; \node[ink,anchor=north,inner sep=1.5pt] at ({c(0.5 * (XC + XH))},{c(-30)}) {{heated floor}};")
A(rf"\draw[ink,->,line width=0.5pt] (0,0) -- ({c(110)},0) node[anchor=south,inner sep=1.5pt] {{$x$}}; \draw[ink,->,line width=0.5pt] (0,0) -- (0,{c(100)}) node[anchor=west,inner sep=1.5pt] {{$z$}};")
A(rf"\node[anchor=south west,font=\small\bfseries,inner sep=0pt] at ({c(-370)},{c(H + 75)}) {{(b) section along the centreline: what the depth-averaged model stands for}};")
A(r"\end{scope}")
# ---------------- (c) cross-section at the head
S2 = 0.0125; c2 = lambda v: f"{v * S2:.3f}"
A(r"\begin{scope}[yshift=-8.55cm,xshift=-1.2cm]")
A(rf"\fill[liq] (0,0) rectangle ({c2(300)},{c2(150)}); \fill[warm] (0,{c2(-22)}) rectangle ({c2(300)},0); \fill[pattern=north east lines,pattern color=mut!60] (0,{c2(150)}) rectangle ({c2(300)},{c2(172)});")
A(rf"\fill[pattern=north east lines,pattern color=mut!60] ({c2(-22)},{c2(-22)}) rectangle (0,{c2(172)}); \fill[pattern=north east lines,pattern color=mut!60] ({c2(300)},{c2(-22)}) rectangle ({c2(322)},{c2(172)});")
A(rf"\draw[ink,line width=0.9pt] (0,0) rectangle ({c2(300)},{c2(150)});")
g = 150 - h6; rr = 75 - 4
shape2 = rf"({c2(g + rr)},{c2(4)}) -- ({c2(300 - g - rr)},{c2(4)}) arc (-90:90:{c2(rr)}) -- ({c2(g + rr)},{c2(146)}) arc (90:270:{c2(rr)}) -- cycle"
A(rf"\fill[white] {shape2}; \draw[ink,line width=0.9pt] {shape2};")
A(rf"\node[ink] at ({c2(120)},{c2(98)}) {{vapour}};")
A(rf"\draw[ink,<->,line width=0.4pt] (0,{c2(75)}) -- ({c2(g)},{c2(75)}); \node[ink,anchor=east,inner sep=1pt] at ({c2(-26)},{c2(75)}) {{$g$}};")
A(rf"\draw[ink,<->,line width=0.4pt] ({c2(0)},{c2(-42)}) -- ({c2(300)},{c2(-42)}) node[midway,fill=white,inner sep=1pt] {{$W=\SI{{300}}{{\micro\metre}}$}};")
A(rf"\draw[ink,<->,line width=0.4pt] ({c2(345)},0) -- ({c2(345)},{c2(150)}) node[midway,rotate=90,anchor=north,inner sep=2.5pt] {{$H=\SI{{150}}{{\micro\metre}}$}};")
A(rf"\draw[org,line width=0.5pt,->] ({c2(300 - g - rr)},{c2(75)}) -- ++(35:{c2(rr)}) node[pos=0.36,sloped,below,inner sep=1.5pt,font=\scriptsize] {{$\simeq H/2$}};")
A(rf"\node[anchor=north west,align=left,inner sep=0pt,text width=9.3cm] at ({c2(412)},{c2(168)}) {{\textcolor{{org}}{{The meniscus is curved across the depth (curvature $\kappa_\perp\simeq 2/H$) and in the plan view (curvature $\kappa_\parallel$).}} The two-dimensional model carries depth-averaged liquid fields $\vect{{u}}(x,y,t)$, $p_l(x,y,t)$, $T(x,y,t)$; the depth enters through wall friction, a profile factor on inertia, the floor heat source and the supplied curvature $\kappa_\perp$. The shape across the depth was not measured: (b) and (c) show what the model assumes. The model takes the traced outline of (a), which is the centre of the dark band in the images, as the edge of the vapour, so $g$ is the distance from that outline to the side wall. $y$ and $z$ are measured from a side wall and from the floor.}};")
A(rf"\node[anchor=south west,font=\small\bfseries,inner sep=0pt] at ({c2(-25)},{c2(190)}) {{(c) cross-section through the head}};")
A(r"\end{scope}")
A(r"\end{tikzpicture}")
open("./paper/flow-reversal/tex/fig_setup.tex", "w").write("\n".join(T) + "\n")

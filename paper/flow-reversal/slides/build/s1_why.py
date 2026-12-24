from lib import *


def side_view():
    f = Fig(1664, 230, "Side view of a channel: a long vapor bubble fills the channel and a thin liquid film is left between the bubble and each wall")
    f.rect(0, 64, 1664, 110, LIQ)
    f.rect(0, 50, 1664, 14, WALL, rx=4)
    f.rect(0, 174, 1664, 14, WALL, rx=4)
    f.rect(330, 72, 1000, 94, LAV, rx=47, stroke=LAV_D, sw=3)
    for y in (96, 142):
        f.arrow(40, y, 190, y, BLUE_D, 5)
    f.line(1000, 34, 1000, 68, INK, 2)
    f.circle(1000, 68, 5, INK)
    f.lab(1000, 16, "thin liquid film", 24, INK, "c", 600)
    f.lab(830, 119, "vapor bubble", 24, LAV_T, "c", 600)
    f.lab(1500, 119, "liquid", 24, BLUE_T, "c", 600)
    f.lab(832, 212, "side view of the channel", 24, MUTE, "c")
    return f.html()


def film_panel(dry):
    w, h = 760, 250
    f = Fig(w, h, "Close view of the heated wall under the bubble: " + ("the film has dried out in the middle and the wall touches the vapor" if dry else "a thin liquid film covers the wall and evaporates"))
    f.rect(0, 0, w, 150, LAV, rx=14)
    f.rect(0, 190, w, 60, "#D9DCE4", rx=10)
    if dry:
        f.rect(0, 150, 230, 40, BLUE)
        f.rect(530, 150, 230, 40, BLUE)
        f.add(f'<path d="M230 150 Q260 152 270 190 L230 190 Z" fill="{BLUE}"/><path d="M530 150 Q500 152 490 190 L530 190 Z" fill="{BLUE}"/>')
        f.rect(272, 190, 216, 60, PEACH_D, opacity=0.75)
        f.lab(380, 220, "dry spot, hot wall", 24, "#FFFEFB", "c", 600)
        for x in (100, 660):
            f.arrow(x, 146, x, 96, BLUE_D, 4, dash="2 9")
        f.lab(380, 60, "vapor", 24, LAV_T, "c", 600)
    else:
        f.rect(0, 150, w, 40, BLUE)
        for x in (120, 290, 460, 630):
            f.arrow(x, 146, x, 96, BLUE_D, 4, dash="2 9")
        for x in (205, 375, 545):
            f.arrow(x, 240, x, 200, PEACH_D, 5)
        f.lab(380, 50, "vapor", 24, LAV_T, "c", 600)
        f.lab(700, 170, "film", 24, BLUE_T, "c", 600)
        f.lab(700, 220, "wall", 24, BODY, "c", 600)
    return f.html()


def question_panel(back):
    s, x1 = 0.53, 1400
    f = bubble_scene(760, 200, 5, s, 8, 100, "Top view of the bubble in the channel: " + ("is the liquid in the gaps beside the head moving backward?" if back else "the liquid in the gaps beside the bubble moves forward with the flow"), x1=x1)
    px = lambda x: 8 + x * s
    for y in (60, 100, 140):
        f.arrow(px(20), y, px(150), y, BLUE_D, 5)
    for sg in (-1, 1):
        y = 100 + sg * 134 * s
        if back:
            f.arrow(px(1130), y, px(900), y, PEACH_D, 5, dash="12 10")
        else:
            f.arrow(px(900), y, px(1130), y, BLUE_D, 5)
    for y in (70, 130):
        f.arrow(px(1230), y, px(1360), y, BLUE_D, 5)
    if back:
        f.lab(px(1015), 100, "?", 40, PEACH_T, "c", 600)
    return f.html()


def build():
    divider("d-why", 1, "Why it matters", "A bubble that fills a small channel is kept away from the walls only by a thin liquid film. How that liquid moves decides how well the wall is cooled.")

    cards = "".join(card(head_row(ic, tone, ttl) + f'<p class="t">{txt}</p>', "grow", i=i) for i, (ic, tone, ttl, txt) in enumerate([
        ("Cpu", "peach", "Cooling of electronics", "Boiling in microchannels removes a lot of heat from a very small area."),
        ("WaterEnergy", "blue", "Electrolysis", "Gas bubbles grow on the electrodes and cover the active surface."),
        ("TestTube01", "lav", "Microfluidics", "Bubbles and drops are the moving parts of lab-on-a-chip devices."),
    ]))
    slide("why-where", 1, "Bubbles in small channels", f'''<div class="row">{cards}</div>
<div class="grow"></div>
{side_view()}
<div class="grow"></div>
<p class="lead">Once a bubble fills the channel it can only grow longer. A thin liquid film is all that separates it from the wall.</p>''')

    slide("why-film", 1, "The thin liquid film", f'''<div class="row">
{card(film_panel(False) + '<h3>Wet wall</h3><p class="t">The film evaporates and carries the heat away. This is the main way a microchannel is cooled.</p>', "grow", "padding:26px;gap:14px", i=0)}
{card(film_panel(True) + '<h3>Dry wall</h3><p class="t">If the film is used up faster than it is refilled, the wall dries and overheats. This is called dryout.</p>', "grow", "padding:26px;gap:14px", i=1)}
</div>
<div class="grow"></div>
<p class="lead">How long the wall stays wet depends on how the liquid beside the bubble moves.</p>''')

    slide("why-question", 1, "The classical picture and the open question", f'''<div class="row">
{card('<p class="pill bg-blue c-blue">Classical picture</p>' + question_panel(False) + '<p class="t">The liquid beside the bubble is at rest on the wall, or moves forward with the flow.</p>', "grow", "padding:26px;gap:18px", i=0)}
{card('<p class="pill bg-peach c-peach">Open question</p>' + question_panel(True) + '<p class="t">Can it flow <span class="c-peach"><b>backward</b></span>, while the inlet flows forward and the bubble stays fixed at its root?</p>', "grow", "padding:26px;gap:18px", i=1)}
</div>
<div class="grow"></div>
<div class="row" style="gap:24px">
<div class="card tint bg-soft grow" style="padding:24px 30px;gap:6px"><p class="sm strong">Already known</p><p class="sm">Reverse flow when a whole bubble expands toward the inlet, and backflow before pinch-off of gas threads without boiling.</p></div>
<div class="card tint bg-peach grow" style="padding:24px 30px;gap:6px"><p class="sm strong">Not known</p><p class="sm c-ink">Whether the liquid beside a boiling bubble can reverse locally, and under what condition.</p></div>
</div>''')

    def box(ic, tone, ttl, txt, i):
        return card(chip(ic, tone) + f'<h3>{ttl}</h3><p class="t">{txt}</p>', "grow", "padding:36px", i=i)
    sign = lambda ch: f'<p class="num2 c-mute" style="align-self:center">{ch}</p>'
    slide("why-hidden", 1, "What the camera cannot see", f'''<p class="lead" style="width:1500px">A high-speed camera shows the shape of the bubble. The velocity, pressure and temperature of the liquid around it stay hidden.</p>
<div class="grow"></div>
<div class="row" style="gap:24px">
{box("Camera01", "blue", "Images", "The outline of the bubble, twelve times, every 0.5 ms.", 0)}
{sign("+")}
{box("Physics", "lav", "Laws of physics", "Mass, momentum and energy must be conserved at every instant.", 1)}
{sign("=")}
{box("View", "mint", "Hidden fields", "Velocity, pressure and temperature of the liquid, reconstructed.", 2)}
</div>
<div class="grow"></div>
<p class="t">This is an <span class="c-ink"><b>inverse problem</b></span>: we do not simulate some bubble from assumed conditions. We reconstruct the state of the bubble that was filmed.</p>''')

from lib import *


def build():
    def take(n, tone, ttl, txt, i):
        return card(f'<div class="row" style="gap:26px;align-items:flex-start"><p class="num2 c-{tone}" style="width:44px">{n}</p><div class="col grow" style="gap:6px"><h3>{ttl}</h3><p class="t" style="font-size:27px">{txt}</p></div></div>', "", "padding:18px 32px", i=i)
    takes = (take("1", "peach", "The liquid beside the head flows backward", "It follows from the outlines and mass conservation alone, and starts after 3.0 to 4.1 ms.", 0)
             + take("2", "gold", "Necking is the cause, not confinement", "The thinning body hands its vapor to the head. Necking explains 20.7 of the 23.5 mL/h that the bubble needs.", 1)
             + take("3", "blue", "The backflow is part of pinch-off", "It supplies the thinning body, and the inlet flow sets how much of the supply comes backward.", 2)
             + take("4", "mint", "The hidden fields can be reconstructed", "A neural network with mass conservation built in gives forces that rebuild the filmed shape, with an overlap of 0.92 to 0.97.", 3))
    slide("cl-conclusions", 6, "Conclusions", f'''<div class="col" style="gap:12px">{takes}</div>
<div class="grow"></div>
<p class="lead" style="font-size:34px">The criterion needs only the outlines and the inlet flow. It can be tested on any filmed bubble.</p>''')

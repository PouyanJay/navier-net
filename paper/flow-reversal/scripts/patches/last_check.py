"""Private test of the final wording of the proposed corrections, on the COPY in review_last/build/tex only."""
import sys
T = "./paper/flow-reversal/tex/"
E = []
def e(f, old, new): E.append((f, old, new))
e("sec5b_backflow.tex", "With the drained part taken out, which is how the loss of the reconstruction treats the forces, the rebuilt outlines overlap", "With the drained part taken out, the rebuilt outlines overlap")
e("sec4_method.tex", r"0.81 to 0.99 in frames 1 to 6 and 0.80, 0.62, 0.43 and 0.28 in frames 7 to 10", r"0.81 to 0.99 in frames 1 to 6 and 0.79, 0.62, 0.43 and 0.28 in frames 7 to 10")
e("sec4_method.tex", r"The training therefore worked with a larger $\Delta p_{\mathrm{turn}}$", r"From frame 2 on the training therefore worked with a larger $\Delta p_{\mathrm{turn}}$")
e("sec5a_fields.tex", r"and the source on the centreline is 360 to \SI[per-mode=power]{380}{\per\second} there in frame 1. Over the weakly heated floor downstream it is 43 to \SI[per-mode=power]{44}{\per\second} in every frame.",
  r"and the source on the centreline is 360 to \SI[per-mode=power]{380}{\per\second} there in frame 1, except in the first \SI{60}{\micro\metre} behind the cavity, where the bubble is narrow and the smoothing across the outline lowers it. Over the weakly heated floor downstream it is 42 to \SI[per-mode=power]{44}{\per\second} in every frame.")
e("sec5a_fields.tex", r"At $x=300$ to \SI{400}{\micro\metre} it passes half its wet value", r"On the centreline at $x=300$ to \SI{400}{\micro\metre} it passes half its wet value")
e("sec5a_fields.tex", r"Near the downstream end of the hot zone, which the bubble covered later, the film is younger and the source is still \SI[per-mode=power]{240}{\per\second} in frame 10.",
  r"Where the bubble arrived later the film is younger: towards the edges of the footprint the source is still 130 to \SI[per-mode=power]{190}{\per\second} in frame 10, and near the downstream end of the hot zone \SI[per-mode=power]{240}{\per\second}. The steps of the source in the hot zone are the footprints of the start-up frames, because the cover time is resolved to one frame interval (\cref{app:details}).")
e("sec5a_fields.tex", r"This is how the model accounts for the fall of the growth rate during the event (\cref{tab:kinematics}): the film over the hot zone is used up, and the growing footprint over the weakly heated floor compensates only a part of the loss.",
  r"This is how the model accounts for the fall of the growth rate during the event (\cref{tab:kinematics}). The film over the hot zone supplies \SI{3.7}{\milli\watt} in frame 1 and \SI{1.2}{\milli\watt} in frame 10. Of this loss, about \SI{0.9}{\milli\watt} comes from the footprint there, which narrows by a quarter as the body thins, and about \SI{1.6}{\milli\watt} from the film being used up (the wet share of that footprint falls from 0.99 to 0.43). The growing footprint over the weakly heated floor adds only \SI{0.8}{\milli\watt} (0.3 to \SI{1.1}{\milli\watt}).")
e("sec5a_fields.tex", r"The account is conditional on the film model and on the inferred heater zones.",
  r"The account is conditional on the film model, on the inferred heater zones and on the assumed start-up history: the film under the first start-up outline is deposited at $t=\SI{-5.0}{\milli\second}$ (\cref{tab:bcs}), so it has one age, and its fitted lifetime ends between frames 7 and 8. With a sharp end of that lifetime and the same thickness, the film would supply about 3.7 to \SI{4.0}{\milli\watt} up to frame 7 and \SI{2.4}{\milli\watt} in frame 8, so the gradual fall of the model's growth rate also rests on the smoothing.")
e("appendix.tex", r"The cover time $t_c$ is read from the masks of the start-up frames and of the segmented images (linear between frames), not from the time spline of the outline.",
  r"The cover time $t_c$ is read from the masks of the start-up frames and of the segmented images, not from the time spline of the outline. The masks are binary, so a point first covered between two frames is given the middle of that interval, and the points under the first start-up outline are given $t_c=\SI{-5.0}{\milli\second}$.")
e("sec5b_backflow.tex", r"already gives a pressure of this size. This was not tested. They would move the error between the momentum residual, the shear condition and the pressure jump.",
  r"already gives a pressure of this size. They would only move the error between the momentum residual, the shear condition and the pressure jump. This was not tested.")
e("sec5b_backflow.tex", r"the liquid pressure falls by 41 to \SI{48}{\pascal} in frames 2 to 6, depending on how the average over the section is taken",
  r"the liquid pressure falls by about 40 to \SI{50}{\pascal} in frames 2 to 6, depending on how the average over the section is taken")
e("sec5a_fields.tex", "\\begin{figure}[p]\n\\centering\n\\includegraphics[width=\\linewidth]{fig_fields_all}", "\\begin{figure}[p]\n\\centering\n\\captionsetup{width=0.94\\linewidth}\n\\includegraphics[width=0.96\\linewidth]{fig_fields_all}")
if "beta" in sys.argv:
    e("sec3_equations.tex", r"the speed correction lowers the required jump by up to \SI{2.4}{\pascal}.",
      r"the speed correction lowers the required jump by up to \SI{2.4}{\pascal}. The reconstruction reported here was still trained and evaluated with $\beta_r=2.35$, a value too large by the factor $3^{2/3}$, which has since been corrected in the code. With $\beta_r=1.13$ applied to the same fields, the required jump on the receding parts is higher by 0.7 to \SI{1.3}{\pascal} (root mean square, at most \SI{2.6}{\pascal}), the mismatch outside the root law is 2.0 to \SI{3.1}{\pascal} in frames 1 to 8 instead of 2.1 to \SI{3.3}{\pascal}, and the drained part of frame 10 is \SI{8.0}{\pascal} instead of \SI{8.3}{\pascal} (\cref{sec:forces}).")
    e("appendix.tex", r"$\beta_a=3.72$, $\beta_r=1.13$;", r"$\beta_a=3.72$, $\beta_r=2.35$ in this run (see \cref{sec:interface});")
bad = 0; texts = {}
for f, old, new in E:
    s = texts.setdefault(f, open(T + f).read()); n = s.count(old)
    if n != 1: bad += 1; print(f"MISS ({n} found) {f}: {old[:80]!r}"); continue
    texts[f] = s.replace(old, new)
if bad == 0:
    for f, s in texts.items(): open(T + f, "w").write(s)
    print("applied", len(E), "edits to", len(texts), "files (private copy)")

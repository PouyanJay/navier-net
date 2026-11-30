"""Apply the corrections of the final whole-document review to the tex sources."""
T = "./paper/flow-reversal/tex/"
E = []


def e(f, old, new, count=1):
    E.append((f, old, new, count))


# ---------------- main.tex
e("main.tex", r"\usepackage{pdflscape}", "\\usepackage{pdflscape}\n\\usepackage{afterpage}")
e("main.tex", r"range-units=single}", r"range-units=single,retain-explicit-plus=true}")

# ---------------- sec2
e("sec2_setup.tex", r"only upstream of $x=\SI{1625}{\micro\metre}$", r"only upstream of $x\approx\SI{1625}{\micro\metre}$ (the forecasts of \cref{sec:forecast} are scored upstream of \SI{1624}{\micro\metre})")
e("sec2_setup.tex", r"$\bar w=A/\ell=\bar\beta W$", r"$\bar w=A/\ell$ (the length-averaged blockage $\bar\beta=\bar w/W$ is used in \cref{sec:backflow})")

# ---------------- sec3
e("sec3_equations.tex", r"27 to \SI{35}{\micro\metre}", r"26 to \SI{34}{\micro\metre}")
e("sec3_equations.tex", r"190 to \SI{240}{\pascal}", r"190 to \SI{250}{\pascal}")
e("sec3_equations.tex", r"with $u_t$ the tangential velocity", r"with $\kpar$ the curvature of the outline in the plane of the image, $u_t$ the tangential velocity")
e("sec3_equations.tex", r"the computed pressure jump is therefore too low", r"the jump required by the rule is therefore too low")

# ---------------- sec4
e("sec4_method.tex", r"At the frame instants $\varsigma$ is 0.83 to 0.98 in frames 1 to 6 and 0.76, 0.59, 0.40 and 0.26 in frames 7 to 10, so the price is lowest where the drained part turns out to be largest.",
  r"With the estimate of \cref{tab:nose}, $\varsigma$ is 0.81 to 0.99 in frames 1 to 6 and 0.80, 0.62, 0.43 and 0.28 in frames 7 to 10, so the price is lowest where the drained part turns out to be largest. These values hold for a finely sampled outline. The estimate contains the growth rate of the bubble as a sum over the outline points, and on the 160 points per outline of the training this sum is too small by 2 to \SI{3}{\milli\litre\per\hour}. The training therefore worked with a larger $\Delta p_{\mathrm{turn}}$ (\SI{209}{\pascal} instead of \SI{146}{\pascal} at frame 10) and a smaller factor: 0.73 to 0.91 in frames 1 to 6 and 0.64, 0.48, 0.32 and 0.21 in frames 7 to 10, evaluated with the final inflow.")
e("fig_method.tex", r"law and drain", r"law and drained part")

# ---------------- sec5 intro
e("sec5_results.tex", r"follow its consequence for the pressure at the nose and for the force balance on the interface", r"follow the pressure that the same kinematics imply at the nose and the force balance on the interface")

# ---------------- sec5a
e("sec5a_fields.tex", r"Three unknowns were fitted together with the fields, and two of them ended at or near the limits imposed on them.", r"Four unknowns were fitted together with the fields, and three of them ended at or near the limits imposed on them.")
e("sec5a_fields.tex", r"The reason for this behaviour is the backflow, and it is discussed in \cref{sec:backflow}.", r"A possible reason for the late rise is the backflow. It is discussed in \cref{sec:backflow}.")
e("sec5a_fields.tex", r"close to its upper bound of \ang{39}.", r"close to its upper bound of \ang{39}, and the length of the root patch is at its upper bound, the root-cap radius of the auxiliary shape (\cref{app:details}).")
e("sec5a_fields.tex", r"\Cref{fig:fields} shows, for all ten frames, the camera image with the traced outline and the three reconstructed fields in the liquid.",
  r"\Cref{fig:fields} shows, for all ten frames, the three reconstructed fields in the liquid and the vapour source under the bubble. The camera images of the same frames are in \cref{fig:frames}.")
e("sec5a_fields.tex", "\\begin{landscape}\n\\begin{figure}[p]", "\\afterpage{%\n\\begin{landscape}\n\\begin{figure}[p]")
e("sec5a_fields.tex", "\\end{figure}\n\\end{landscape}", "\\end{figure}\n\\end{landscape}\n}")
e("sec5a_fields.tex", r"\caption{The reconstruction in all ten frames. Column 1: camera image and traced outline (orange). Column 2: liquid pressure relative to the vapour pressure. Column 3: axial liquid velocity $u$ (colour; blue is backward; the scale is clipped at \SI{-300}{\milli\metre\per\second}) with instantaneous streamlines in the laboratory frame. Column 4: depth-averaged superheat of the liquid. The vapour region is left white. The colour scales are common to all frames. Flow is from left to right, and each panel shows the full field of view between the side walls. In frame 1 a separate vapour body, which is not part of the model, occupies the last \SI{100}{\micro\metre} of the view.}",
  r"\caption{The reconstruction in all ten frames. Column 1: liquid pressure relative to the vapour pressure. Column 2: axial liquid velocity $u$ (colour; blue is backward; the scale is clipped at \SI{-300}{\milli\metre\per\second}) with instantaneous streamlines in the laboratory frame (traced from a fixed set of seed points, so they are not exact mirror images although the field is symmetric). Column 3: depth-averaged superheat of the liquid. Column 4: vapour source $S$ of \cref{eq:source} as it is used in the computation, where it is smoothed across the outline (the dashed lines bound the hot zone of the floor). In columns 1 to 3 the vapour region is left white. The black curve is the traced outline. The colour scales are common to all frames. Flow is from left to right, and each panel shows the full field of view between the side walls. The camera images of the same frames are shown in \cref{fig:frames}. In frame 1 a separate vapour body, which is not part of the model, occupies the last \SI{150}{\micro\metre} of the view.}")
e("sec5a_fields.tex", r"attaches to the backflow.", r"attaches to the liquid that the head overtakes.")
e("sec5a_fields.tex", r"$-19$ & $-19$ & 0.37", r"$-19$ & $-18$ & 0.37")
e("sec5a_fields.tex", r"equal to the value required by the motion of the outline within 0.2\%", r"equal to the value required by the motion of the outline within \SI{0.5}{\milli\metre\per\second}")
e("sec5a_fields.tex", r"of a jump of 100 to \SI{190}{\pascal} &", r"of a jump of 100 to \SI{190}{\pascal}; 2 to \SI{3}{\pascal} in frames 1 to 8 with the root law taken out &")
e("sec5a_fields.tex", r"of the mean gap speed (0.2\%) in every frame.", r"of the mean gap speed in every frame (0.2\% at frame 10, 1.3\% at frame 8, where the speed is small).")
e("sec5a_fields.tex", r"Panel (c) shows that from frame 8 on", r"Panel (c) and \cref{tab:budget} show that from frame 8 on")
e("sec5a_fields.tex", r"by at most \SI{0.014}{\kelvin}.", r"by at most \SI{0.014}{\kelvin} (\SI{0.012}{\kelvin} on the coarser grid of the acceptance test, \cref{tab:audit}).")
e("sec5a_fields.tex", r"in frame 8) and within 17\%", r"in frame 8, \cref{tab:heat}) and within 17\%")
e("sec5a_fields.tex", r"the third-dimension split was switched on", r"the split of \cref{eq:split} was switched on")
e("sec5a_fields.tex", r"The pressure on the edge of the bubble away from the root is consistent with the measured shape within 6 to \SI{8}{\pascal} up to frame 9.",
  r"Outside the root cap the pressure on the edge of the bubble is consistent with the measured shape within 6 to \SI{8}{\pascal} up to frame 9, and within 2 to \SI{3}{\pascal} up to frame 8 once the root law is taken out (\cref{sec:forces}).")
# new paragraph on the vapour source, placed before the table of selected values
e("sec5a_fields.tex", "\n\\begin{table}[!htbp]\n\\centering\n\\caption{Selected values of the reconstructed fields.",
  "\n\\paragraph{Vapour source.} The fourth column of \\cref{fig:fields} shows where the model produces the vapour that makes the bubble grow. Nearly all of it comes from the film under the bubble (\\cref{tab:heat}), so the source follows the footprint of the bubble and the heater zones. Over the hot zone a wet floor gives $S=\\SI{380}{\\per\\second}$ by the first term of \\cref{eq:source}, and the source on the centreline is 360 to \\SI{380}{\\per\\second} there in frame 1. Over the weakly heated floor downstream it is \\SI{44}{\\per\\second} in every frame. From about frame 5 on the source over the hot zone decreases. At $x=300$ to \\SI{400}{\\micro\\metre} it passes half its wet value between frames 7 and 8, which is \\SI{8.2}{\\milli\\second} after the start of the computation and thus the lifetime of the film of \\cref{eq:filmlife}, and it is 65 to \\SI{85}{\\per\\second} at $x=300$ to \\SI{500}{\\micro\\metre} in frame 10. (The decrease is gradual because the end of the film's life is smoothed in the computation.) Near the downstream end of the hot zone, which the bubble covered later, the film is younger and the source is still \\SI{240}{\\per\\second} in frame 10. This is how the model accounts for the fall of the growth rate during the event (\\cref{tab:kinematics}): the film over the hot zone is used up, and the growing footprint over the weakly heated floor compensates only a part of the loss. The account is conditional on the film model and on the inferred heater zones. Neither the film nor its dry-out was imaged.\n\n\\begin{table}[!htbp]\n\\centering\n\\caption{Selected values of the reconstructed fields.")

# ---------------- sec5b
e("sec5b_backflow.tex", r"but next to the bubble edge it has begun to move backward.", r"but next to the bubble edge the field already shows backward velocities, in the layer that is not reliable (\cref{sec:verification}).")
e("sec5b_backflow.tex", r"11.5, 13.9, 16.6", r"11.5, 13.8, 16.6")
e("sec5b_backflow.tex", r"to within \SI{0.4}{\milli\litre\per\hour}", r"to within \SI{0.5}{\milli\litre\per\hour}")
e("sec5b_backflow.tex", r"lowers it by about 1\%", r"lowers it by about 2\%")
e("sec5b_backflow.tex", r"from frame 3 on ($\Un>\Ua$)", r"from frame 3 on ($\Un>\Ua$ at \SI{15}{\milli\litre\per\hour})")
e("sec5b_backflow.tex", r"\left[(1-\beta)^{-2}-1\right],\qquad(1-\beta)^{-2}-1\approx19. \label{eq:turn}", r"\left[(1-\beta)^{-2}-1\right]. \label{eq:turn}")
e("sec5b_backflow.tex", r"It is at most \SI{14}{\pascal} in frames 1 to 6 and then rises steeply", r"The factor $(1-\beta)^{-2}-1$ is about 19. The estimate is at most \SI{13}{\pascal} in frames 1 to 6 and then rises steeply")
e("sec5b_backflow.tex", r"$-48$ & $53$ & 101", r"$-47$ & $+53$ & 101")
e("sec5b_backflow.tex", r"the liquid pressure falls by 44 to \SI{48}{\pascal} in frames 2 to 6, as the rule requires.",
  r"the liquid pressure falls by 41 to \SI{48}{\pascal} in frames 2 to 6, depending on how the average over the section is taken (47 to \SI{53}{\pascal} on the edge itself, \cref{tab:nose}), close to what the rule requires.")
e("sec5b_backflow.tex", r"More training or different weights cannot remove a conflict of this kind. They can only move the error",
  r"More training or different weights are not expected to remove a conflict of this kind, because the estimate of \cref{eq:turn}, which uses the kinematics alone, already gives a pressure of this size. This was not tested. They would move the error")
e("sec5b_backflow.tex", r"it is the same in every frame to within a few pascal.", r"it is the same in frames 1 to 9 to within a few pascal (in frame 10 it is up to \SI{20}{\pascal} lower just outside the cap).")
e("sec5b_backflow.tex", r"(180 to \SI{240}{\pascal})", r"(190 to \SI{250}{\pascal})")
e("sec5b_backflow.tex", r"while the body stays within $\pm\SI{5}{\pascal}$", r"while along the body it stays between $-13$ and \SI{+6}{\pascal}")
e("sec5b_backflow.tex", r"7 & 45.8 &", r"7 & 45.7 &")
e("sec5b_backflow.tex", r"and it stays below \SI{0.7}{\pascal} in frames 1 to 7", r"and it is at most \SI{0.7}{\pascal} in frames 1 to 7")
e("sec5b_backflow.tex", r"and does not improve the frames before it.", r"and does not improve the frames before it consistently: frame 7 is better with the band (0.95 against 0.89), frames 8 and 9 are worse.")
e("sec5b_backflow.tex", r"(the kept and the drained part do not add up to the total, because root mean squares do not add).",
  r"(the kept and the drained part do not add up to the total, because root mean squares do not add; the drained part is taken over the whole edge, and with the root cap excluded it is 8.4, 1.0 and \SI{0.5}{\pascal} in frames 10, 9 and 8).")
e("sec5b_backflow.tex", "Three results stand out.\n",
  "With the drained part taken out, which is how the loss of the reconstruction treats the forces, the rebuilt outlines overlap the measured bubble by 0.92 to 0.97 in all ten frames (orange in \\cref{fig:rebuild}). Since the drained part is defined to achieve this, the informative quantities are how much has to be drained, and where. Three results stand out.\n")

# ---------------- sec5c
e("sec5c_forecast.tex", r"overlaps it by 0.97", r"overlaps it by 0.965")
e("sec5c_forecast.tex", r"(lowest value 0.90)", r"(lowest value 0.905)")
e("sec5c_forecast.tex", r"mean overlaps of 0.98, 0.97 and 0.95", r"mean overlaps of 0.985, 0.965 and 0.946")
e("sec5c_forecast.tex", r"a model of that drainage", r"a model of that transfer")

# ---------------- front and back matter
e("abstract.tex", r"by 0.92 to 0.97 in all ten frames.", r"by 0.92 to 0.97 in all ten frames, as it must by the definition of the drained part.")
e("sec1_problem.tex", r"by 0.92 to 0.97 in all ten frames.", r"by 0.92 to 0.97 in all ten frames, as it must by the definition of the drained part.")
e("sec6_conclusion.tex", r"at most \SI{14}{\pascal} in the first six frames", r"at most \SI{13}{\pascal} in the first six frames")

# ---------------- bibliography style
e("refs.bib", r"author = {{Habibi Matin}, Meisam and {Fazeli}, Abdolreza and {Moghaddam}, Saeed},", r"author = {{Habibi Matin}, M. and Fazeli, A. and Moghaddam, S.},")
e("refs.bib", r"journal = {Lab on a Chip},", r"journal = {Lab Chip},")
e("refs.bib", r"author = {{Habibi Matin}, Meisam and {Moghaddam}, Saeed},", r"author = {{Habibi Matin}, M. and Moghaddam, S.},", 2)
e("refs.bib", r"author = {{Habibi Matin}, Meisam and {Kriz}, Adam and {Moghaddam}, Saeed},", r"author = {{Habibi Matin}, M. and Kriz, A. and Moghaddam, S.},")
e("refs.bib", r"journal = {International Journal of Heat and Mass Transfer},", r"journal = {Int. J. Heat Mass Transfer},", 3)
e("refs.bib", r"journal = {Applied Thermal Engineering},", r"journal = {Appl. Therm. Eng.},")

bad = 0
texts = {}
for f, old, new, count in E:
    s = texts.setdefault(f, open(T + f).read())
    n = s.count(old)
    if n != count:
        bad += 1; print(f"MISS ({n} found) {f}: {old[:90]!r}")
        continue
    texts[f] = s.replace(old, new)
if bad == 0:
    for f, s in texts.items(): open(T + f, "w").write(s)
    print("applied", len(E), "edits to", len(texts), "files")

"""Build the Supplementary Information sources of the article from the sections of the full report (../tex).

The text of the report is reused as it is. Only the structure changes: sections become subsections of the
supplementary notes, citations go to the supplementary reference list, and "report" wording is adapted.
Run from this directory: python3 make_si.py
"""
import re
from pathlib import Path

SRC = Path("../tex")


def read(name):
    return (SRC / name).read_text()


def cites(text):
    def repl(m):
        return "\\citeS{" + ",".join("si:" + k.strip() for k in m.group(1).split(",")) + "}"
    return re.sub(r"\\cite\{([^}]*)\}", repl, text)


def swap(text, old, new, count=1):
    assert text.count(old) == count, (old, text.count(old))
    return text.replace(old, new)


def drop_first_line(text, startswith):
    lines = text.split("\n")
    i = next(n for n, line in enumerate(lines) if line.startswith(startswith))
    return "\n".join(lines[:i] + lines[i + 1:])


def write(name, text):
    text = cites(text)
    assert "\\cite{" not in text
    Path(name).write_text(text.strip() + "\n")
    print(name, len(text.split()), "words")


# ---- S1 extended problem statement (sec1 without the list of findings and the outline of the report)
t = read("sec1_problem.tex")
t = t[t.index("\\subsection{Background}"):t.index("\\subsection{Main findings}")]
t = swap(t, "\\subsection{The problem solved in this report}", "\\subsection{The problem solved}")
t = swap(t, "This report addresses the inverse problem.", "This work addresses the inverse problem.")
write("si_problem.tex", t)

# ---- S2 experiment, outline, motion, domain
t = read("sec2_setup.tex")
t = t[t.index("This section describes"):]
t = swap(t, "This section describes", "This note describes")
t = swap(t, "All lengths, speeds and volumes of this report scale", "All lengths, speeds and volumes of this work scale")
t = swap(t, "growth event analysed in this report", "growth event analysed in this work")
t = swap(t, "Five observations organise the rest of the report.", "Five observations organise the rest of the analysis.")
write("si_setup.tex", t)

# ---- S3 governing equations
t = read("sec3_equations.tex")
t = t[t.index("This section starts"):]
t = swap(t, "This section starts", "This note starts")
t = swap(t, "The temperature field of this report must be read", "The temperature field of this work must be read")
t = swap(t, "\\emph{third-dimension share} in this report because", "\\emph{third-dimension share} in this work because")
t = swap(t, "It holds for any flow field and contains no model of the momentum,",
         "It holds for any flow field and for any inflow $\\Qin(t)$, constant or not, and it contains no model of the momentum,")
t = swap(t, "Whatever the bubble does, the inlet carries $\\Qin(t)$, so all liquid displaced by the growth of the bubble leaves through the outlet.",
         "Whatever the bubble does, the inlet carries $\\Qin(t)$, so all liquid displaced by the growth of the bubble leaves through the outlet. "
         "The backflow analysis of \\cref{sec:backflow} and the control-volume model of \\cref{si:cvmodel} compare the transfer rate with this inflow at the same instant, "
         "so they hold for the inflow as it changes in time.")
write("si_equations.tex", t)

# ---- S4 method, with the settings and the implementation details of the former appendices
app = re.split(r"(?=\\section\{)", read("appendix.tex"))
app = {re.search(r"\\label\{(app:\w+)\}", a).group(1): a for a in app if "\\label{app:" in a}
t = read("sec4_method.tex")
t = t[t.index("\\subsection{The inverse problem and the idea of the method}"):]
t = swap(t, "No result of this report is read from", "No result of this work is read from")
t = swap(t, "Three kinds are used in \\cref{sec:results},", "Three kinds are used in \\crefrange{si:fields}{sec:forecast},")
t = swap(t, "but not to follow it are collected in \\cref{app:details}", "but not to follow it are collected in \\cref{app:repro,app:details}")
repro = app["app:repro"].replace("\\section{", "\\subsection{")
repro = swap(repro, "The reconstruction of this report is the run", "The reconstruction of this work is the run")
details = app["app:details"].replace("\\section{", "\\subsection{")
details = swap(details, "This appendix collects", "This subsection collects")
write("si_method.tex", t + "\n\n" + repro + "\n\n" + details)

# ---- S5 fields and verification, with the acceptance tests and two of the additional tables
tables = app["app:tables"]
blocks = re.findall(r"\\begin\{table\}.*?\\end\{table\}", tables, re.S)
budget, heat, rootlaw = blocks
audit = app["app:audit"].replace("\\section{", "\\subsection{")
t = read("sec5a_fields.tex")
extra = ("\\subsection{Additional tables: momentum budget and heat balance}\n\\label{app:tables}\n\n"
         "\\Cref{tab:budget} gives the values behind panels (c) and (d) of \\cref{fig:residuals}, and \\cref{tab:heat} "
         "the heat balance discussed in \\cref{sec:fields,sec:verification}.\n\n" + budget + "\n\n" + heat)
write("si_fields.tex", t + "\n\n" + audit + "\n\n" + extra)

# ---- S6 backflow and S7 nose pressure and force balance
t = read("sec5b_backflow.tex")
cut = t.index("\\subsection{From the flow past the head to pressure}")
back = drop_first_line(t[:cut], "\\subsection{Backflow of liquid beside the head}")
back = drop_first_line(back, "\\label{sec:backflow}")
back = swap(back, "the liquid is incompressible, the inflow at $x=0$ is $\\Qin$,",
            "the liquid is incompressible, the inflow at $x=0$ is $\\Qin(t)$, taken at the same instant and free to change in time,")
back = swap(back, "In frame 10 it accounts for more than three quarters of $Q_c$.",
            "In frame 10 it accounts for more than three quarters of $Q_c$. "
            "The control-volume model of \\cref{si:cvmodel} splits the same quantity into taper, necking and head widening, "
            "and there the necking term alone is under half of $Q_c$ in frame 10 (\\SI{11.1}{\\milli\\litre\\per\\hour}). "
            "The two splits do not contradict each other. Necking also moves the shoulder forward faster and so raises the taper term, "
            "and \\cref{eq:cv:split} makes this exact: the necking, head-widening and root terms enter the transfer rate with the factor $1+\\Pi$, "
            "the counterpart of $\\beta/\\bar\\beta$ here. In frame 10 the change of shape supplies \\SI{18.0}{\\milli\\litre\\per\\hour} "
            "in the control-volume split too. This match is partly fortuitous, because the estimate of \\cref{eq:rigidhead} "
            "falls about \\SI{0.5}{\\milli\\litre\\per\\hour} short of $Q_c$ in that frame (\\cref{si:cv:evaluation}).")
write("si_backflow.tex", back)
forces = t[cut:]
forces = swap(forces, "The model of this report keeps the inflow", "The model of this work keeps the inflow")
forces = swap(forces, "This section examines the balance", "This subsection examines the balance")
forces = swap(forces, "The root law fitted to it (\\cref{tab:rootlaw})", "The root law fitted to it (\\cref{tab:rootlaw} at the end of this note)")
write("si_forces.tex", forces + "\n\n" + rootlaw)

# ---- S8 forecast
t = read("sec5c_forecast.tex")
t = drop_first_line(t, "\\subsection{Forecasting the outline from its history}")
t = drop_first_line(t, "\\label{sec:forecast}")
write("si_forecast.tex", t)

# ---- S9 full statement of the findings, discussion, limitations, outlook
t = read("sec6_conclusion.tex")
t = t[t.index("\\subsection{Main findings}"):]
t = swap(t, "\\subsection{Main findings}", "\\subsection{Full statement of the findings}\n\\label{si:findings}")
t = swap(t, "\\subsection{Discussion}", "\\subsection{Extended discussion, limitations and outlook}\n\\label{si:discussion}")
write("si_discussion.tex", t)

# ---- S10 nomenclature
t = read("nomenclature.tex")
t = t[t.index("\\noindent The unit given"):]
t = swap(t, "is quoted in the report.", "is quoted in the article and in this Supplementary Information.")
write("si_nomenclature.tex", t)

# ---- supplementary reference list: the same entries under keys of their own
bib = re.sub(r"^(@\w+\{)", r"\1si:", read("refs.bib"), flags=re.M)
Path("refs_si.bib").write_text(bib)
print("refs_si.bib", bib.count("@"), "entries")

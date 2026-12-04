"""Reading of the LaTeX sources of the report into a simple document model.

The parser covers the subset of LaTeX that the report uses. Anything it does
not know raises an error, so that nothing is dropped silently.
"""
from __future__ import annotations

import re
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

NBSP = "\u00a0"
NNBSP = "\u202f"  # narrow no-break space, between a number and its unit
MINUS = "\u2212"


# --------------------------------------------------------------------------
# low-level helpers
# --------------------------------------------------------------------------
def strip_comments(s: str) -> str:
    return re.sub(r"(?<!\\)%[^\n]*\n[ \t]*", "", s)


def read_group(s: str, i: int) -> tuple[str, int]:
    """s[i] must be '{'. Returns (content, index after the closing brace)."""
    assert s[i] == "{", (s[max(0, i - 40):i + 40],)
    depth = 0
    j = i
    while j < len(s):
        c = s[j]
        if c == "\\":
            j += 2
            continue
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return s[i + 1:j], j + 1
        j += 1
    raise ValueError("unbalanced braces near: " + s[i:i + 80])


def read_opt(s: str, i: int) -> tuple[str | None, int]:
    if i < len(s) and s[i] == "[":
        j = s.index("]", i)
        return s[i + 1:j], j + 1
    return None, i


def skip_ws(s: str, i: int) -> int:
    while i < len(s) and s[i] in " \t\n":
        i += 1
    return i


def find_env_end(s: str, i: int, env: str) -> int:
    """Index of the \\end{env} matching a \\begin{env} whose body starts at i."""
    depth = 1
    pat = re.compile(r"\\(begin|end)\{" + re.escape(env) + r"\}")
    for m in pat.finditer(s, i):
        depth += 1 if m.group(1) == "begin" else -1
        if depth == 0:
            return m.start()
    raise ValueError("no end for environment " + env)


def split_top(s: str, sep: str) -> list[str]:
    """Split at separator (a string) outside braces, math and environments."""
    out, depth, env, i, start, in_math = [], 0, 0, 0, 0, False
    n = len(sep)
    while i < len(s):
        c = s[i]
        if c == "\\":
            if s.startswith("\\begin{", i):
                env += 1
            elif s.startswith("\\end{", i):
                env -= 1
            if depth == 0 and env == 0 and s.startswith(sep, i) and sep.startswith("\\"):
                out.append(s[start:i])
                i += n
                start = i
                continue
            i += 2
            continue
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
        elif c == "$" and sep != "\\\\":
            in_math = not in_math
        elif depth == 0 and env == 0 and not in_math and s.startswith(sep, i):
            out.append(s[start:i])
            i += n
            start = i
            continue
        i += 1
    out.append(s[start:])
    return out


# --------------------------------------------------------------------------
# siunitx
# --------------------------------------------------------------------------
UNIT_SYMBOL = {
    "metre": "m", "second": "s", "pascal": "Pa", "litre": "L", "hour": "h",
    "kelvin": "K", "watt": "W", "kilogram": "kg", "celsius": "\u00b0C",
    "newton": "N", "joule": "J", "volt": "V",
}
UNIT_PREFIX = {"micro": "\u00b5", "milli": "m", "centi": "c", "nano": "n", "kilo": "k"}


def parse_unit(u: str) -> tuple[list[tuple[str, int]], list[tuple[str, int]]]:
    """Returns (numerator, denominator), each a list of (symbol, power)."""
    num: list[tuple[str, int]] = []
    den: list[tuple[str, int]] = []
    toks = re.findall(r"\\([a-zA-Z]+)|([A-Za-z]+)", u)
    per = False
    prefix = ""
    prepower = 1
    target: list[tuple[str, int]] | None = None
    for cmd, lit in toks:
        if lit:
            num.append((lit, 1))
            target = num
            continue
        if cmd == "per":
            per = True
        elif cmd in UNIT_PREFIX:
            prefix = UNIT_PREFIX[cmd]
        elif cmd == "cubic":
            prepower = 3
        elif cmd == "square":
            prepower = 2
        elif cmd in ("squared", "cubed"):
            assert target, u
            sym, _ = target[-1]
            target[-1] = (sym, 2 if cmd == "squared" else 3)
        elif cmd in UNIT_SYMBOL:
            target = den if per else num
            target.append((prefix + UNIT_SYMBOL[cmd], prepower))
            prefix, prepower, per = "", 1, False
        else:
            raise ValueError("unknown unit macro \\" + cmd + " in " + u)
    return num, den


def unit_pieces(u: str, per_mode: str = "symbol") -> list[tuple[str, str]]:
    """Unit as a list of ('t', text) and ('s', superscript) pieces.

    Reproduces siunitx with per-mode=symbol (default of the report) and
    per-mode=power. Units in a product are separated by a narrow space.
    """
    num, den = parse_unit(u)
    out: list[tuple[str, str]] = []

    def prod(items, sign=1):
        for k, (sym, p) in enumerate(items):
            if k:
                out.append(("t", NNBSP))
            out.append(("t", sym))
            if p * sign != 1:
                out.append(("s", str(p * sign).replace("-", MINUS)))

    if per_mode == "power" or not den:
        prod(num)
        if den:
            if num:
                out.append(("t", NNBSP))
            prod(den, -1)
        return out
    if num:
        prod(num)
    else:
        out.append(("t", "1"))
    out.append(("t", "/"))
    if len(den) > 1:
        out.append(("t", "("))
        prod(den)
        out.append(("t", ")"))
    else:
        prod(den)
    return out


def number_pieces(n: str) -> list[tuple[str, str]]:
    n = n.strip()
    m = re.fullmatch(r"([-+]?)(\d+(?:\.\d+)?)(?:e([-+]?\d+))?", n)
    if not m:
        raise ValueError("number not understood: " + n)
    sign, mant, exp = m.groups()
    assert len(mant.split(".")[0]) < 5, "digit grouping not implemented: " + n
    out = [("t", sign.replace("-", MINUS) + mant)]
    if exp is not None:
        out.append(("t", NNBSP + "\u00d7" + NNBSP + "10"))
        out.append(("s", str(int(exp)).replace("-", MINUS)))
    return out


def si_pieces(kind: str, opt: str | None, a: str, b: str | None) -> list[tuple[str, str]]:
    per_mode = "symbol"
    if opt:
        m = re.fullmatch(r"\s*per-mode\s*=\s*(\w+)\s*", opt)
        assert m, "siunitx option not understood: " + opt
        per_mode = m.group(1)
    if kind == "SI":
        return number_pieces(a) + [("t", NNBSP)] + unit_pieces(b, per_mode)
    if kind == "si":
        return unit_pieces(a, per_mode)
    if kind == "ang":
        return number_pieces(a) + [("t", "\u00b0")]
    if kind == "num":
        return number_pieces(a)
    raise ValueError(kind)


def pieces_to_math(pieces: list[tuple[str, str]]) -> str:
    """LaTeX math for siunitx output inside a formula."""
    out = ""
    for kind, txt in pieces:
        if kind == "s":
            out += "^{" + txt.replace(MINUS, "-") + "}"
            continue
        for part in re.split("(" + NNBSP + ")", txt):
            if not part:
                continue
            if part == NNBSP:
                out += "\\,"
            elif re.fullmatch(r"[-+" + MINUS + r"]?[\d.]+", part):
                out += part.replace(MINUS, "-")
            elif part == "\u00d7":
                out += "\\times "
            else:
                out += "\\text{" + part + "}"
    return out


SI_RE = re.compile(r"\\(SI|si|ang|num)(?![a-zA-Z])")


def read_si(s: str, i: int) -> tuple[list[tuple[str, str]], int, str]:
    """Reads a siunitx command that starts at s[i]. Returns (pieces, end, source)."""
    m = SI_RE.match(s, i)
    kind = m.group(1)
    j = m.end()
    opt, j = read_opt(s, j)
    a, j = read_group(s, j)
    b = None
    if kind == "SI":
        b, j = read_group(s, j)
    return si_pieces(kind, opt, a, b), j, s[i:j]


def expand_si_in_math(tex: str) -> str:
    out, i = "", 0
    while True:
        m = SI_RE.search(tex, i)
        if not m:
            return out + tex[i:]
        pieces, j, _ = read_si(tex, m.start())
        out += tex[i:m.start()] + pieces_to_math(pieces)
        i = j


# --------------------------------------------------------------------------
# document model
# --------------------------------------------------------------------------
@dataclass
class Run:
    text: str
    b: bool = False
    i: bool = False
    tt: bool = False
    sup: bool = False
    small: bool = False


@dataclass
class Math:
    tex: str


@dataclass
class Heading:
    level: int           # 1 section, 2 subsection
    number: str          # '' when unnumbered
    title: list
    in_toc: bool = True


@dataclass
class Para:
    inlines: list
    indent: bool = True
    runin: list | None = None      # bold run-in heading (\paragraph)
    cont: bool = False             # continues a paragraph after a display
    small: bool = False


@dataclass
class Equation:
    rows: list                     # [(cells [tex], number)]


@dataclass
class ListBlock:
    ordered: bool
    items: list                    # each a list of blocks


@dataclass
class Figure:
    image: str                     # file stem
    tikz: bool
    width: float | None            # fraction of the text width, None: natural
    caption: list
    number: str
    landscape: bool = False
    cap_frac: float | None = None  # caption width as a fraction of the line width, if set in the figure


@dataclass
class Cell:
    inlines: list
    span: int = 1
    align: str | None = None


@dataclass
class Row:
    cells: list
    rule_above: str | None = None      # 'top', 'mid'
    cmid_below: list = field(default_factory=list)
    space_above: bool = False
    keep_next: bool = False
    header: bool = False


@dataclass
class Table:
    cols: list                     # [(align, width fraction or None)]
    rows: list
    caption: list | None
    number: str
    size: str = "small"
    tabcolsep: float = 6.0
    note: list | None = None
    long: bool = False
    pad_left: bool = False
    pad_right: bool = False


@dataclass
class PageBreak:
    pass


@dataclass
class Abstract:
    paras: list


@dataclass
class Simple:
    kind: str                      # 'title', 'toc', 'bibliography'


# --------------------------------------------------------------------------
# reference resolution (labels, citations, numbers)
# --------------------------------------------------------------------------
class Refs:
    """Numbers and reference texts, taken from LaTeX itself.

    Section, equation, figure and table numbers come from main.aux and
    main.toc. The wording of every \\cref, \\Cref and \\cite is produced by
    LaTeX in a probe document that loads the report's preamble and main.aux.
    """

    def __init__(self, tex_dir: Path, work: Path, source: str, log):
        self.tex_dir, self.work, self.log = tex_dir, work, log
        self.labels: dict[str, tuple[str, str]] = {}
        aux = (tex_dir / "main.aux").read_text()
        for m in re.finditer(r"\\newlabel\{([^}]*)\}\{", aux):
            key = m.group(1)
            grp, _ = read_group(aux, m.end() - 1)
            first, _ = read_group(grp, 0)
            if key.endswith("@cref"):
                mm = re.match(r"\[(\w+)\]", first)
                self.labels.setdefault(key[:-5], ("", ""))
                self.labels[key[:-5]] = (self.labels[key[:-5]][0], mm.group(1) if mm else "")
            else:
                self.labels[key] = (first, self.labels.get(key, ("", ""))[1])
        self.bibnum = {m.group(1): int(m.group(2)) for m in
                       re.finditer(r"\\bibcite\{([^}]*)\}\{\{(\d+)\}", aux)}
        self.toc = []
        for m in re.finditer(r"\\contentsline \{(section|subsection)\}\{(.*)\}\{(\d+)\}\{[^}]*\}%",
                             (tex_dir / "main.toc").read_text()):
            body = m.group(2)
            mm = re.match(r"\\numberline \{([^}]*)\}(.*)", body)
            num, title = (mm.group(1), mm.group(2)) if mm else ("", body)
            self.toc.append((1 if m.group(1) == "section" else 2, num, title, int(m.group(3))))
        self._probe(source)

    def _probe(self, source: str) -> None:
        cmds = sorted(set(re.findall(r"\\[cC]ref\{[^}]*\}|\\cite\{[^}]*\}", source)))
        si = sorted(set(m.group(0) for m in re.finditer(
            r"\\SI(\[[^\]]*\])?\{[^}]*\}\{[^}]*\}|\\si(\[[^\]]*\])?\{[^}]*\}|\\ang\{[^}]*\}", source)))
        main = (self.tex_dir / "main.tex").read_text()
        pre = main[:main.index("\\title{")]
        pre = pre.replace("\\usepackage[margin=1in]{geometry}",
                          "\\usepackage[paperwidth=60in,paperheight=220in,margin=1in]{geometry}")
        pre = re.sub(r"\\usepackage\{tikz\}|\\usetikzlibrary\{[^}]*\}", "", pre)
        lines = [pre, "\\begin{document}\\raggedright\\parindent0pt\\parskip0pt\\pagestyle{empty}"]
        allc = cmds + si
        for k, c in enumerate(allc):
            lines.append("K%04d@ %s @END\\par" % (k, c))
        lines.append("\\end{document}")
        d = self.work / "probe"
        d.mkdir(parents=True, exist_ok=True)
        (d / "probe.tex").write_text("\n".join(lines))
        (d / "probe.aux").write_text((self.tex_dir / "main.aux").read_text())
        r = subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "probe.tex"],
                           cwd=d, capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError("probe compilation failed:\n" + r.stdout[-3000:])
        txt = subprocess.run(["pdftotext", "-layout", "probe.pdf", "-"], cwd=d,
                             capture_output=True, text=True).stdout
        got = {int(m.group(1)): " ".join(m.group(2).split())
               for m in re.finditer(r"K(\d{4})@ (.*?) @END", txt, re.S)}
        if len(got) != len(allc):
            raise RuntimeError("probe returned %d of %d entries" % (len(got), len(allc)))
        self.text = {c: got[k] for k, c in enumerate(allc)}
        bad = [c for c in cmds if "?" in self.text[c]]
        if bad:
            raise RuntimeError("unresolved references: " + ", ".join(bad))
        # the siunitx expansion of this module is checked against LaTeX's
        def squash(t):
            t = t.replace("\u03bc", "\u00b5").replace("\u25e6", "\u00b0").replace("\u2218", "\u00b0")
            return re.sub(r"\s", "", t.replace(NNBSP, ""))
        nbad = 0
        for c in si:
            pieces, _, _ = read_si(c, 0)
            mine = "".join(t for _, t in pieces)
            if squash(mine) != squash(self.text[c]):
                nbad += 1
                self.log("siunitx mismatch: %s -> mine %r, LaTeX %r" % (c, mine, self.text[c]))
        self.log("probe: %d reference commands resolved, %d siunitx forms checked, %d mismatches"
                 % (len(cmds), len(si), nbad))
        if nbad:
            raise RuntimeError("siunitx expansion differs from LaTeX")

    def ref_text(self, cmd: str) -> str:
        """Text of a \\cref or \\cite command, with no-break spaces as in LaTeX."""
        t = self.text[cmd]
        if cmd.startswith("\\cite"):
            return t
        # cleveref ties the name to the number and 'and'/'to' to what follows
        t = re.sub(r" (?=\(|\d|[A-D](?![a-z]))", NBSP, t)
        return t


# --------------------------------------------------------------------------
# inline parsing
# --------------------------------------------------------------------------
ACCENTS = {"'e": "\u00e9", "'E": "\u00c9", '"u': "\u00fc", '"o': "\u00f6", "`e": "\u00e8"}
SIMPLE_NUMBER = re.compile(r"\s*([-+]?)(\d+(?:\.\d+)?)\s*")


class Inline:
    def __init__(self, refs: Refs):
        self.refs = refs

    def math(self, tex: str) -> list:
        tex = tex.strip()
        m = SIMPLE_NUMBER.fullmatch(tex)
        if m:  # a bare signed number is typeset as text, with a true minus
            return [Run(m.group(1).replace("-", MINUS) + m.group(2))]
        return [Math(prep_math(tex))]

    def parse(self, s: str, b=False, i=False, tt=False, small=False) -> list:
        out: list = []
        buf: list[str] = []

        def flush():
            if buf:
                out.append(Run("".join(buf), b=b, i=i, tt=tt, small=small))
                buf.clear()

        def emit(nodes):
            flush()
            out.extend(nodes)

        k, n = 0, len(s)
        while k < n:
            c = s[k]
            if c == "$":
                j = s.index("$", k + 1)
                emit(self.math(s[k + 1:j]))
                k = j + 1
            elif c == "\\":
                m = re.match(r"\\([a-zA-Z]+\*?|.)", s[k:], re.S)
                name = m.group(1)
                j = k + m.end()
                if name in ("emph", "textbf", "texttt", "textit"):
                    arg, j = read_group(s, j)
                    emit(self.parse(arg, b=b or name == "textbf",
                                    i=(not i) if name == "emph" else (i or name == "textit"),
                                    tt=tt or name == "texttt", small=small))
                elif name in ("cref", "Cref", "cite"):
                    arg, j = read_group(s, j)
                    buf.append(self.refs.ref_text(s[k:j]))
                elif name in ("SI", "si", "ang", "num"):
                    pieces, j, _ = read_si(s, k)
                    for kind, txt in pieces:
                        if kind == "t":
                            buf.append(txt)
                        else:
                            flush()
                            out.append(Run(txt, b=b, i=i, tt=tt, small=small, sup=True))
                elif name in ("%", "&", "#", "_", "$"):
                    buf.append(name)
                elif name == ",":
                    buf.append("\u2009")
                elif name in (" ", "\n"):
                    buf.append(" ")
                elif name in ("'", '"', "`"):
                    j = skip_ws(s, j)
                    if s[j] == "{":
                        arg, j = read_group(s, j)
                    else:
                        arg, j = s[j], j + 1
                    buf.append(ACCENTS[name + arg])
                elif name == "label":
                    _, j = read_group(s, j)
                elif name in ("smallskip", "noindent", "centering", "relax", "penalty"):
                    if name == "penalty":
                        j += len(re.match(r"\d*", s[j:]).group(0))
                    j = skip_ws(s, j)
                elif name == "newblock":
                    pass
                elif name == "footnotesize":
                    j = skip_ws(s, j)
                    emit(self.parse(s[j:], b=b, i=i, tt=tt, small=True))
                    j = n
                elif name == "doi":
                    arg, j = read_group(s, j)
                    buf.append("doi: " + arg)
                elif name in ("url", "natexlab"):
                    arg, j = read_group(s, j)
                    buf.append(arg)
                else:
                    raise ValueError("unknown command \\%s in text: %s" % (name, s[max(0, k - 60):k + 60]))
                k = j
            elif c == "{":
                arg, j = read_group(s, k)
                if arg == ",":
                    buf.append(",")
                else:
                    emit(self.parse(arg, b=b, i=i, tt=tt, small=small))
                k = j
            elif c == "~":
                buf.append(NBSP)
                k += 1
            elif c == "-" and not tt:
                if s.startswith("---", k):
                    raise ValueError("em dash in source near: " + s[max(0, k - 40):k + 40])
                if s.startswith("--", k):
                    buf.append("\u2013")
                    k += 2
                else:
                    buf.append("-")
                    k += 1
            elif c == "`":
                if s.startswith("``", k):
                    buf.append("\u201c")
                    k += 2
                else:
                    buf.append("\u2018")
                    k += 1
            elif c == "'" and not tt:
                if s.startswith("''", k):
                    buf.append("\u201d")
                    k += 2
                else:
                    buf.append("\u2019")
                    k += 1
            elif c in " \t\n":
                if not (buf and buf[-1].endswith(" ")):
                    buf.append(" ")
                k += 1
            elif c in "}&^_#":
                raise ValueError("stray %r in text: %s" % (c, s[max(0, k - 60):k + 60]))
            else:
                buf.append(c)
                k += 1
        flush()
        return out


def tidy(inlines: list) -> list:
    """Merges neighbouring runs of equal format and trims outer spaces."""
    out: list = []
    for x in inlines:
        if isinstance(x, Run):
            if not x.text:
                continue
            if out and isinstance(out[-1], Run):
                p = out[-1]
                if (p.b, p.i, p.tt, p.sup, p.small) == (x.b, x.i, x.tt, x.sup, x.small):
                    p.text += x.text
                    continue
            out.append(Run(x.text, x.b, x.i, x.tt, x.sup, x.small))
        else:
            out.append(x)
    for r in out:
        if isinstance(r, Run):
            r.text = re.sub(" +", " ", r.text)
    if out and isinstance(out[0], Run):
        out[0].text = out[0].text.lstrip(" ")
    if out and isinstance(out[-1], Run):
        out[-1].text = out[-1].text.rstrip(" ")
    return [x for x in out if not (isinstance(x, Run) and x.text == "")]


def prep_math(tex: str) -> str:
    """Rewrites the few constructs that the OMML conversion does not carry."""
    tex = expand_si_in_math(tex)
    tex = re.sub(r"\\label\{[^}]*\}", "", tex)
    # evaluated-at bar: a delimiter that grows with the fraction
    tex = tex.replace("\\pd{T}{n}\\Big|", "\\left.\\pd{T}{n}\\right|")
    assert "\\Big" not in tex, tex
    tex = tex.replace("\\big[", "\\left[").replace("\\big]", "\\right]")
    assert "\\big" not in tex, tex
    # a thin space before an exponent is a kerning fix for the PDF fonts only
    tex = tex.replace("^{\\,2}", "^{2}")
    return tex.strip()


# --------------------------------------------------------------------------
# block parsing
# --------------------------------------------------------------------------
class Reader:
    def __init__(self, tex_dir: Path, work: Path, log):
        self.tex_dir, self.log = tex_dir, log
        main = strip_comments((tex_dir / "main.tex").read_text())
        self.preamble = main[:main.index("\\begin{document}")]
        body = main[main.index("\\begin{document}") + len("\\begin{document}"):main.index("\\end{document}")]
        self.source = self._flatten(body)
        self.refs = Refs(tex_dir, work, self.source, log)
        self.inl = Inline(self.refs)
        self.toc_iter = iter(self.refs.toc)
        self.sec = ""
        self.counters = {"equation": 0, "figure": 0, "table": 0}
        self.numbered: dict[str, list[str]] = {"equation": [], "figure": [], "table": []}
        self.headings: list[Heading] = []
        self.bib_in_toc = False
        m = re.search(r"\\title\{", self.preamble)
        title, j = read_group(self.preamble, m.end() - 1)
        t1, t2 = title.split("\\\\[0.6em]")
        self.title = tidy(self.inl.parse(read_group(t1.strip(), t1.strip().index("{"))[0]))
        self.subtitle = tidy(self.inl.parse(t2.replace("\\large", "").strip()))
        self.date = read_group(self.preamble, self.preamble.index("\\date{") + 5)[0]
        self.author = read_group(self.preamble, self.preamble.index("\\author{") + 7)[0].strip()
        self.blocks = self.parse_blocks(self.source)

    def macros(self) -> str:
        """The \\newcommand definitions of main.tex, for the math conversion."""
        return "\n".join(re.findall(r"^\\newcommand\{.*$", self.preamble, re.M))

    def _flatten(self, s: str) -> str:
        def sub(m):
            name = m.group(1)
            if name.startswith("fig_"):
                return m.group(0)
            return self._flatten(strip_comments((self.tex_dir / (name + ".tex")).read_text()))
        return re.sub(r"\\input\{([^}]*)\}", sub, s)

    # -- numbering ---------------------------------------------------------
    def next_number(self, kind: str, label: str | None) -> str:
        self.counters[kind] += 1
        num = "%s.%d" % (self.sec, self.counters[kind])
        if label is not None:
            aux = self.refs.labels.get(label)
            if not aux or aux[0] != num:
                raise RuntimeError("number of %s: counted %s, main.aux has %s" % (label, num, aux))
        self.numbered[kind].append(num)
        return num

    def heading(self, level: int, title: str, starred: bool) -> Heading:
        if starred:
            lvl, num, ttl, _ = next(self.toc_iter)
            assert num == "" and ttl == title, (ttl, title)
            h = Heading(1, "", tidy(self.inl.parse(title)))
        else:
            lvl, num, ttl, _ = next(self.toc_iter)
            assert lvl == level and " ".join(ttl.split()) == " ".join(title.split()), (ttl, title)
            if level == 1:
                self.sec = num
                for k in self.counters:
                    self.counters[k] = 0
            h = Heading(level, num, tidy(self.inl.parse(title)))
        self.headings.append(h)
        return h

    # -- blocks ------------------------------------------------------------
    BLOCK = re.compile(
        r"\\(section\*|section|subsection|paragraph|begin|clearpage|afterpage|appendix|maketitle|"
        r"tableofcontents|bibliographystyle|bibliography|crefalias|label|noindent|small|normalsize|"
        r"setlength|addcontentsline|renewcommand)(?![a-zA-Z])")

    def parse_blocks(self, s: str, in_list: bool = False) -> list:
        blocks: list = []
        buf: list[str] = []
        st = {"par_break": True, "after_heading": in_list, "noindent": False, "runin": None,
              "small": False}

        def flush():
            text = "".join(buf).strip()
            buf.clear()
            if not text:
                return
            inl = tidy(self.inl.parse(text))
            cont = not st["par_break"]
            indent = st["par_break"] and not st["after_heading"] and not st["noindent"] and st["runin"] is None
            blocks.append(Para(inl, indent=indent, runin=st["runin"], cont=cont, small=st["small"]))
            st.update(par_break=False, after_heading=False, noindent=False, runin=None)

        i, n = 0, len(s)
        while i < n:
            if s[i] == "\n":
                m = re.match(r"\n[ \t]*\n\s*", s[i:])
                if m:
                    flush()
                    st["par_break"] = True
                    i += m.end()
                    continue
            m = self.BLOCK.match(s, i) if s[i] == "\\" else None
            if not m:
                buf.append(s[i])
                i += 1
                continue
            name = m.group(1)
            j = m.end()
            if name in ("section", "section*", "subsection"):
                flush()
                title, j = read_group(s, j)
                blocks.append(self.heading(2 if name == "subsection" else 1, title, name.endswith("*")))
                st.update(par_break=True, after_heading=True)
            elif name == "paragraph":
                flush()
                title, j = read_group(s, j)
                st.update(par_break=True, runin=tidy(self.inl.parse(title)))
            elif name == "label":
                _, j = read_group(s, j)
            elif name == "noindent":
                st["noindent"] = True
            elif name in ("small", "normalsize"):
                flush()
                st["small"] = name == "small"
            elif name == "setlength":
                _, j = read_group(s, j)
                _, j = read_group(s, j)
            elif name == "addcontentsline":
                for _ in range(3):
                    _, j = read_group(s, j)
            elif name == "renewcommand":
                what, j = read_group(s, j)
                body, j = read_group(s, j)
                assert what == "\\bibsection", what
                self.bib_in_toc = "\\addcontentsline{toc}{section}" in body
            elif name == "clearpage":
                flush()
                blocks.append(PageBreak())
                st["par_break"] = True
            elif name == "afterpage":
                flush()
                arg, j = read_group(s, j)
                blocks.extend(self.parse_blocks(arg))
                st["par_break"] = True
            elif name == "appendix":
                pass
            elif name == "crefalias":
                _, j = read_group(s, j)
                _, j = read_group(s, j)
            elif name == "bibliographystyle":
                _, j = read_group(s, j)
            elif name == "maketitle":
                blocks.append(Simple("title"))
            elif name == "tableofcontents":
                flush()
                blocks.append(Simple("toc"))
            elif name == "bibliography":
                flush()
                _, j = read_group(s, j)
                if self.bib_in_toc:      # the heading of the reference list is listed in the contents
                    lvl, num, ttl, _ = next(self.toc_iter)
                    assert (lvl, num, ttl) == (1, "", "References"), ttl
                    h = Heading(1, "", [Run("References")])
                    self.headings.append(h)
                    blocks.append(h)
                blocks.append(Simple("bibliography"))
            elif name == "begin":
                env, j = read_group(s, j)
                opt, j2 = read_opt(s, j)
                end = find_env_end(s, j, env)
                body = s[j2:end] if opt is not None else s[j:end]
                after = end + len("\\end{%s}" % env)
                if env in ("equation", "align"):
                    flush()
                    blocks.append(self.equation(env, body))
                    st["par_break"] = False
                elif env in ("enumerate", "itemize"):
                    flush()
                    blocks.append(self.list_block(env, body))
                    st["par_break"] = False
                elif env == "figure":
                    flush()
                    blocks.append(self.figure(body))
                    st["par_break"] = True
                elif env == "table":
                    flush()
                    blocks.append(self.table(body))
                    st["par_break"] = True
                elif env == "longtable":
                    flush()
                    blocks.append(self.longtable(s[j:end]))
                    st["par_break"] = True
                elif env == "landscape":
                    flush()
                    inner = self.parse_blocks(body)
                    for b in inner:
                        assert isinstance(b, Figure), b
                        b.landscape = True
                    blocks.extend(inner)
                elif env == "abstract":
                    flush()
                    blocks.append(Abstract(self.parse_blocks(body)))
                    st["par_break"] = True
                else:
                    raise ValueError("unknown environment " + env)
                j = after
            i = j
        flush()
        return blocks

    def equation(self, env: str, body: str) -> Equation:
        rows = []
        parts = split_top(body, "\\\\") if env == "align" else [body]
        for part in parts:
            part = re.sub(r"^\[\d+pt\]", "", part)
            m = re.search(r"\\label\{([^}]*)\}", part)
            label = m.group(1) if m else None
            part = re.sub(r"\\label\{[^}]*\}", "", part)
            cells = split_top(part, "&") if env == "align" else [part]
            num = self.next_number("equation", label)
            rows.append(([prep_math(c) for c in cells], num))
        return Equation(rows)

    def list_block(self, env: str, body: str) -> ListBlock:
        items = re.split(r"\\item(?![a-zA-Z])", body)
        assert items[0].strip() == "", items[0]
        return ListBlock(env == "enumerate", [self.parse_blocks(it, in_list=True) for it in items[1:]])

    def _caption(self, body: str) -> tuple[list, str | None, str]:
        k = body.index("\\caption{")
        cap, j = read_group(body, k + len("\\caption"))
        rest = body[:k] + body[j:]
        m = re.search(r"\\label\{([^}]*)\}", rest)
        label = m.group(1) if m else None
        rest = re.sub(r"\\label\{[^}]*\}", "", rest)
        return tidy(self.inl.parse(cap)), label, rest

    def figure(self, body: str) -> Figure:
        cap, label, rest = self._caption(body)
        num = self.next_number("figure", label)
        cs = re.search(r"\\captionsetup\{width=([\d.]+)\\linewidth\}", rest)
        assert ("\\captionsetup" in rest) == bool(cs), rest
        cap_frac = float(cs.group(1)) if cs else None
        m = re.search(r"\\includegraphics\[width=([\d.]*)\\(?:textwidth|linewidth)\]\{([^}]*)\}", rest)
        if m:
            return Figure(m.group(2), False, float(m.group(1) or 1), cap, num, cap_frac=cap_frac)
        m = re.search(r"\\makebox\[\\textwidth\]\[c\]\{\\input\{([^}]*)\}\}", rest)
        assert m, rest
        return Figure(m.group(1), True, None, cap, num)

    def _colspec(self, spec: str) -> tuple[list, bool, bool]:
        cols, i = [], 0
        pad_left = pad_right = True
        pending = None
        while i < len(spec):
            c = spec[i]
            if c in " \t\n":
                i += 1
            elif c == "@":
                arg, i = read_group(spec, i + 1)
                assert arg == ""
                if not cols:
                    pad_left = False
                else:
                    pad_right = False
            elif c == ">":
                pending, i = read_group(spec, i + 1)
            elif c in "lrc":
                cols.append((c, None))
                i += 1
            elif c == "p":
                arg, i = read_group(spec, i + 1)
                m = re.fullmatch(r"(?:\\dimexpr)?([\d.]+)\\textwidth(?:-(\d+)\\tabcolsep\\relax)?", arg)
                assert m, arg
                cols.append(("p", (float(m.group(1)), int(m.group(2) or 0))))
                assert pending and "raggedright" in pending
                pending = None
            else:
                raise ValueError("column spec: " + spec)
        return cols, pad_left, pad_right

    def _rows(self, body: str, ncols: int) -> list:
        rows = []
        pending = {"rule": None, "space": False}
        chunks = split_top(body, "\\\\")
        for ci, chunk in enumerate(chunks):
            keep = False
            if chunk.startswith("*"):
                chunk = chunk[1:]
                if rows:
                    rows[-1].keep_next = True
            chunk = chunk.strip()
            while True:
                m = re.match(r"\\(toprule|midrule|bottomrule|addlinespace|endfirsthead|endhead|endfoot)\s*", chunk)
                if m:
                    if m.group(1) in ("toprule", "midrule"):
                        pending["rule"] = m.group(1)[:3]
                    elif m.group(1) == "addlinespace":
                        pending["space"] = True
                    chunk = chunk[m.end():]
                    continue
                m = re.match(r"\\cmidrule\((\w+)\)\{(\d+)-(\d+)\}\s*", chunk)
                if m:
                    rows[-1].cmid_below.append((int(m.group(2)), int(m.group(3))))
                    chunk = chunk[m.end():]
                    continue
                break
            if not chunk:
                continue
            cells = []
            for c in split_top(chunk, "&"):
                c = c.strip()
                m = re.match(r"\\multicolumn\{(\d+)\}", c)
                if m:
                    spec, j = read_group(c, m.end())
                    content, j = read_group(c, j)
                    align = re.sub(r"@\{\}", "", spec).strip()
                    cells.append(Cell(tidy(self.inl.parse(content)), int(m.group(1)), align))
                else:
                    cells.append(Cell(tidy(self.inl.parse(c))))
            width = sum(c.span for c in cells)
            assert width <= ncols, (chunk, width, ncols)
            while width < ncols:
                cells.append(Cell([]))
                width += 1
            rows.append(Row(cells, rule_above=pending["rule"], space_above=pending["space"], keep_next=keep))
            pending = {"rule": None, "space": False}
        return rows

    def table(self, body: str) -> Table:
        cap, label, rest = self._caption(body)
        num = self.next_number("table", label)
        k = rest.index("\\begin{tabular}")
        spec, j = read_group(rest, k + len("\\begin{tabular}"))
        end = rest.index("\\end{tabular}")
        cols, pl, pr = self._colspec(spec)
        rows = self._rows(rest[j:end], len(cols))
        head = rest[:k]
        tail = rest[end + len("\\end{tabular}"):]
        m = re.search(r"\\setlength\{\\tabcolsep\}\{([\d.]+)pt\}", head)
        note = None
        if tail.strip():
            t = tail.replace("\\smallskip", "").strip()
            assert t.startswith("{\\footnotesize"), t
            note = tidy(self.inl.parse(read_group(t, 0)[0].replace("\\footnotesize", "", 1)))
        # the header rows are those above the first \midrule
        if any(r.rule_above == "mid" for r in rows):
            for r in rows:
                if r.rule_above == "mid":
                    break
                r.header = True
        return Table(cols, rows, cap, num, "small" if "\\small" in head else "normal",
                     float(m.group(1)) if m else 6.0, note, False, pl, pr)

    def longtable(self, body: str) -> Table:
        spec, j = read_group(body, 0)
        cols, pl, pr = self._colspec(spec)
        rest = body[j:]
        head = rest[:rest.index("\\endfirsthead")]
        main = rest[rest.index("\\endfoot") + len("\\endfoot"):]
        rows = self._rows(head, len(cols))
        for r in rows:
            r.header = True
        brows = self._rows(main, len(cols))
        brows[0].rule_above = "mid"
        return Table(cols, rows + brows, None, "", "small", 6.0, None, True, pl, pr)


def read_bbl(path: Path, inl: Inline) -> list:
    """The reference list: one list of inlines per entry, in the order of main.bbl."""
    s = path.read_text()
    s = s[s.index("\\bibitem"):s.index("\\end{thebibliography}")]
    out = []
    for item in re.split(r"\\bibitem", s)[1:]:
        assert item[0] == "["
        depth, j = 0, 0
        for j, c in enumerate(item):  # the optional argument may hold braces
            if c == "{":
                depth += 1
            elif c == "}":
                depth -= 1
            elif c == "]" and depth == 0:
                break
        j += 1
        key, j = read_group(item, j)
        out.append((key, tidy(inl.parse(item[j:]))))
    return out

"""LaTeX math to native Word equations (OMML).

The conversion itself is done by pandoc, in one call for all formulas of the
report. The result is then adjusted so that it renders in Word as it does in
the PDF: bold italic vectors, real underbraces, short bars, limits below
min and max in displayed formulas, and text set in the text font.
"""
from __future__ import annotations

import copy
import hashlib
import json
import re
import subprocess
import zipfile
from pathlib import Path

from lxml import etree

M = "http://schemas.openxmlformats.org/officeDocument/2006/math"
W = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
NS = {"m": M, "w": W}
TEXT_FONT = "Times New Roman"


def q(tag: str) -> str:
    pre, name = tag.split(":")
    return "{%s}%s" % (NS[pre], name)


def el(tag: str, **attrs) -> etree._Element:
    e = etree.Element(q(tag), nsmap=NS)
    for k, v in attrs.items():
        e.set(q("m:" + k) if not k.startswith("w_") else q("w:" + k[2:]), v)
    return e


def run(text: str, normal: bool = False) -> etree._Element:
    r = el("m:r")
    if normal:
        rpr = etree.SubElement(r, q("m:rPr"))
        etree.SubElement(rpr, q("m:nor"))
        wr = etree.SubElement(r, q("w:rPr"))
        f = etree.SubElement(wr, q("w:rFonts"))
        for a in ("ascii", "hAnsi", "cs"):
            f.set(q("w:" + a), TEXT_FONT)
    t = etree.SubElement(r, q("m:t"))
    t.text = text
    if text != text.strip():
        t.set("{http://www.w3.org/XML/1998/namespace}space", "preserve")
    return r


class MathConverter:
    def __init__(self, pandoc: str, macros: str, work: Path, log):
        self.pandoc, self.macros, self.work, self.log = pandoc, macros, work, log
        self.cache: dict[tuple[str, bool], list] = {}

    # -- conversion ---------------------------------------------------------
    def convert_all(self, items: set[tuple[str, bool]]) -> None:
        """items: (tex, display). Fills the cache with lists of OMML elements."""
        todo = sorted(items)
        phantoms: list[str] = []
        prepared = []
        for tex, disp in todo:
            def sub(m):
                arg = m.group(1)
                if arg not in phantoms:
                    phantoms.append(arg)
                return "\\text{VPHANTOM%d}" % phantoms.index(arg)
            prepared.append(re.sub(r"\\vphantom\{((?:[^{}]|\{[^{}]*\})*)\}", sub, tex))
        allitems = [(t, d) for t, d in zip(prepared, [d for _, d in todo])] + [(p, True) for p in phantoms]
        lines = ["\\documentclass{article}", "\\usepackage{amsmath,bm}", self.macros, "\\begin{document}"]
        for k, (tex, disp) in enumerate(allitems):
            if not tex.strip():
                lines.append("Q%06d EMPTY\n" % k)
            elif disp:
                lines.append("Q%06d \\[%s\\]\n" % (k, tex))
            else:
                lines.append("Q%06d \\(%s\\)\n" % (k, tex))
        lines.append("\\end{document}")
        src = "\n".join(lines)
        d = self.work / "math"
        d.mkdir(parents=True, exist_ok=True)
        (d / "math.tex").write_text(src)
        r = subprocess.run([self.pandoc, "math.tex", "-f", "latex", "-t", "docx", "-o", "math.docx"],
                           cwd=d, capture_output=True, text=True)
        (d / "pandoc.log").write_text(r.stderr)
        if r.returncode != 0 or r.stderr.strip():
            raise RuntimeError("pandoc reported problems in the math conversion:\n" + r.stderr[:4000])
        root = etree.fromstring(zipfile.ZipFile(d / "math.docx").read("word/document.xml"))
        found: dict[int, list] = {}
        pending = None
        for p in root.iter(q("w:p")):
            txt = "".join(t.text or "" for t in p.iter(q("w:t"))).strip()
            om = p.find(".//" + q("m:oMath"))
            m = re.match(r"Q(\d{6})", txt)
            if m:
                if pending is not None:
                    raise RuntimeError("formula was not converted: " + allitems[pending][0])
                k = int(m.group(1))
                if txt == "Q%06d EMPTY" % k:
                    found[k] = []
                elif txt != "Q%06d" % k:
                    raise RuntimeError("formula left text behind: %r from %s" % (txt, allitems[k][0]))
                elif om is not None:
                    found[k] = list(om)
                else:
                    pending = k        # a displayed formula follows in its own paragraph
            elif pending is not None:
                if om is None or txt:
                    raise RuntimeError("formula was not converted: " + allitems[pending][0])
                found[pending] = list(om)
                pending = None
        if len(found) != len(allitems):
            raise RuntimeError("math conversion returned %d of %d formulas" % (len(found), len(allitems)))
        ph = {i: found[len(todo) + i] for i in range(len(phantoms))}
        for k, key in enumerate(todo):
            elems = [copy.deepcopy(e) for e in found[k]]
            holder = el("m:oMath")
            holder.extend(elems)
            self._fix(holder, key[1], ph)
            self.cache[key] = list(holder)
        self.log("math: %d formulas converted by pandoc (%d displayed), no warnings"
                 % (len(todo), sum(1 for _, d in todo if d)))

    def get(self, tex: str, display: bool) -> list:
        return [copy.deepcopy(e) for e in self.cache[(tex, display)]]

    # -- adjustments --------------------------------------------------------
    def _fix(self, root, display: bool, phantoms: dict) -> None:
        # vertical phantoms
        for r in list(root.iter(q("m:r"))):
            t = r.find(q("m:t"))
            m = re.fullmatch(r"VPHANTOM(\d+)", (t.text or "") if t is not None else "")
            if m:
                ph = el("m:phant")
                pr = etree.SubElement(ph, q("m:phantPr"))
                etree.SubElement(pr, q("m:show")).set(q("m:val"), "0")
                etree.SubElement(pr, q("m:zeroWid")).set(q("m:val"), "1")
                e = etree.SubElement(ph, q("m:e"))
                e.extend(copy.deepcopy(x) for x in phantoms[int(m.group(1))])
                r.getparent().replace(r, ph)
        for r in root.iter(q("m:r")):
            rpr = r.find(q("m:rPr"))
            t = r.find(q("m:t"))
            if rpr is None or t is None:
                continue
            sty = rpr.find(q("m:sty"))
            if rpr.find(q("m:nor")) is not None:
                # text inside a formula: text font, as in the PDF
                if sty is not None:
                    rpr.remove(sty)
                wr = etree.Element(q("w:rPr"))
                f = etree.SubElement(wr, q("w:rFonts"))
                for a in ("ascii", "hAnsi", "cs"):
                    f.set(q("w:" + a), TEXT_FONT)
                rpr.addnext(wr)
            elif sty is not None and sty.get(q("m:val")) == "b" and (t.text or "").isalpha():
                sty.set(q("m:val"), "bi")      # \bm gives bold italic letters
        # bar accent: the combining overline is what Word draws as a short bar
        for c in root.iter(q("m:chr")):
            if c.get(q("m:val")) == "\u203e":
                c.set(q("m:val"), "\u0305")
        # underbrace: limLow(limLow(x, brace), label) -> limLow(groupChr(x), label)
        for ll in list(root.iter(q("m:limLow"))):
            lim = ll.find(q("m:lim"))
            txt = "".join(t.text or "" for t in lim.iter(q("m:t")))
            if txt == "\u23df":
                g = el("m:groupChr")
                pr = etree.SubElement(g, q("m:groupChrPr"))
                etree.SubElement(pr, q("m:chr")).set(q("m:val"), "\u23df")
                etree.SubElement(pr, q("m:pos")).set(q("m:val"), "bot")
                etree.SubElement(pr, q("m:vertJc")).set(q("m:val"), "top")
                g.append(ll.find(q("m:e")))
                ll.getparent().replace(ll, g)
        # \tfrac: a stacked fraction (pandoc writes it as a linear one)
        for f in root.iter(q("m:f")):
            ty = f.find(q("m:fPr") + "/" + q("m:type"))
            if ty is not None and ty.get(q("m:val")) == "lin":
                ty.set(q("m:val"), "bar")
                if display:
                    for part in (f.find(q("m:num")), f.find(q("m:den"))):
                        apr = etree.Element(q("m:argPr"))
                        etree.SubElement(apr, q("m:argSz")).set(q("m:val"), "-1")
                        part.insert(0, apr)
        if display:
            # limits below min and max, and below and above sums
            for ss in list(root.iter(q("m:sSub"))):
                base = ss.find(q("m:e"))
                txt = "".join(t.text or "" for t in base.iter(q("m:t")))
                if txt in ("min", "max") and len(base) == 1:
                    ll = el("m:limLow")
                    ll.append(base)
                    lim = etree.SubElement(ll, q("m:lim"))
                    lim.extend(list(ss.find(q("m:sub"))))
                    ss.getparent().replace(ss, ll)
        self._function_spacing(root)
        for n in root.iter(q("m:nary")):
            pr = n.find(q("m:naryPr"))
            chr_ = pr.find(q("m:chr"))
            loc = pr.find(q("m:limLoc"))
            sym = chr_.get(q("m:val")) if chr_ is not None else "\u222b"
            if loc is not None:
                loc.set(q("m:val"), "undOvr" if (display and sym == "\u2211") else "subSup")

    FUNCS = ("ln", "sinh", "cosh", "tanh", "exp", "sin", "cos", "max", "min", "Re", "sig", "logit")

    def _function_spacing(self, root) -> None:
        """Thin spaces around function names, as TeX sets them.

        pandoc writes a function name as upright letters without the spacing of
        an operator, so "tanh k" would read "tanhk" in Word. A thin space is put
        between a function name and a symbol that follows or precedes it, and
        none before an opening bracket.
        """
        def text_of(e):
            return "".join(t.text or "" for t in e.iter(q("m:t")))

        def is_func(e):
            if e.tag == q("m:r"):
                return text_of(e) in self.FUNCS
            if e.tag in (q("m:sSub"), q("m:limLow")):
                base = e.find(q("m:e"))
                return base is not None and len(base) == 1 and base[0].tag == q("m:r") \
                    and text_of(base[0]) in self.FUNCS
            return False

        for parent in list(root.iter()):
            kids = list(parent)
            for k, e in enumerate(kids):
                if e.tag == q("m:r") and e.find(q("m:rPr")) is None:
                    continue
                if not is_func(e):
                    continue
                nxt = kids[k + 1] if k + 1 < len(kids) else None
                prv = kids[k - 1] if k else None
                if nxt is not None and nxt.tag != q("m:d"):
                    t = text_of(nxt) if nxt.tag == q("m:r") else "x"
                    if t and t[0] not in "([ \u2009\u200b,.;)]":
                        e.addnext(run("\u2009"))
                if prv is not None and not is_func(prv) and prv.tag.startswith("{%s}" % M) and prv.tag not in (
                        q("m:rPr"), q("m:ctrlPr"), q("m:sSubPr"), q("m:limLowPr")):
                    t = text_of(prv) if prv.tag == q("m:r") else "x"
                    if t and (t[-1].isalnum() or t[-1] in ")]") and t[-1] not in "\u2009 ":
                        e.addprevious(run("\u2009"))

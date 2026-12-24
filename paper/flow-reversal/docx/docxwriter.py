"""Writing of the document model into a Word file with python-docx."""
from __future__ import annotations

import copy
import re
from pathlib import Path

from docx import Document
from docx.enum.section import WD_ORIENT, WD_SECTION
from docx.enum.style import WD_STYLE_TYPE
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_LINE_SPACING
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Emu, Pt
from lxml import etree

import mathconv
from texsrc import (Abstract, Equation, Figure, Heading, ListBlock, Math, PageBreak, Para, Run,
                    Simple, Table)

FONT = "Times New Roman"
MONO = "Courier New"
TEXT_W = 468.0          # text width in points (US Letter, 1 inch margins)
BODY, SMALL, FOOT = 11.0, 10.0, 9.0
LEAD, LEAD_SMALL, LEAD_FOOT = 13.6, 12.0, 11.0
PARSKIP = 3.75
PARINDENT = 13.0
JUST, LEFT, CENTER, RIGHT = (WD_ALIGN_PARAGRAPH.JUSTIFY, WD_ALIGN_PARAGRAPH.LEFT,
                             WD_ALIGN_PARAGRAPH.CENTER, WD_ALIGN_PARAGRAPH.RIGHT)
FONT_FILES = {
    (False, False): "/System/Library/Fonts/Supplemental/Times New Roman.ttf",
    (True, False): "/System/Library/Fonts/Supplemental/Times New Roman Bold.ttf",
    (False, True): "/System/Library/Fonts/Supplemental/Times New Roman Italic.ttf",
    (True, True): "/System/Library/Fonts/Supplemental/Times New Roman Bold Italic.ttf",
}
_fonts: dict = {}


def text_width(text: str, size: float, bold: bool = False, italic: bool = False) -> float:
    """Width of a string in points (Times New Roman), for tab stops and estimates."""
    try:
        from PIL import ImageFont
        key = (bold, italic)
        if key not in _fonts:
            _fonts[key] = ImageFont.truetype(FONT_FILES[key], 200)
        return _fonts[key].getlength(text) * size / 200.0
    except Exception:
        return 0.5 * size * len(text)


def inline_width(inlines: list, size: float) -> float:
    w = 0.0
    for x in inlines:
        if isinstance(x, Run):
            w += text_width(x.text, size * (0.7 if x.sup else 1), x.b, x.i)
        else:
            plain = re.sub(r"\\[a-zA-Z]+|[{}^_\\,;!]", "", x.tex)
            w += 0.62 * size * max(1, len(plain))
    return w


def set_fonts(rpr, name: str) -> None:
    f = rpr.find(qn("w:rFonts"))
    if f is None:
        f = OxmlElement("w:rFonts")
        rpr.insert(0, f)
    for a in list(f.attrib):
        del f.attrib[a]
    for a in ("ascii", "hAnsi", "cs", "eastAsia"):
        f.set(qn("w:" + a), name)


def sub(parent, tag: str, **attrs):
    e = OxmlElement(tag)
    for k, v in attrs.items():
        e.set(qn("w:" + k), str(v))
    parent.append(e)
    return e


def tw(pt: float) -> str:
    return str(int(round(pt * 20)))


class Writer:
    def __init__(self, reader, conv, figures: dict, bib: list, placement: dict, log):
        self.r, self.conv, self.figures, self.bib, self.log = reader, conv, figures, bib, log
        self.placement = placement
        self.doc = Document()
        self.body_w = TEXT_W
        self.pending_break = False
        self.pending_space = 0.0
        self.prev_heading = 0
        self.num_id = 100
        self.pic_id = 0
        self.float_ids: list[str] = []
        self.single_line_captions: list[str] = []
        self._setup()

    # -- document set-up ---------------------------------------------------
    def _setup(self) -> None:
        doc = self.doc
        for p in list(doc.element.body):
            if p.tag != qn("w:sectPr"):
                doc.element.body.remove(p)
        sec = doc.sections[0]
        sec.page_width, sec.page_height = Pt(612), Pt(792)
        sec.left_margin = sec.right_margin = sec.top_margin = sec.bottom_margin = Pt(72)
        sec.header_distance = Pt(36)
        sec.footer_distance = Pt(38)
        styles = doc.styles
        dd = styles.element.find(qn("w:docDefaults"))
        rpr = dd.find(qn("w:rPrDefault")).find(qn("w:rPr"))
        set_fonts(rpr, FONT)
        for tag in ("w:sz", "w:szCs"):
            e = rpr.find(qn(tag))
            if e is None:
                e = sub(rpr, tag)
            e.set(qn("w:val"), "22")
        lang = rpr.find(qn("w:lang"))
        if lang is None:
            lang = sub(rpr, "w:lang")
        for a in list(lang.attrib):
            del lang.attrib[a]
        lang.set(qn("w:val"), "en-GB")
        lang.set(qn("w:eastAsia"), "en-US")
        lang.set(qn("w:bidi"), "ar-SA")

        S = self._style
        S("Normal", None, BODY, align=JUST, after=PARSKIP, line=LEAD)
        S("Heading 1", "Normal", 14.5, bold=True, align=LEFT, before=20, after=13.5, line=17.5, keep=True,
          outline=0)
        S("Heading 2", "Normal", 12, bold=True, align=LEFT, before=17, after=10.5, line=14.5, keep=True,
          outline=1)
        S("Heading Unlisted", "Normal", 14.5, bold=True, align=LEFT, before=20, after=13.5, line=17.5,
          keep=True)
        S("Title", "Normal", 17.5, bold=True, align=CENTER, before=0, after=0, line=21.9)
        S("Subtitle", "Normal", 12, align=CENTER, before=6, after=0, line=14.5)
        S("Date", "Normal", 12, align=CENTER, before=0, after=0, line=14.5)
        S("Abstract Heading", "Normal", SMALL, bold=True, align=CENTER, before=0, after=7, line=LEAD_SMALL)
        S("Abstract", "Normal", SMALL, align=JUST, before=0, after=0, line=LEAD_SMALL, left=27.3, right=27.3)
        S("Caption", "Normal", SMALL, align=JUST, before=6, after=14, line=LEAD_SMALL, left=14, right=14)
        S("Table Text", "Normal", SMALL, align=LEFT, before=0, after=0, line=LEAD_SMALL)
        S("Table Note", "Normal", FOOT, align=CENTER, before=4, after=0, line=LEAD_FOOT)
        S("Equation", "Normal", BODY, align=CENTER, before=7, after=7, line=LEAD)
        S("List Item", "Normal", BODY, align=JUST, before=0, after=5.5, line=LEAD)
        S("Figure", "Normal", BODY, align=CENTER, before=12, after=0, line=None, keep=True)
        S("toc 1", "Normal", BODY, bold=True, align=LEFT, before=14.7, after=0, line=LEAD,
          left=16.5, hanging=16.5, tabs=[(16.5, "left", None), (TEXT_W, "right", None)])
        S("toc 2", "Normal", BODY, align=LEFT, before=3.75, after=0, line=LEAD, left=41.8, hanging=25.3,
          tabs=[(41.8, "left", None), (TEXT_W, "right", "dot")])
        S("Bibliography", "Normal", BODY, align=JUST, before=0, after=9, line=LEAD, left=23.6, hanging=23.6,
          tabs=[(18.1, "right", None), (23.6, "left", None)])
        S("Footer", "Normal", BODY, align=CENTER, before=0, after=0, line=LEAD)
        # footer with the page number
        fp = sec.footer.paragraphs[0]
        fp.style = styles["Footer"]
        for kind, text in (("begin", None), (None, " PAGE "), ("separate", None), ("t", "1"), ("end", None)):
            r = fp.add_run()
            if kind in ("begin", "separate", "end"):
                sub(r._r, "w:fldChar", fldCharType=kind)
            elif kind == "t":
                r.text = text
            else:
                it = sub(r._r, "w:instrText")
                it.text = text
                it.set(qn("xml:space"), "preserve")
        # numbering definitions for the lists
        numbering = doc.part.numbering_part.element
        first_num = numbering.find(qn("w:num"))
        for aid, fmt, text, hang in ((90, "decimal", "%1.", 13.8), (91, "bullet", "•", 11.0)):
            a = OxmlElement("w:abstractNum")
            a.set(qn("w:abstractNumId"), str(aid))
            sub(a, "w:multiLevelType", val="singleLevel")
            lvl = sub(a, "w:lvl", ilvl="0")
            sub(lvl, "w:start", val="1")
            sub(lvl, "w:numFmt", val=fmt)
            sub(lvl, "w:lvlText", val=text)
            sub(lvl, "w:lvlJc", val="left")
            ppr = sub(lvl, "w:pPr")
            tabs = sub(ppr, "w:tabs")
            sub(tabs, "w:tab", val="num", pos=tw(17.6))
            sub(ppr, "w:ind", left=tw(17.6), hanging=tw(hang))
            rp = sub(lvl, "w:rPr")
            set_fonts(rp, FONT)
            if first_num is not None:
                first_num.addprevious(a)
            else:
                numbering.append(a)
        self.numbering = numbering
        self.bullet_num = self._new_num(91)
        # settings: current Word behaviour (no compatibility mode)
        settings = doc.settings.element
        for e in settings.findall(qn("w:compat")):
            settings.remove(e)
        compat = OxmlElement("w:compat")
        for name, val in (("compatibilityMode", "15"), ("overrideTableStyleFontSizeAndJustification", "1"),
                          ("enableOpenTypeFeatures", "1"), ("doNotFlipMirrorIndents", "1"),
                          ("differentiateMultirowTableHeaders", "1"), ("useWord2013TrackBottomHyphenation", "0")):
            cs = sub(compat, "w:compatSetting", name=name, val=val)
            cs.set(qn("w:uri"), "http://schemas.microsoft.com/office/word")
        anchor = None
        for tag in ("w:rsids", "m:mathPr", "w:themeFontLang", "w:clrSchemeMapping", "w:shapeDefaults",
                    "w:decimalSymbol", "w:listSeparator"):
            anchor = settings.find(qn(tag))
            if anchor is not None:
                break
        if anchor is not None:
            anchor.addprevious(compat)
        else:
            settings.append(compat)
        core = doc.core_properties
        core.author = ""
        core.last_modified_by = ""
        core.comments = ""
        core.keywords = ""
        core.subject = ""
        core.category = ""
        core.title = "".join(x.text for x in self.r.title if isinstance(x, Run))

    def _new_num(self, abstract_id: int) -> int:
        self.num_id += 1
        num = OxmlElement("w:num")
        num.set(qn("w:numId"), str(self.num_id))
        sub(num, "w:abstractNumId", val=str(abstract_id))
        ov = sub(num, "w:lvlOverride", ilvl="0")
        sub(ov, "w:startOverride", val="1")
        self.numbering.append(num)
        return self.num_id

    def _style(self, name, base, size, bold=None, align=None, before=0.0, after=0.0, line=None, keep=False,
               left=0.0, right=0.0, hanging=0.0, tabs=None, outline=None):
        styles = self.doc.styles
        try:
            st = styles[name]
        except KeyError:
            st = styles.add_style(name, WD_STYLE_TYPE.PARAGRAPH)
        if base is not None:
            st.base_style = styles[base]
        el = st.element
        for tag in ("w:rPr", "w:pPr", "w:next", "w:link"):
            for e in el.findall(qn(tag)):
                el.remove(e)
        if name in ("toc 1", "toc 2", "Date", "Bibliography") and el.get(qn("w:customStyle")):
            del el.attrib[qn("w:customStyle")]      # these are built-in style names of Word
        if keep:
            sub(el, "w:next", val="Normal")
        ppr = sub(el, "w:pPr")
        if keep:
            sub(ppr, "w:keepNext")
            sub(ppr, "w:keepLines")
        sub(ppr, "w:widowControl", val="1")
        if tabs:
            t = sub(ppr, "w:tabs")
            for pos, kind, leader in tabs:
                e = sub(t, "w:tab", val=kind, pos=tw(pos))
                if leader:
                    e.set(qn("w:leader"), leader)
        sp = sub(ppr, "w:spacing", before=tw(before), after=tw(after))
        if line:
            sp.set(qn("w:line"), tw(line))
            sp.set(qn("w:lineRule"), "atLeast")
        else:
            sp.set(qn("w:line"), "240")
            sp.set(qn("w:lineRule"), "auto")
        ind = sub(ppr, "w:ind", left=tw(left), right=tw(right))
        if hanging:
            ind.set(qn("w:hanging"), tw(hanging))
        else:
            ind.set(qn("w:firstLine"), "0")
        if align is not None:
            sub(ppr, "w:jc", val={JUST: "both", LEFT: "left", CENTER: "center", RIGHT: "right"}[align])
        if outline is not None:
            sub(ppr, "w:outlineLvl", val=str(outline))
        rpr = sub(el, "w:rPr")
        set_fonts(rpr, FONT)
        if bold is not None:
            sub(rpr, "w:b", val="1" if bold else "0")
            sub(rpr, "w:bCs", val="1" if bold else "0")
        sub(rpr, "w:i", val="0")
        sub(rpr, "w:color", val="000000")
        sub(rpr, "w:sz", val=str(int(round(size * 2))))
        sub(rpr, "w:szCs", val=str(int(round(size * 2))))
        # the style element wants its children in schema order
        order = ["w:name", "w:aliases", "w:basedOn", "w:next", "w:link", "w:autoRedefine", "w:hidden",
                 "w:uiPriority", "w:semiHidden", "w:unhideWhenUsed", "w:qFormat", "w:locked", "w:personal",
                 "w:personalCompose", "w:personalReply", "w:rsid", "w:pPr", "w:rPr", "w:tblPr", "w:trPr",
                 "w:tcPr", "w:tblStylePr"]
        kids = sorted(list(el), key=lambda e: order.index("w:" + etree.QName(e).localname)
                      if "w:" + etree.QName(e).localname in order else 99)
        for k in kids:
            el.remove(k)
        for k in kids:
            if etree.QName(k).localname in ("semiHidden", "unhideWhenUsed"):
                continue
            el.append(k)
        return st

    # -- paragraphs --------------------------------------------------------
    def para(self, style: str, align=None, before=None, after=None, first=None, left=None, right=None,
             keep=None):
        p = self.doc.add_paragraph(style=style)
        pf = p.paragraph_format
        if self.pending_break:
            pf.page_break_before = True
            self.pending_break = False
        if self.pending_space:
            before = (before or 0) + self.pending_space
            self.pending_space = 0.0
        if align is not None:
            pf.alignment = align
        if before is not None:
            pf.space_before = Pt(before)
        if after is not None:
            pf.space_after = Pt(after)
        if first is not None:
            pf.first_line_indent = Pt(first)
        if left is not None:
            pf.left_indent = Pt(left)
        if right is not None:
            pf.right_indent = Pt(right)
        if keep is not None:
            pf.keep_with_next = keep
        return p

    def inlines(self, p, inlines: list, bold: bool = False) -> None:
        for x in inlines:
            if isinstance(x, Math):
                om = mathconv.el("m:oMath")
                om.extend(self.conv.get(x.tex, False))
                p._p.append(om)
                continue
            r = p.add_run(x.text)
            if x.b or bold:
                r.bold = True
            if x.i:
                r.italic = True
            if x.sup:
                r.font.superscript = True
            if x.tt:
                rpr = r._r.get_or_add_rPr()
                set_fonts(rpr, MONO)
            if x.small:
                r.font.size = Pt(FOOT)
        if inlines and all(isinstance(x, Math) for x in inlines) and not p.runs:
            # Word shows a formula that stands alone in a paragraph as a centred
            # display. An invisible character after it keeps it in the line.
            p.add_run("\u200b")

    # -- blocks ------------------------------------------------------------
    def write(self, blocks: list) -> None:
        blocks = self._place_floats(blocks)
        n = len(blocks)
        for k, b in enumerate(blocks):
            nxt = blocks[k + 1] if k + 1 < n else None
            self.block(b, nxt)

    def _place_floats(self, blocks: list) -> list:
        """Moves floats down, as LaTeX does when a float does not fit on the page.

        The placement file gives, for a float, the number of places to move it
        down (or up, if negative: LaTeX also sets a float at the top of the page
        that refers to it). A place is a point between two paragraphs: never
        right after a heading, never inside a paragraph that continues around an
        equation or a list, never beyond the next section heading or forced page
        break, and never up past a heading. Floats keep their order.
        """
        def is_float(b):
            return isinstance(b, (Figure, Table)) and not getattr(b, "long", False)

        def float_id(b):
            return ("fig:" if isinstance(b, Figure) else "tab:") + b.number

        text = [b for b in blocks if not is_float(b)]

        def legal(n):          # may a float stand before text block n?
            if n >= len(text):
                return True
            cur, prev = text[n], text[n - 1] if n else None
            if isinstance(prev, Heading):
                return False
            if isinstance(cur, (Equation, ListBlock)) or (isinstance(cur, Para) and cur.cont):
                return False
            return True

        def barrier(n):        # a float never moves past this block
            return n >= len(text) or isinstance(text[n], PageBreak) or \
                (isinstance(text[n], Heading) and text[n].level == 1)

        anchors, n, last = [], 0, 0
        for b in blocks:
            if not is_float(b):
                n += 1
                continue
            fid = float_id(b)
            self.float_ids.append(fid)
            pos = n
            shift = int(self.placement.get(fid, 0))
            for _ in range(abs(shift)):
                q = pos
                while True:
                    if shift > 0:
                        if barrier(q):
                            q = None
                            break
                        q += 1
                    else:
                        if q == 0 or isinstance(text[q - 1], (Heading, PageBreak, Simple, Abstract)):
                            q = None
                            break
                        q -= 1
                    if legal(q):
                        break
                if q is None:
                    break
                pos = q
            pos = max(pos, last)
            last = pos
            anchors.append((pos, b))
        out = []
        for k in range(len(text) + 1):
            out.extend(b for pos, b in anchors if pos == k)
            if k < len(text):
                out.append(text[k])
        return out

    def block(self, b, nxt) -> None:
        if isinstance(b, Para):
            self.paragraph(b, nxt)
        elif isinstance(b, Heading):
            self.heading(b)
            return
        elif isinstance(b, Equation):
            self.equation(b, nxt)
        elif isinstance(b, ListBlock):
            self.list_block(b, nxt)
        elif isinstance(b, Figure):
            self.figure(b)
        elif isinstance(b, Table):
            self.table(b)
        elif isinstance(b, PageBreak):
            self.pending_break = True
            return
        elif isinstance(b, Abstract):
            self.abstract(b)
        elif isinstance(b, Simple):
            getattr(self, "simple_" + b.kind)()
        else:
            raise TypeError(b)
        self.prev_heading = 0

    def heading(self, h: Heading, style: str | None = None) -> None:
        style = style or ("Heading 1" if h.level == 1 else "Heading 2")
        before = None
        if h.level == 2 and self.prev_heading == 1:
            before = 1.0       # LaTeX does not add the two skips of consecutive headings
        p = self.para(style, before=before)
        size = 14.5 if h.level == 1 else 12.0
        if h.number:
            pos = text_width(h.number, size, bold=True) + size * 1.0
            p.add_run(h.number + "\t")
            pf = p.paragraph_format
            pf.tab_stops.add_tab_stop(Pt(pos))
            pf.left_indent = Pt(pos)
            pf.first_line_indent = Pt(-pos)
        self.inlines(p, h.title)
        self.prev_heading = h.level

    def paragraph(self, b: Para, nxt, style: str = "Normal", first_indent: float = PARINDENT) -> None:
        kw = {}
        if b.runin is not None:
            kw["before"] = 15.0
        if b.cont:
            kw["before"] = 0.0
        if isinstance(nxt, Equation):
            kw["after"] = 0.0
            kw["keep"] = True
        if isinstance(nxt, ListBlock):
            kw["after"] = 2.2 + PARSKIP if style == "Normal" else 0
            kw["keep"] = True
        p = self.para(style, first=first_indent if b.indent else None, **kw)
        if b.runin is not None:
            self.inlines(p, b.runin, bold=True)
            p.add_run(" ")
        self.inlines(p, b.inlines)

    def equation(self, e: Equation, nxt) -> None:
        p = self.para("Equation")
        mp = mathconv.el("m:oMathPara")
        om = etree.SubElement(mp, mathconv.q("m:oMath"))
        arr = etree.SubElement(om, mathconv.q("m:eqArr"))
        pr = etree.SubElement(arr, mathconv.q("m:eqArrPr"))
        etree.SubElement(pr, mathconv.q("m:maxDist")).set(mathconv.q("m:val"), "1")
        for cells, number in e.rows:
            row = etree.SubElement(arr, mathconv.q("m:e"))
            for k, c in enumerate(cells):
                if k:
                    row.append(mathconv.run("&"))
                row.extend(self.conv.get(c, True))
            row.append(mathconv.run("#"))
            row.append(mathconv.run("(%s)" % number, normal=True))
        p._p.append(mp)
        if not isinstance(nxt, Para) or not nxt.cont:
            p.paragraph_format.space_after = Pt(7 + PARSKIP)

    def list_block(self, lb: ListBlock, nxt) -> None:
        num = self._new_num(90) if lb.ordered else self.bullet_num
        for k, item in enumerate(lb.items):
            for j, blk in enumerate(item):
                assert isinstance(blk, Para), blk
                last = k == len(lb.items) - 1 and j == len(item) - 1
                p = self.para("List Item", after=6.0 if last else None)
                if j == 0:
                    ppr = p._p.get_or_add_pPr()
                    npr = sub(ppr, "w:numPr")
                    sub(npr, "w:ilvl", val="0")
                    sub(npr, "w:numId", val=str(num))
                else:
                    p.paragraph_format.left_indent = Pt(17.6)
                self.inlines(p, blk.inlines)

    def caption(self, label: str, inlines: list, width: float, keep: bool, before=None, after=None,
                cap_frac=None) -> None:
        cap_w = cap_frac * self.body_w if cap_frac else 0.94 * TEXT_W
        side = (self.body_w - cap_w) / 2
        est = text_width(label + " ", SMALL, bold=True) + inline_width(inlines, SMALL)
        single = est < cap_w - 4
        if single:
            self.single_line_captions.append(label)
        p = self.para("Caption", align=CENTER if single else None, left=side, right=side, keep=keep,
                      before=before, after=after)
        r = p.add_run(label + " ")
        r.bold = True
        self.inlines(p, inlines)

    def figure(self, f: Figure) -> None:
        path, natural_w = self.figures[f.image]
        landscape = f.landscape
        if landscape:
            self._section(True)
        width = natural_w if f.width is None else f.width * self.body_w
        over = max(0.0, (width - self.body_w) / 2)     # wider than the text: centred overhang
        p = self.para("Figure", left=-over if over else None, right=-over if over else None,
                      before=0 if landscape else None)
        run = p.add_run()
        pic = run.add_picture(str(path), width=Emu(int(width * 12700)))
        self.pic_id += 1
        dp = run._r.find(".//" + qn("wp:docPr"))
        dp.set("id", str(1000 + self.pic_id))
        dp.set("name", "Figure %s" % f.number)
        dp.set("descr", "Figure %s" % f.number)
        self.caption("Figure %s:" % f.number, f.caption, width, keep=False, cap_frac=f.cap_frac,
                     after=0 if landscape else None)
        if landscape:
            self._section(False)
            # the figure page is centred vertically, as a float page is in the PDF
            body = self.doc.element.body
            sect = [e for e in body.iter(qn("w:sectPr"))][-2]
            for e in sect.findall(qn("w:vAlign")):
                sect.remove(e)
            va = OxmlElement("w:vAlign")
            va.set(qn("w:val"), "center")
            anchor = None
            for tag in ("w:noEndnote", "w:titlePg", "w:textDirection", "w:bidi", "w:rtlGutter", "w:docGrid",
                        "w:printerSettings"):
                anchor = sect.find(qn(tag))
                if anchor is not None:
                    break
            if anchor is not None:
                anchor.addprevious(va)
            else:
                sect.append(va)

    def _section(self, landscape: bool) -> None:
        sec = self.doc.add_section(WD_SECTION.NEW_PAGE)
        # python-docx puts the section break into a new empty paragraph. Move it
        # into the paragraph before it, so that no empty line can spill over.
        body = self.doc.element.body
        holder = [e for e in body if e.tag == qn("w:p")][-1]
        sect = holder.find(qn("w:pPr")).find(qn("w:sectPr"))
        assert sect is not None and not holder.findall(qn("w:r"))
        prev = holder.getprevious()
        if prev is not None and prev.tag == qn("w:p"):
            ppr = prev.find(qn("w:pPr"))
            if ppr is None:
                ppr = OxmlElement("w:pPr")
                prev.insert(0, ppr)
            ppr.append(sect)
            body.remove(holder)
        else:
            ppr = holder.find(qn("w:pPr"))
            sp = OxmlElement("w:spacing")
            for k, v in (("before", "0"), ("after", "0"), ("line", "20"), ("lineRule", "exact")):
                sp.set(qn("w:" + k), v)
            ppr.insert(0, sp)
        if landscape:
            sec.orientation = WD_ORIENT.LANDSCAPE
            sec.page_width, sec.page_height = Pt(792), Pt(612)
            self.body_w = 648.0
        else:
            sec.orientation = WD_ORIENT.PORTRAIT
            sec.page_width, sec.page_height = Pt(612), Pt(792)
            self.body_w = TEXT_W

    # -- tables --------------------------------------------------------------
    def table(self, t: Table) -> None:
        size = SMALL
        if t.caption is not None:
            self.caption("Table %s:" % t.number, t.caption, 0, keep=True, before=12, after=6)
        ncols = len(t.cols)
        tbl = self.doc.add_table(rows=len(t.rows), cols=ncols)
        tbl.alignment = WD_TABLE_ALIGNMENT.LEFT if t.long else WD_TABLE_ALIGNMENT.CENTER
        tblpr = tbl._tbl.tblPr
        for tag in ("w:tblStyle", "w:tblW", "w:tblLayout", "w:tblCellMar", "w:tblLook"):
            for e in tblpr.findall(qn(tag)):
                tblpr.remove(e)
        pad = t.tabcolsep
        # widths: fixed for p columns, estimated natural width otherwise
        nat = [0.0] * ncols
        for row in t.rows:
            c = 0
            for cell in row.cells:
                if cell.span == 1:
                    nat[c] = max(nat[c], inline_width(cell.inlines, size))
                c += cell.span
        widths, fixed = [], []
        for c, (al, wd) in enumerate(t.cols):
            lp = pad if (c > 0 or t.pad_left) else 0.0
            rp = pad if (c < ncols - 1 or t.pad_right) else 0.0
            if al == "p":
                widths.append(wd[0] * TEXT_W - wd[1] * 6.0 + lp + rp)
                fixed.append(True)
            else:
                widths.append(nat[c] * 1.04 + 1 + lp + rp)
                fixed.append(False)
        total = sum(widths)
        tblw = OxmlElement("w:tblW")
        if all(fixed):
            tblw.set(qn("w:w"), tw(total))
            tblw.set(qn("w:type"), "dxa")
        else:
            tblw.set(qn("w:w"), "0")
            tblw.set(qn("w:type"), "auto")
        tblpr.append(tblw)
        lay = OxmlElement("w:tblLayout")
        lay.set(qn("w:type"), "fixed" if all(fixed) else "autofit")
        tblpr.append(lay)
        mar = OxmlElement("w:tblCellMar")
        for side, v in (("top", 0), ("left", pad), ("bottom", 0), ("right", pad)):
            sub(mar, "w:" + side, w=tw(v), type="dxa")
        tblpr.append(mar)
        # order of the table properties as the schema wants it
        order = ["tblStyle", "tblpPr", "tblOverlap", "bidiVisual", "tblStyleRowBandSize",
                 "tblStyleColBandSize", "tblW", "jc", "tblCellSpacing", "tblInd", "tblBorders", "shd",
                 "tblLayout", "tblCellMar", "tblLook"]
        kids = sorted(list(tblpr), key=lambda e: order.index(etree.QName(e).localname))
        for k in kids:
            tblpr.remove(k)
            tblpr.append(k)
        grid = tbl._tbl.tblGrid
        for gc, w in zip(grid.findall(qn("w:gridCol")), widths):
            gc.set(qn("w:w"), tw(w))
        nrows = len(t.rows)
        last_header = max([i for i, r in enumerate(t.rows) if r.header], default=-1)
        for ri, row in enumerate(t.rows):
            tr = tbl.rows[ri]._tr
            trpr = tr.get_or_add_trPr()
            sub(trpr, "w:cantSplit")
            if row.header and t.long:
                sub(trpr, "w:tblHeader")
            rule_below = (ri == nrows - 1) or (ri + 1 < nrows and t.rows[ri + 1].rule_above is not None)
            top = {"top": 6, "mid": 4}.get(row.rule_above or "", 0)
            bottom = 6 if ri == nrows - 1 else 0
            if ri == last_header and ri + 1 < nrows and t.rows[ri + 1].rule_above == "mid":
                bottom = 4      # the rule under the header belongs to the header, so that it repeats
            if ri == last_header + 1 and last_header >= 0 and row.rule_above == "mid":
                top = 0
            c = 0
            cells = tbl.rows[ri].cells
            for cell in row.cells:
                wc = cells[c]
                if cell.span > 1:
                    wc = wc.merge(cells[c + cell.span - 1])
                tc = wc._tc
                tcpr = tc.get_or_add_tcPr()
                for e in tcpr.findall(qn("w:tcW")):
                    tcpr.remove(e)
                al, wd = t.cols[c]
                span_w = sum(widths[c:c + cell.span])
                tcw = OxmlElement("w:tcW")
                if all(fixed[c:c + cell.span]):
                    tcw.set(qn("w:w"), tw(span_w))
                    tcw.set(qn("w:type"), "dxa")
                else:
                    tcw.set(qn("w:w"), "0")
                    tcw.set(qn("w:type"), "auto")
                tcpr.insert(0, tcw)
                borders = sub(tcpr, "w:tcBorders")
                if top:
                    sub(borders, "w:top", val="single", sz=top, space="0", color="000000")
                if bottom:
                    sub(borders, "w:bottom", val="single", sz=bottom, space="0", color="000000")
                if not (al == "p" or (cell.span > 1 and t.long)):
                    sub(tcpr, "w:noWrap")
                m = sub(tcpr, "w:tcMar")
                sub(m, "w:top", w=tw((2.6 if row.rule_above else 0) + (5.0 if row.space_above else 0)),
                    type="dxa")
                if c == 0 and not t.pad_left:
                    sub(m, "w:left", w="0", type="dxa")
                sub(m, "w:bottom", w=tw(2.0 if rule_below else 0), type="dxa")
                if c + cell.span == ncols and not t.pad_right:
                    sub(m, "w:right", w="0", type="dxa")
                sub(tcpr, "w:vAlign", val="top")
                p = wc.paragraphs[0]
                p.style = self.doc.styles["Table Text"]
                align = cell.align or al
                p.alignment = {"l": LEFT, "p": LEFT, "r": RIGHT, "c": CENTER}[align]
                if (not t.long and ri < nrows - 1) or (t.long and (row.keep_next or row.header)):
                    p.paragraph_format.keep_with_next = True
                if t.note is not None and ri == nrows - 1:
                    p.paragraph_format.keep_with_next = True
                self.inlines(p, cell.inlines)
                for a, b_ in row.cmid_below:
                    if a == c + 1 and b_ == c + cell.span:
                        ppr = p._p.get_or_add_pPr()
                        bd = sub(ppr, "w:pBdr")
                        sub(bd, "w:bottom", val="single", sz="2", space="2", color="000000")
                        # keep the schema order: pBdr comes before spacing, ind and jc
                        ppr.remove(bd)
                        anchor = None
                        for tag in ("w:shd", "w:tabs", "w:suppressAutoHyphens", "w:kinsoku", "w:wordWrap",
                                    "w:spacing", "w:ind", "w:contextualSpacing", "w:jc", "w:rPr"):
                            anchor = ppr.find(qn(tag))
                            if anchor is not None:
                                break
                        if anchor is not None:
                            anchor.addprevious(bd)
                        else:
                            ppr.append(bd)
                c += cell.span
        if t.note is not None:
            p = self.para("Table Note")
            self.inlines(p, [Run(x.text, x.b, x.i, x.tt, x.sup, False) if isinstance(x, Run) else x
                             for x in t.note])
        self.pending_space = 14.0

    # -- front and back matter ----------------------------------------------
    def simple_title(self) -> None:
        assert self.r.author == "", "the report has no author; none is written"
        p = self.para("Title", before=41)
        self.inlines(p, [Run(x.text) if isinstance(x, Run) else x for x in self.r.title])
        p = self.para("Subtitle")
        self.inlines(p, self.r.subtitle)
        p = self.para("Date", before=48)
        p.add_run(self.r.date)

    def abstract(self, a: Abstract) -> None:
        p = self.para("Abstract Heading", before=30)
        p.add_run("Abstract")
        for blk in a.paras:
            assert isinstance(blk, Para)
            p = self.para("Abstract", first=14.6 if blk.indent else None)
            self.inlines(p, blk.inlines)

    def simple_toc(self) -> None:
        self.pending_break = True
        p = self.para("Heading Unlisted")
        p.add_run("Contents")
        p = self.para("toc 1")
        for kind, text in (("begin", None), (None, ' TOC \\o "1-2" \\h \\z '), ("separate", None),
                           ("t", "Table of contents: update this field in Word."), ("end", None)):
            r = p.add_run()
            if kind in ("begin", "separate", "end"):
                sub(r._r, "w:fldChar", fldCharType=kind)
            elif kind == "t":
                r.text = text
            else:
                it = sub(r._r, "w:instrText")
                it.text = text
                it.set(qn("xml:space"), "preserve")

    def simple_bibliography(self) -> None:
        if not self.r.bib_in_toc:
            p = self.para("Heading Unlisted")
            p.add_run("References")
        for k, (key, inl) in enumerate(self.bib, 1):
            p = self.para("Bibliography")
            p.add_run("\t[%d]\t" % k)
            self.inlines(p, inl)

    def save(self, path: Path) -> None:
        self.doc.save(str(path))

"""Checks of the Word version of the report against the LaTeX PDF.

    uv run --with python-docx --with lxml --with pillow python verify.py [docx] [pdf]

Defaults: work/final.docx (the file that build.py delivers) and
check/word_render.pdf (the same file rendered by Microsoft Word). The report
is written to check/verify_report.txt and printed. The checks:

  1. text equivalence of the Word rendering and ../tex/main.pdf (pdftotext);
  2. no LaTeX leftovers in the document, no empty captions, no pandoc warning;
  3. counts: equation, figure and table numbers, references, headings;
  4. table of contents stored in the file, with the page numbers of the
     Word rendering; nothing outside the margins; no blank page; no heading
     left alone at the foot of a page;
  5. document properties, comments, tracked changes, hidden text, banned words.
"""
from __future__ import annotations

import difflib
import re
import subprocess
import sys
import unicodedata
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
TEX = HERE.parent / "tex"
FIGS = HERE.parent / "figs"
sys.path.insert(0, str(HERE))
import texsrc  # noqa: E402

W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
M = "{http://schemas.openxmlformats.org/officeDocument/2006/math}"
TOKEN = re.compile(r"[^\W\d_]{2,}|\d+(?:\.\d+)?|[−+]")
out_lines: list[str] = []
problems: list[str] = []


def say(s: str = "") -> None:
    print(s)
    out_lines.append(s)


def problem(s: str) -> None:
    problems.append(s)
    say("  PROBLEM: " + s)


MATH_FONTS_TEX = ("NewTXMI", "NewTXBMI", "txmia", "txsy", "txex", "ntxsy", "ntxex", "txbmia", "txbsy")
MATH_FONTS_WORD = ("CambriaMath", "Cambria Math", "STIXTwoMath")


def pdf_tokens(pdf: Path, math_fonts: tuple, skip_pages: tuple = (), keep=(".", ",")) -> list[str]:
    """Words and numbers of a PDF in reading order, without the glyphs set in a math font.

    pdftohtml gives every piece of text with its font and position. Pieces in a
    math font are dropped (a decimal point or comma between digits is kept),
    pieces that touch are joined, page numbers are dropped.
    """
    from lxml import etree
    xml = subprocess.run(["pdftohtml", "-xml", "-i", "-stdout", str(pdf)], capture_output=True).stdout
    root = etree.fromstring(xml, etree.XMLParser(recover=True, huge_tree=True))
    fonts: dict = {}
    text = ""
    for page in root.iter("page"):
        fonts.update({f.get("id"): f.get("family", "") for f in page.iter("fontspec")})
        if int(page.get("number")) in skip_pages:
            continue
        ph = float(page.get("height"))
        pw = float(page.get("width"))
        chunks = []
        for t in page.iter("text"):
            txt = "".join(t.itertext())
            fam = fonts.get(t.get("font"), "")
            top, left, width, height = (float(t.get(k)) for k in ("top", "left", "width", "height"))
            if any(m in fam for m in math_fonts):
                if txt.strip() not in keep:
                    chunks.append((top, left, width, height, None))
                    continue
            if txt.strip() == page.get("number") and (top > ph * 0.90 or left > pw * 0.90 or left < pw * 0.10):
                continue                                  # the page number
            chunks.append((top, left, width, height, txt))
        prev = None
        first = True
        for top, left, width, height, txt in chunks:
            if txt is None:
                text += " "
                prev = None
                first = False
                continue
            if first:
                first = False
                if text.rstrip().endswith(("-", "\u2010", "\u00ad")):
                    text = text.rstrip()                  # a page that ends in a hyphen
                else:
                    text += " "
            elif prev is not None:
                ptop, pleft, pwidth, pheight = prev
                touching = abs(top - ptop) < 12 and -2 <= left - (pleft + pwidth) <= 1.5 and (
                    abs(height - pheight) < 2.5 or txt.strip() in (".", ",") or text[-1:] in (".", ","))
                if text.rstrip().endswith(("-", "\u2010", "\u00ad")) and top > ptop + 6:
                    text = text.rstrip()                  # a line that ends in a hyphen
                elif not touching:
                    text += " "
            text += txt
            prev = (top, left, width, height)
        text += " "
    t = unicodedata.normalize("NFKC", text)
    t = t.replace("\u00ad", "")
    t = re.sub(r"[-\u2010\u2011]", "", t)                 # hyphens inside words, on both sides
    t = t.replace("\u03bc", "\u00b5")
    t = re.sub("\u00b5\\s+(?=[A-Za-z])", "\u00b5", t)     # the micro sign and its unit letter
    return TOKEN.findall(t)


def figure_words() -> set:
    """Words that occur inside the figures (they are pictures in the Word file)."""
    ws: set = set()
    pdfs = list(FIGS.glob("*.pdf")) + list((HERE / "work" / "tikz").glob("*_standalone.pdf"))
    for p in pdfs:
        ws.update(pdf_tokens(p, ()))
    return ws


def math_words(root) -> set:
    """Words and numbers that the Word file holds inside its equations."""
    ws: set = set()

    def add(t):
        t = unicodedata.normalize("NFKC", t).replace("\u03bc", "\u00b5")
        t = re.sub(r"[-\u2010\u2011]", "", t)
        ws.update(TOKEN.findall(t))
        ws.update(re.findall(r"\d+", t))

    for parent in root.iter():
        if not parent.tag.startswith(M):
            continue
        buf = ""
        for ch in parent:
            if ch.tag == M + "r":
                one = "".join(x.text or "" for x in ch.iter(M + "t"))
                add(one)
                buf += one
            else:
                add(buf)
                buf = ""
        add(buf)
    return ws


def text_equivalence(word_pdf: Path, root) -> None:
    say("1. TEXT EQUIVALENCE (text of both PDFs with its fonts; glyphs in the math fonts are left out on")
    say("   both sides; ligatures, hyphenation and spacing normalised; tokens are words of two or more")
    say("   letters, numbers and signs)")
    # pages 2 and 3 hold the table of contents in both files; it is checked in step 4
    a = pdf_tokens(TEX / "main.pdf", MATH_FONTS_TEX, (2, 3), keep=(".", ",", "\u2212", "+"))
    b = pdf_tokens(word_pdf, MATH_FONTS_WORD, (2, 3))
    sm = difflib.SequenceMatcher(None, a, b, autojunk=False)
    only_a, only_b = [], []
    matched = 0
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            matched += i2 - i1
        else:
            if i2 > i1:
                only_a.append((i1, a[i1:i2]))
            if j2 > j1:
                only_b.append((j1, b[j1:j2]))
    # blocks that were moved (floats stand at other places in Word): pair them off
    pool_b = [(pos, list(seg)) for pos, seg in only_b]
    moved = 0
    rest_a = []

    def pair(pos, seg):
        nonlocal moved
        if len(seg) < 2:
            if seg:
                rest_a.append((pos, seg))
            return
        best = (0, None, 0, 0)
        for k, (bpos, cand) in enumerate(pool_b):
            if len(cand) <= best[0]:
                continue
            m = difflib.SequenceMatcher(None, seg, cand, autojunk=False).find_longest_match(
                0, len(seg), 0, len(cand))
            if m.size > best[0]:
                best = (m.size, k, m.a, m.b)
        size, k, ia, ib = best
        if size < 2:
            rest_a.append((pos, seg))
            return
        moved += size
        bpos, cand = pool_b[k]
        pool_b[k] = (bpos, cand[:ib])
        pool_b.append((bpos + ib + size, cand[ib + size:]))
        pair(pos, seg[:ia])
        pair(pos + ia + size, seg[ia + size:])

    for pos, seg in sorted(only_a, key=lambda x: -len(x[1])):
        pair(pos, list(seg))
    rest_b = [(pos, seg) for pos, seg in pool_b if seg]
    # single words left at the edges of moved blocks
    singles = 0
    pool_words: dict = {}
    for k, (bpos, cand) in enumerate(rest_b):
        for w in cand:
            pool_words.setdefault(w, []).append(k)
    used_b: dict = {}
    rest_a2 = []
    for pos, seg in rest_a:
        keep_seg = []
        for w in seg:
            if pool_words.get(w):
                k = pool_words[w].pop()
                used_b.setdefault(k, []).append(w)
                singles += 1
            else:
                keep_seg.append(w)
        if keep_seg:
            rest_a2.append((pos, keep_seg))
    rest_a = rest_a2
    rb = []
    for k, (bpos, cand) in enumerate(rest_b):
        cand = list(cand)
        for w in used_b.get(k, []):
            cand.remove(w)
        if cand:
            rb.append((bpos, cand))
    rest_b = rb
    figw = figure_words()
    mathw = math_words(root)
    n_fig = n_math = n_frag = 0
    real_a = []
    explained = []
    for pos, seg in sorted(rest_a):
        other = []
        nm = nf = 0
        for w in seg:
            if w in mathw or w in ("+", "\u2212") or any(
                    w[:k] in mathw and w[k:] in mathw for k in range(1, len(w))):
                nm += 1
            elif w in figw:
                nf += 1
            else:
                other.append(w)
        if other and len(seg) >= 10 and nf + nm >= 0.8 * len(seg) and all(len(w) <= 4 for w in other):
            n_frag += len(other)       # pieces of the rotated axis labels of a figure
            other = []
        n_math += nm
        n_fig += nf
        if other:
            real_a.append((pos, seg, other))
        else:
            explained.append((pos, seg))
    na = sum(len(o) for _, _, o in real_a)
    real_b = []
    n_bmath = 0
    for pos, seg in sorted(rest_b):
        other = [w for w in seg if w not in mathw]
        n_bmath += len(seg) - len(other)
        if other:
            real_b.append((pos, seg))
    nb = sum(len([w for w in s_ if w not in mathw]) for _, s_ in real_b)
    say("   tokens compared: %d in main.pdf, %d in the Word rendering" % (len(a), len(b)))
    say("   matched in the same order: %d; matched as moved blocks (floats stand elsewhere): %d,"
        % (matched, moved))
    say("     and %d single words at the edges of such blocks" % singles)
    say("   only in main.pdf: %d tokens of formulas (upright letters and digits, which main.pdf sets in" % n_math)
    say("     the text font; all of them occur in the equations of the Word file) and %d tokens of text" % n_fig)
    say("     inside the figures (pictures in the Word file), with %d fragments of rotated axis labels" % n_frag)
    say("   only in the Word rendering: %d tokens of units and words that stand inside equations" % n_bmath)
    say("   only in main.pdf, not explained: %d tokens; only in the Word rendering: %d tokens" % (na, nb))
    say("   --- only in main.pdf, not explained (position, words before, segment) ---")
    for pos, seg, other in real_a:
        say("     @%d ...%s | %s   [unexplained: %s]"
            % (pos, " ".join(a[max(0, pos - 4):pos]), " ".join(seg)[:200], " ".join(other)[:120]))
    say("   --- only in the Word rendering ---")
    for pos, seg in real_b:
        say("     @%d ...%s | %s" % (pos, " ".join(b[max(0, pos - 4):pos]), " ".join(seg)[:200]))
    (HERE / "check" / "text_diff_explained.txt").write_text(
        "Segments found only in main.pdf and explained as formula or figure text\n" +
        "\n".join("@%d ...%s | %s" % (pos, " ".join(a[max(0, pos - 3):pos]), " ".join(seg))
                  for pos, seg in explained) + "\n")
    if na or nb:
        problem("text differences: %d tokens only in main.pdf, %d only in the Word rendering" % (na, nb))


def doc_text(root) -> list[tuple[str, str]]:
    """(style, text) of every paragraph; math text included."""
    res = []
    for p in root.iter(W + "p"):
        st = p.find(W + "pPr/" + W + "pStyle")
        style = st.get(W + "val") if st is not None else "Normal"
        txt = ""
        for t in p.iter():
            if t.tag in (W + "t", M + "t"):
                txt += t.text or ""
            elif t.tag == W + "tab":
                txt += "\t"
        res.append((style, txt))
    return res


def leftovers(root, xml: str) -> None:
    say("2. NO LEFTOVERS")
    paras = doc_text(root)
    alltext = "\n".join(t for _, t in paras)
    pats = [(r"\\[a-zA-Z]+", "LaTeX command"), (r"\$", "dollar sign"), (r"\?\?", "unresolved reference"),
            (r"\[\?\]", "unresolved citation"), (r"[{}]", "brace"), (r"\b(?:sec|fig|tab|eq|app):[a-z0-9]+", "label"),
            (r"~", "tilde"), ("—", "em dash"), (r"VPHANTOM|Q\d{6}", "conversion marker")]
    for pat, name in pats:
        hits = re.findall(pat, alltext)
        say("   %-22s %d" % (name + ":", len(hits)))
        if hits:
            problem("%s found %d times, e.g. %r" % (name, len(hits), hits[:5]))
    empty = [t for s, t in paras if s == "Caption" and not re.match(r"(Figure|Table) [\dA-D]+\.\d+: \S", t)]
    say("   empty or malformed captions: %d" % len(empty))
    if empty:
        problem("captions: %r" % empty[:3])
    log = (HERE / "work" / "math" / "pandoc.log")
    warn = log.read_text().strip() if log.exists() else "(no log)"
    say("   pandoc messages in the math conversion: %s" % (warn or "none"))
    if warn:
        problem("pandoc warnings")


def counts(root, reader, bib_n: int) -> None:
    say("3. COUNTS AGAINST THE LATEX SOURCES (numbers from main.aux and main.toc)")
    eqs = []
    for arr in root.iter(M + "eqArr"):
        for e in arr.findall(M + "e"):
            txt = "".join(t.text or "" for t in e.iter(M + "t"))
            m = re.search(r"#\(([\dA-D]+\.\d+)\)$", txt)
            eqs.append(m.group(1) if m else "?")
    ok = eqs == reader.numbered["equation"]
    say("   numbered equations: %d in the document, %d expected, same numbers in the same order: %s"
        % (len(eqs), len(reader.numbered["equation"]), ok))
    if not ok:
        problem("equation numbers differ")
    paras = doc_text(root)
    for kind, name in (("figure", "Figure"), ("table", "Table")):
        got = [m.group(1) for s, t in paras if s == "Caption"
               for m in [re.match(name + r" ([\dA-D]+\.\d+):", t)] if m]
        exp = reader.numbered[kind]
        say("   %ss: %d captions, %d expected, same set: %s, each once: %s"
            % (name.lower(), len(got), len(exp), sorted(got) == sorted(exp), len(set(got)) == len(got)))
        if sorted(got) != sorted(exp):
            problem(name + " numbers differ")
    pics = len(list(root.iter("{http://schemas.openxmlformats.org/drawingml/2006/picture}pic")))
    tbls = len(list(root.iter(W + "tbl")))
    say("   pictures: %d (17 expected); Word tables: %d (18 numbered tables and the nomenclature)" % (pics, tbls))
    if pics != 17 or tbls != 19:
        problem("number of pictures or tables")
    refs = [t for s, t in paras if s == "Bibliography"]
    nums = [int(m.group(1)) for t in refs for m in [re.match(r"\s*\[(\d+)\]", t)] if m]
    say("   references: %d entries, numbered 1 to %d in order: %s (30 expected)"
        % (len(refs), bib_n, nums == list(range(1, bib_n + 1))))
    if nums != list(range(1, 31)):
        problem("reference list")
    heads = [(s, " ".join(t.replace("\t", " ").split())) for s, t in paras if s in ("Heading1", "Heading2")]
    exp = [(("Heading1" if h.level == 1 else "Heading2"),
            " ".join((((h.number + " ") if h.number else "") + "".join(
                x.text if isinstance(x, texsrc.Run) else "" for x in h.title)).split()))
           for h in reader.headings]
    say("   headings: %d in the document, %d in main.toc, same numbers and titles in order: %s"
        % (len(heads), len(exp), heads == exp))
    if heads != exp:
        problem("headings differ: %r" % [x for x in zip(heads, exp) if x[0] != x[1]][:3])
    alltext = "\n".join(t for _, t in paras)
    cites = re.findall(r"\[(\d+(?:[,–]\s?\d+)*)\]", alltext)
    say("   citations in the text: %d bracketed groups, none unresolved" % (len(cites) - len(refs)))


def tsv(pdf: Path):
    out = subprocess.run(["pdftotext", "-tsv", str(pdf), "-"], capture_output=True, text=True).stdout
    lines = []
    cur = None
    for ln in out.split("\n")[1:]:
        f = ln.split("\t")
        if len(f) < 12:
            continue
        if f[11] == "###LINE###":
            cur = dict(page=int(f[1]), x=float(f[6]), y=float(f[7]), w=float(f[8]), h=float(f[9]), words=[])
            lines.append(cur)
        elif f[0] == "5" and cur is not None:
            cur["words"].append(f[11])
    for ln in lines:
        ln["text"] = " ".join(ln["words"])
    return lines


def layout(root, word_pdf: Path, reader) -> None:
    say("4. TABLE OF CONTENTS AND LAYOUT OF THE WORD RENDERING")
    info = subprocess.run(["pdfinfo", "-l", "999", str(word_pdf)], capture_output=True, text=True).stdout
    npages = int(re.search(r"Pages:\s+(\d+)", info).group(1))
    sizes = {int(m.group(1)): (float(m.group(2)), float(m.group(3)))
             for m in re.finditer(r"Page\s+(\d+) size:\s+([\d.]+) x ([\d.]+)", info)}
    land = [p for p, (w, h) in sizes.items() if w > h]
    say("   pages: %d (main.pdf has 66); landscape pages: %s" % (npages, land))
    lines = tsv(word_pdf)
    # table of contents: stored entries against the pages where the headings are
    toc = []
    for p in root.iter(W + "p"):
        st = p.find(W + "pPr/" + W + "pStyle")
        if st is None or st.get(W + "val") not in ("TOC1", "TOC2", "toc1", "toc2"):
            continue
        txt = ""
        for t in p.iter():
            if t.tag == W + "t":
                txt += t.text or ""
            elif t.tag == W + "tab":
                txt += "\t"
        parts = [x for x in txt.split("\t") if x.strip()]
        if len(parts) >= 2 and parts[-1].strip().isdigit():
            toc.append((" ".join(" ".join(parts[:-1]).split()), int(parts[-1])))
    say("   table of contents entries stored in the file: %d (%d headings)" % (len(toc), len(reader.headings)))
    if len(toc) != len(reader.headings):
        problem("the table of contents is not complete")
    def norm(t):
        return " ".join(t.split())

    bad = 0
    title_lines = set()
    ordered = sorted([ln for ln in lines if ln["page"] > 3], key=lambda l: (l["page"], l["y"]))
    ptr = 0
    for title, page in toc:
        bare = re.sub(r"^[\dA-D](\.\d+)? ", "", title)
        found = None
        for k in range(ptr, len(ordered)):
            t = norm(ordered[k]["text"])
            if len(t) >= 6 and (t in (title, bare) or ((title.startswith(t) or bare.startswith(t))
                                                      and len(t) > 0.5 * len(bare))):
                found = ordered[k]["page"]
                title_lines.add((found, round(ordered[k]["y"])))
                ptr = k + 1
                break
        if found != page:
            bad += 1
            say("     entry %r: stored page %s, heading found on page %s" % (title, page, found))
    say("   entries whose page number differs from the page of the heading: %d of %d" % (bad, len(toc)))
    if bad:
        problem("table of contents page numbers")
    # the table of contents as Word renders it (pages 2 and 3)
    rows: dict = {}
    for ln in lines:
        if ln["page"] in (2, 3):
            rows.setdefault((ln["page"], round(ln["y"] / 4.0)), []).append(ln)
    rendered = []
    for key in sorted(rows):
        parts = sorted(rows[key], key=lambda l: l["x"])
        txt = norm(" ".join(l["text"] for l in parts))
        txt = norm(re.sub(r"\.{3,}", " ", txt))
        rendered.append(txt)
    shown = 0
    for title, page in toc:
        if any(r == "%s %d" % (title, page) for r in rendered):
            shown += 1
        else:
            say("     not found in the rendered contents: %r page %d" % (title, page))
    say("   entries shown on pages 2 and 3 of the rendering with title and page number: %d of %d"
        % (shown, len(toc)))
    if shown != len(toc):
        problem("rendered table of contents")
    # margins
    out = []
    for ln in lines:
        pw, ph = sizes.get(ln["page"], (612, 792))
        if ln["page"] in land:
            pw, ph = max(pw, ph), min(pw, ph)
        if ln["x"] < 72 - 22 or ln["x"] + ln["w"] > pw - 72 + 22:
            out.append((ln["page"], round(ln["x"]), round(ln["x"] + ln["w"]), ln["text"][:50]))
        elif ln["y"] + ln["h"] > ph - 72 + 3 and not re.fullmatch(r"\d+", ln["text"]):
            out.append((ln["page"], "low", round(ln["y"] + ln["h"]), ln["text"][:50]))
    say("   text lines outside the margins (more than 22 pt, the overhang of the widest figure): %d" % len(out))
    for o in out[:20]:
        say("     %r" % (o,))
    if out:
        problem("content outside the margins")
    # blank pages and stranded headings
    per_page: dict[int, list] = {}
    for ln in lines:
        per_page.setdefault(ln["page"], []).append(ln)
    imgs = subprocess.run(["pdfimages", "-list", str(word_pdf)], capture_output=True, text=True).stdout
    img_pages = {int(l.split()[0]) for l in imgs.split("\n")[2:] if l.strip()}
    blank = [p for p in range(1, npages + 1) if len(per_page.get(p, [])) <= 1 and p not in img_pages]
    say("   blank pages: %s" % (blank or "none"))
    if blank:
        problem("blank pages")
    stranded = []
    for p, lns in per_page.items():
        body = [ln for ln in lns if not re.fullmatch(r"\d+", ln["text"])]
        if not body:
            continue
        last = max(body, key=lambda l: l["y"])
        if (p, round(last["y"])) in title_lines:
            stranded.append((p, last["text"][:40]))
    say("   headings that are the last line of a page: %s" % (stranded or "none"))
    if stranded:
        problem("stranded headings")
    fill = []
    for p in range(1, npages + 1):
        body = [ln for ln in per_page.get(p, []) if not re.fullmatch(r"\d+", ln["text"])]
        if body and p not in land:
            fill.append((p, max(ln["y"] + ln["h"] for ln in body)))
    short = [(p, int(round(720 - y))) for p, y in fill if 720 - y > 120]
    say("   pages whose text ends more than 120 pt above the bottom margin (page, pt; pages that end with a")
    say("   picture are measured to their last text line): %s" % short)


def properties(docx: Path, root, xml_all: dict) -> None:
    say("5. DOCUMENT PROPERTIES AND HIDDEN CONTENT")
    core = xml_all.get("docProps/core.xml", "")
    app = xml_all.get("docProps/app.xml", "")
    for tag in ("dc:creator", "cp:lastModifiedBy", "dc:title", "dc:description", "dc:subject", "cp:keywords",
                "cp:category"):
        m = re.search(r"<%s[^>]*>(.*?)</%s>" % (tag, tag), core, re.S)
        say("   %-20s %r" % (tag, m.group(1) if m else None))
        if m and m.group(1).strip() and tag != "dc:title":
            problem("property %s is set" % tag)
    for tag in ("Company", "Manager", "Application", "Template"):
        m = re.search(r"<%s>(.*?)</%s>" % (tag, tag), app, re.S)
        say("   %-20s %r" % (tag, m.group(1) if m else None))
        if m and m.group(1).strip() and tag in ("Company", "Manager"):
            problem("property %s is set" % tag)
    say("   custom properties part: %s" % ("docProps/custom.xml" in xml_all))
    if "docProps/custom.xml" in xml_all:
        problem("custom properties present")
    parts = sorted(xml_all)
    say("   comment parts: %s" % ([p for p in parts if "comment" in p.lower()] or "none"))
    doc = xml_all["word/document.xml"]
    for tag, name in (("w:ins ", "tracked insertions"), ("w:del ", "tracked deletions"),
                      ("w:vanish", "hidden text"), ("w:commentReference", "comment references"),
                      ("w:moveFrom", "tracked moves")):
        n = doc.count("<" + tag)
        say("   %-20s %d" % (name + ":", n))
        if n:
            problem(name)
    if [p for p in parts if "comment" in p.lower()]:
        c = "".join(xml_all[p] for p in parts if "comment" in p.lower())
        if "<w:comment " in c:
            problem("comments present")
    banned = ["pandoc", "python-docx", "Pouyan",
              "Jahangiri", "pouyan", "Generated", "generated by", "assistant"]
    for wd in banned:
        hits = [p for p in parts if wd in xml_all[p]]
        if hits:
            problem("the word %r occurs in %s" % (wd, hits))
    say("   words that must not occur in any part of the file (%s): checked in %d parts"
        % (", ".join(banned), len(parts)))
    alltext = "\n".join(t for _, t in doc_text(root))
    say("   author line in the title block: %s" % ("none" if "November 2026" in alltext else "?"))


def main() -> None:
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    docx = Path(args[0]) if args else HERE / "work" / "final.docx"
    word_pdf = Path(args[1]) if len(args) > 1 else HERE / "check" / "word_render.pdf"
    from lxml import etree
    z = zipfile.ZipFile(docx)
    xml_all = {}
    for n in z.namelist():
        if n.endswith((".xml", ".rels")):
            xml_all[n] = z.read(n).decode("utf-8", "replace")
    root = etree.fromstring(z.read("word/document.xml"))
    reader = texsrc.Reader(TEX, HERE / "work", lambda s: None)
    say("VERIFICATION of %s" % docx)
    say("against %s and the Word rendering %s" % (TEX / "main.pdf", word_pdf))
    say()
    text_equivalence(word_pdf, root)
    say()
    leftovers(root, xml_all["word/document.xml"])
    say()
    counts(root, reader, 30)
    say()
    layout(root, word_pdf, reader)
    say()
    properties(docx, root, xml_all)
    say()
    say("PROBLEMS: %d" % len(problems))
    for p in problems:
        say("  - " + p)
    (HERE / "check" / "verify_report.txt").write_text("\n".join(out_lines) + "\n")


if __name__ == "__main__":
    main()

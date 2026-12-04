"""Builds the Word version of the report from its LaTeX sources.

One command, run in this folder (report/docx):

    uv run --with python-docx --with lxml --with pillow python build.py

It reads ../tex (main.tex and the files it inputs, main.aux, main.toc,
main.bbl) and ../figs, and writes ../bubble_pinn_report.docx. Nothing under
../tex or ../figs is changed. The LaTeX report must have been compiled, so
that main.aux, main.toc and main.bbl are current.

Steps: read the sources; let LaTeX resolve every cross-reference and citation
(probe document in work/probe); convert all formulas to Word equations with
pandoc (tools/pandoc-*/bin/pandoc); compile the three TikZ figures to images
(cached in cache/); write the .docx; let Microsoft Word update the table of
contents and save; remove personal data from the document properties; let
Word render the result to check/word_render.pdf; run the checks of verify.py.

Options:
    --no-word     stop after writing the .docx (no table of contents update)
    --no-verify   skip the checks
"""
from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
TEX = HERE.parent / "tex"
FIGS = HERE.parent / "figs"
WORK = HERE / "work"
CACHE = HERE / "cache"
CHECK = HERE / "check"
OUT = HERE.parent / "bubble_pinn_report.docx"
STAGE = WORK / "stage.docx"
LOG = HERE / "build.log"

sys.path.insert(0, str(HERE))
import docxwriter  # noqa: E402
import mathconv  # noqa: E402
import texsrc  # noqa: E402
from texsrc import (Abstract, Equation, Figure, Heading, ListBlock, Math, Para, Table)  # noqa: E402

_log_lines: list[str] = []


def log(msg: str) -> None:
    print(msg, flush=True)
    _log_lines.append(msg)


def find_pandoc() -> str:
    cands = sorted(HERE.glob("tools/pandoc-*/bin/pandoc"))
    if cands:
        return str(cands[-1])
    p = shutil.which("pandoc")
    if p:
        return p
    raise SystemExit("pandoc not found: unpack the official macOS release into docx/tools/")


def collect_math(reader) -> set:
    items: set = set()

    def inl(lst):
        for x in lst or []:
            if isinstance(x, Math):
                items.add((x.tex, False))

    def walk(blocks):
        for b in blocks:
            if isinstance(b, Para):
                inl(b.inlines)
                inl(b.runin)
            elif isinstance(b, Heading):
                inl(b.title)
            elif isinstance(b, Equation):
                for cells, _ in b.rows:
                    for c in cells:
                        items.add((c, True))
            elif isinstance(b, ListBlock):
                for it in b.items:
                    walk(it)
            elif isinstance(b, Figure):
                inl(b.caption)
            elif isinstance(b, Table):
                inl(b.caption)
                inl(b.note)
                for r in b.rows:
                    for c in r.cells:
                        inl(c.inlines)
            elif isinstance(b, Abstract):
                walk(b.paras)

    walk(reader.blocks)
    inl(reader.title)
    inl(reader.subtitle)
    return items


def prepare_figures(reader) -> dict:
    """Image file and natural width (points) of every figure."""
    out = {}
    CACHE.mkdir(exist_ok=True)
    main = (TEX / "main.tex").read_text()
    pre = main[main.index("\\usepackage[T1]"):main.index("\\title{")]
    pre = pre.replace("\\usepackage[margin=1in]{geometry}", "")

    def walk(blocks):
        for b in blocks:
            if isinstance(b, Figure):
                yield b

    for f in walk(reader.blocks):
        if not f.tikz:
            png = FIGS / (f.image + ".png")
            if not png.exists():
                raise SystemExit("missing figure " + str(png))
            out[f.image] = (png, None)
            continue
        src = (TEX / (f.image + ".tex")).read_text()
        # numbers of the labels that the figure refers to are part of the cache key
        used = re.findall(r"\\(?:eqref|ref|cref|Cref)\{([^}]*)\}", src)
        nums = ";".join("%s=%s" % (k, reader.refs.labels.get(k)) for k in used)
        key = hashlib.sha1((pre + src + nums).encode()).hexdigest()[:12]
        png = CACHE / ("%s_%s.png" % (f.image, key))
        meta = CACHE / ("%s_%s.json" % (f.image, key))
        if not (png.exists() and meta.exists()):
            d = WORK / "tikz"
            d.mkdir(parents=True, exist_ok=True)
            (d / (f.image + ".tex")).write_text(src)
            (d / (f.image + "_standalone.tex")).write_text(
                "\\documentclass[11pt,border=0pt]{standalone}\n" + pre +
                "\\begin{document}\n\\input{%s}\n\\end{document}\n" % f.image)
            # the labels of the report, so that references inside the figure resolve
            (d / (f.image + "_standalone.aux")).write_text((TEX / "main.aux").read_text())
            r = subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error",
                                f.image + "_standalone.tex"], cwd=d, capture_output=True, text=True)
            if r.returncode != 0:
                raise SystemExit("TikZ figure %s did not compile:\n%s" % (f.image, r.stdout[-3000:]))
            if "undefined references" in r.stdout or "Reference `" in r.stdout:
                raise SystemExit("TikZ figure %s has unresolved references" % f.image)
            pdf = d / (f.image + "_standalone.pdf")
            info = subprocess.run(["pdfinfo", str(pdf)], capture_output=True, text=True).stdout
            m = re.search(r"Page size:\s+([\d.]+) x ([\d.]+) pts", info)
            subprocess.run(["pdftoppm", "-r", "600", "-png", "-singlefile", str(pdf),
                            str(png.with_suffix(""))], check=True)
            meta.write_text(json.dumps({"width": float(m.group(1)), "height": float(m.group(2))}))
            log("figure %s compiled: %s x %s pt" % (f.image, m.group(1), m.group(2)))
        out[f.image] = (png, json.loads(meta.read_text())["width"])
    return out


# --------------------------------------------------------------------------
# Microsoft Word
# --------------------------------------------------------------------------
WORD_SCRIPT = HERE / "word_render.applescript"


def word(docx: Path, pdf: Path | None, update: bool) -> None:
    if pdf:
        pdf.write_bytes(b"")
    args = ["osascript", str(WORD_SCRIPT), str(docx), str(pdf) if pdf else "-", "update" if update else "keep"]
    try:
        r = subprocess.run(args, capture_output=True, text=True, timeout=900)
    except subprocess.TimeoutExpired:
        raise SystemExit("Microsoft Word did not answer within 15 minutes (a dialog may be open).")
    if r.returncode != 0 or "ok" not in r.stdout:
        raise SystemExit("Microsoft Word automation failed:\n" + r.stdout + r.stderr)
    log("word: " + r.stdout.strip())


def scrub_properties(src: Path, dst: Path, title: str) -> None:
    """Rewrites the document properties without any personal or tool name."""
    core = ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'
            '<cp:coreProperties xmlns:cp="http://schemas.openxmlformats.org/package/2006/metadata/core-properties" '
            'xmlns:dc="http://purl.org/dc/elements/1.1/" xmlns:dcterms="http://purl.org/dc/terms/" '
            'xmlns:dcmitype="http://purl.org/dc/dcmitype/" xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance">'
            "<dc:title>%s</dc:title><dc:creator></dc:creator><cp:lastModifiedBy></cp:lastModifiedBy>"
            "</cp:coreProperties>" % title.replace("&", "&amp;").replace("<", "&lt;"))
    tmp = dst.with_suffix(".tmp")
    with zipfile.ZipFile(src) as zi, zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as zo:
        for item in zi.infolist():
            data = zi.read(item.filename)
            if item.filename == "docProps/core.xml":
                data = core.encode("utf-8")
            elif item.filename == "docProps/app.xml":
                s = data.decode("utf-8")
                for tag in ("Company", "Manager", "HyperlinkBase", "Template"):
                    s = re.sub(r"<%s>.*?</%s>" % (tag, tag), "<%s></%s>" % (tag, tag), s, flags=re.S)
                data = s.encode("utf-8")
            zo.writestr(item, data)
    tmp.replace(dst)


def toc_entries(docx: Path) -> int:
    """Number of entries that the table of contents field holds as stored text."""
    xml = zipfile.ZipFile(docx).read("word/document.xml").decode("utf-8")
    n = 0
    for p in re.findall(r"<w:p[ >].*?</w:p>", xml, re.S):
        if re.search(r'<w:pStyle w:val="(TOC|toc)[12]"', p) and "PAGEREF" in p and re.search(r"<w:t[ >]", p):
            n += 1
    return n


def deliver(final: Path) -> None:
    """Copies the finished file to its place, unless Word has that file open."""
    lock = OUT.with_name("~$" + OUT.name[2:])
    if lock.exists():
        alt = OUT.with_name(OUT.stem + ".new.docx")
        shutil.copyfile(final, alt)
        log("NOT DELIVERED: %s is open in Word (lock file %s). The new file is %s"
            % (OUT.name, lock.name, alt))
        return
    tmp = OUT.with_name(OUT.name + ".part")
    shutil.copyfile(final, tmp)
    tmp.replace(OUT)
    log("written: %s" % OUT)


def main() -> None:
    t0 = time.time()
    no_word = "--no-word" in sys.argv
    WORK.mkdir(exist_ok=True)
    CHECK.mkdir(exist_ok=True)
    reader = texsrc.Reader(TEX, WORK, log)
    log("source: %d blocks, %d headings, equations %d, figures %d, tables %d"
        % (len(reader.blocks), len(reader.headings), len(reader.numbered["equation"]),
           len(reader.numbered["figure"]), len(reader.numbered["table"])))
    bib = texsrc.read_bbl(TEX / "main.bbl", reader.inl)
    for k, (key, _) in enumerate(bib, 1):
        assert reader.refs.bibnum[key] == k, key
    log("references: %d entries" % len(bib))
    conv = mathconv.MathConverter(find_pandoc(), reader.macros(), WORK, log)
    items = collect_math(reader)
    for _, inl in bib:
        for x in inl:
            if isinstance(x, Math):
                items.add((x.tex, False))
    conv.convert_all(items)
    figures = prepare_figures(reader)
    placement_file = HERE / "float_placement.json"
    placement = json.loads(placement_file.read_text()) if placement_file.exists() else {}
    w = docxwriter.Writer(reader, conv, figures, bib, placement, log)
    w.write(reader.blocks)
    w.save(STAGE)
    log("captions set on one line (centred): " + ", ".join(w.single_line_captions))
    title = "".join(x.text for x in reader.title if isinstance(x, texsrc.Run))
    if no_word:
        log("written without Word (table of contents not filled, not delivered): %s" % STAGE)
    else:
        final = WORK / "final.docx"
        word(STAGE, None, True)
        scrub_properties(STAGE, final, title)
        n_toc = toc_entries(final)
        log("table of contents: %d entries stored in the file, %d headings expected"
            % (n_toc, len(reader.headings)))
        if n_toc != len(reader.headings):
            raise SystemExit("the table of contents was not filled by Word")
        word(final, CHECK / "word_render.pdf", False)
        deliver(final)
    log("build time %.0f s" % (time.time() - t0))
    LOG.write_text("\n".join(_log_lines) + "\n")
    if not no_word and "--no-verify" not in sys.argv:
        import verify
        verify.main()


if __name__ == "__main__":
    main()

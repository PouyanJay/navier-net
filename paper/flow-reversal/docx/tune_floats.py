"""Chooses where the figures and tables stand, so that pages are filled.

    uv run --with python-docx --with lxml --with pillow python tune_floats.py [--fresh]

In the PDF, LaTeX moves a figure or table that does not fit to the top of the
next page and fills the page with the text that follows. Word keeps a picture
or a table where it is written, so a float that does not fit leaves the rest
of the page empty. This script finds such pages in the Word rendering and
moves the float down, one place at a time (see docxwriter._place_floats for
what a place is), until the page before it is filled. The result is written
to float_placement.json, which build.py reads. Each trial is a full build with
Microsoft Word, so the script takes some minutes.

Run it again after changes of the text that move the page breaks noticeably.
With --fresh the search starts from the order of the LaTeX source.
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import build  # noqa: E402
import texsrc  # noqa: E402
import verify  # noqa: E402

PLACEMENT = HERE / "float_placement.json"
PDF = HERE / "check" / "word_render.pdf"
THRESHOLD = 50.0     # points of empty page that are accepted
MAX_SHIFT = 9


def run_build() -> None:
    r = subprocess.run([sys.executable, str(HERE / "build.py"), "--no-verify"], capture_output=True, text=True)
    if r.returncode != 0:
        raise SystemExit("build failed:\n" + r.stdout[-2000:] + r.stderr[-2000:])


def figure_heights(reader) -> dict:
    from PIL import Image
    figs = build.prepare_figures(reader)
    out = {}
    for b in reader.blocks:
        if isinstance(b, texsrc.Figure):
            path, natural = figs[b.image]
            with Image.open(path) as im:
                aspect = im.height / im.width
            body = 648.0 if b.landscape else 468.0
            width = natural if b.width is None else b.width * body
            out["fig:" + b.number] = width * aspect
    return out


def analyse(order: list, heights: dict, landscape_id: str | None):
    """For every float: (page, leads its page, empty points at the foot of the page before)."""
    lines = verify.tsv(PDF)
    info = subprocess.run(["pdfinfo", "-l", "999", str(PDF)], capture_output=True, text=True).stdout
    land = {int(m.group(1)) for m in re.finditer(r"Page\s+(\d+) size:\s+([\d.]+) x ([\d.]+)", info)
            if float(m.group(2)) > float(m.group(3))}
    pages: dict = {}
    for ln in lines:
        if re.fullmatch(r"\d+", ln["text"].strip()) and ln["y"] > 700:
            continue
        pages.setdefault(ln["page"], []).append(ln)

    def foot_gap(p):
        if p not in pages or p in land:
            return 0.0
        return 720.0 - max(ln["y"] + ln["h"] for ln in pages[p])

    res = {}
    for fid in order:
        kind, num = fid.split(":")
        label = ("Figure " if kind == "fig" else "Table ") + num + ":"
        hit = None
        for p in sorted(pages):
            if p <= 3:
                continue
            for ln in pages[p]:
                if ln["text"].startswith(label):
                    hit = (p, ln["y"])
                    break
            if hit:
                break
        if hit is None:
            raise SystemExit("caption of %s not found in the rendering" % fid)
        p, y = hit
        top = y - 2 if kind == "tab" else y - heights[fid] - 8
        leads = fid == landscape_id or not any(ln["y"] + ln["h"] < top - 2 for ln in pages[p])
        res[fid] = (p, leads, foot_gap(p - 1))
    return res


def main() -> None:
    reader = texsrc.Reader(build.TEX, build.WORK, lambda s: None)
    heights = figure_heights(reader)
    order, landscape_id = [], None
    for b in reader.blocks:
        if isinstance(b, texsrc.Figure):
            order.append("fig:" + b.number)
            if b.landscape:
                landscape_id = "fig:" + b.number
        elif isinstance(b, texsrc.Table) and not b.long:
            order.append("tab:" + b.number)
    placement = {} if "--fresh" in sys.argv or not PLACEMENT.exists() else json.loads(PLACEMENT.read_text())

    def save_and_build():
        clean = {k: v for k, v in placement.items() if v}
        PLACEMENT.write_text(json.dumps(clean, indent=1) + "\n")
        run_build()

    def empty(fid):
        page, leads, gap = analyse(order, heights, landscape_id)[fid]
        return (gap if leads else 0.0), page

    save_and_build()
    for fid in order:
        start = int(placement.get(fid, 0))
        gap, page = empty(fid)
        if gap <= THRESHOLD:
            continue
        print("%s leads page %d, %.0f pt empty on the page before" % (fid, page, gap), flush=True)
        tried = {start: gap}
        for direction in (1, -1):
            shift, same = start, 0
            while abs(shift - start) < (MAX_SHIFT if direction > 0 else 5):
                shift += direction
                placement[fid] = shift
                save_and_build()
                g, page = empty(fid)
                print("   shift %+d: page %d, %.0f pt empty" % (shift, page, g), flush=True)
                same = same + 1 if round(g) == round(tried[shift - direction]) else 0
                tried[shift] = g
                if g <= THRESHOLD or same >= 2:
                    break
            if min(tried.values()) <= THRESHOLD:
                break
        best = min(tried, key=lambda k: (round(tried[k] / 12.0), abs(k)))
        print("   %s set to %+d (%.0f pt empty)" % (fid, best, tried[best]), flush=True)
        if placement.get(fid, 0) != best:
            placement[fid] = best
            save_and_build()
    placement = {k: v for k, v in placement.items() if v}
    PLACEMENT.write_text(json.dumps(placement, indent=1) + "\n")
    state = analyse(order, heights, landscape_id)
    print("final placement:", json.dumps(placement))
    for fid in order:
        page, leads, gap = state[fid]
        if leads and gap > THRESHOLD:
            print("   remaining: %s leads page %d, %.0f pt empty on the page before" % (fid, page, gap))


if __name__ == "__main__":
    main()

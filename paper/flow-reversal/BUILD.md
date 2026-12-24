# Build record

The built files are not in the repository; this records how they were made and what they were.

## Tools

| Tool | Version |
|---|---|
| TeX Live (pdfTeX 3.141592653-2.6-1.40.29) | 2026 |
| latexmk | 4.88 |
| Python | 3.12.13 (torch 2.13.0, numpy 2.5.1, scipy 1.18.0, matplotlib 3.11.1, hydra-core 1.3.4, omegaconf 2.3.1) |
| uv | 0.11.17 |
| pandoc (for the Word build) | 3.6.4, arm64 |
| Node.js (for the slides' export) | 25.9.0 |
| Modal client (for the run) | 1.6.1 |

## Commands

| What | Command, from its folder |
|---|---|
| Report | `tex/`: `latexmk -pdf main.tex` |
| Supplementary Information sources | `article/`: `python3 make_si.py` (reads `../tex`) |
| Article | `article/`: `latexmk -pdf article.tex` |
| Word version of the report | `docx/`: `uv run --with python-docx --with lxml --with pillow python build.py` (after the report is compiled; pandoc from `docx/tools/pandoc-3.6.4-arm64`, not in the repository) |
| Slides | `slides/build/`: `python3 build.py` |
| Pinch-off note | `studies/pinch-off/`: `latexmk -pdf pinchoff_note.tex` |

## Built files

| File | Built | Pages | Size (bytes) | sha256 |
|---|---|---|---|---|
| `tex/main.pdf` (the report) | 2026-11-24 | 66 | 8071235 | `fc4a47cda6675d464c585598d63c18653548d01979a6d59eb99cf0db0c0bc8b9` |
| `bubble_pinn_report.docx` (the report in Word) | 2026-11-24 | | 8496247 | `4dd26462a4ca55e370b81db91a1ae249f84f91d89f8de8b5541e1319a4ba526e` |
| `article/article.pdf` (the article and its Supplementary Information) | 2026-12-06 | 96 | 14139858 | `04335f8be640b8bcd9137125294efbec5e8adb1254fdd89efeca1977dd76a457` |
| `studies/pinch-off/pinchoff_note.pdf` | 2026-12-19 | 4 | 314870 | `bd80136cc19c06ea179a6c71a28f3dc123ccc788e7f8bbf81afae201d2b2b85a` |

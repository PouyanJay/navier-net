# The paper: hidden flow reversal around a growing confined bubble

The reconstruction of one recorded event of FC-72 boiling in a 300 × 150 µm channel, from the run
`ghost15-15-s0` (`results/ghost15-15-s0`, made with the code at commit `5286279`). It comes in two
forms that share their figures and evidence: the full report and the article with its
Supplementary Information.

| Folder | What it holds |
|---|---|
| `tex/` | The report: `main.tex` and the section files it inputs, `refs.bib` |
| `article/` | The article: `article.tex` (master), `main_text.tex`, the Supplementary Information (`si_master.tex` and `si_*.tex`, made from the report's sections by `make_si.py`), the control-volume note and its tables |
| `figs/` | Every figure, as PDF and PNG |
| `scripts/` | The scripts that compute the evidence from the run and draw the figures |
| `evidence/` | The numbers the text quotes, with `LEDGER.md` saying where each comes from |
| `docx/` | The Word build of the report |
| `slides/` | The talk: the generator (`build/`), its assets, the 3D view (`page3d/`) and the deck as edited (`live/`, `compact/`) |

How each is built, with the tools' versions and the built files' sizes and hashes, is in
`BUILD.md`. The built PDFs and Word files are not in the repository.

The scripts run from the repository's root (`.venv/bin/python paper/flow-reversal/scripts/<script>.py`)
and read the processed data and the run's saves, `studies/drain-loss/ghost15/step<N>/ckpt_step<N>.pt`.
Neither is in the repository; their sha256 are in `results/README.md`.

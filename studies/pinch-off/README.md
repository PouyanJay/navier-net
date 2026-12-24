# Pinch-off

Reads the bubble's later life from the traced outlines alone: the body thins at a neck while the
head keeps growing, and the backflow beside the head is the liquid that feeds the neck.

| File | What it does |
|---|---|
| `neck.py` | The width of the bubble along the channel, frame by frame, and the neck's position |
| `feed.py` | The liquid flux through fixed sections, from the inflow and the vapour volume upstream |
| `pinch.py` | The neck's kinetics, the capillary trigger of van Steijn et al. (2009), and the liquid budget of the thinning body against the inflow; writes `pinch_output.txt` and `pinch.npz` |
| `fig_pinch.py`, `fig_outlines.py` | The two figures |
| `outline_table.json` | The outline's widths used by the note |
| `pinchoff_note.tex` | The note (4 pages; build with `latexmk -pdf pinchoff_note.tex`) |

Run from the repository's root; the scripts read `data/processed/Series-1-w300/outline.npz`.

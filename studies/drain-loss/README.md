# Drain-loss scratch scripts

Working scripts for the 2.5D drain loss (`model.depth_drain`, branch `feat/depth-drain` of
navier-net). They are not part of the repo: they hard-code paths and are meant to be run by hand.

This folder replaces a temp folder that the restart of 2026-11-19 cleared. Every script here was
rebuilt from the record of the earlier work.
All of them pass a syntax check. Only the `v2/` scripts have been run again since.

## `v2/`: the short training test of the corrected loss (current)

| File | What it does |
|---|---|
| `base_overrides.txt` | ghost11's recipe, as one line of overrides |
| `run_arm.sh` | continues ghost10's step-8000 save in chunks, keeping a save after each |
| `driver.sh`, `driver2.sh` | the two drivers of the first test (kept for the record) |
| `driver3.sh` | the rerun: all four arms to step 8,300, outlines and scores |
| `probe_eval.py` | scores saves: drain needed, edge error, rebuild overlap, momentum, per frame |
| `probe_shapes.py` | rebuilds each save's outline from its edge forces, root law in place |
| `probe_fig.py` | draws the rebuilt outlines over the real bubble |
| `log_compare.py` | compares the arms' logged values on identical training batches |
| `summary.py` | one table of every arm at every save, from the `eval_*.json` files |
| `sizes.py` | the new loss's two charges per frame on a saved model |

Arms: A = old loss, D = law only (price 0), B = price 5 Pa, C = price 20 Pa. Same seed, so the
batches are identical. A quarter of the usual sample points (the full recipe does not fit twice
in this Mac's memory).

## Top level: version 1 era (2026-11-16 to 2026-11-19)

`min_drain*.py`, `calibrate.py`, `check_*.py`, `solver_split_fig.py`, `midcheck*.py`,
`rebuild_shapes.py`, `shapes_fig.py`. They were written against version 1 of the loss
(`model.depth_drain_price`, a trained root curve under `depth_root.values`). The repo now holds
version 2, so most of them need small edits before they run again. Their inputs (ghost13's local
step-8000 save and audit, the copy of the version 1 code) were in the cleared folder and are gone;
ghost13's step-9000 save is still on the Modal volume.

## `ghost14_mid/`, `ghost14_final/`: the paid run ghost14-15-s0 (2026-11-19 to 2026-11-20)

ghost10's step 8,000 plus 4,000 steps with the drain loss (tolerance 5 um, price 20 Pa, easing 1);
overrides in `ghost14_overrides.txt`, Modal log in `ghost14_modal.log`. Each folder holds the scores
(`eval.json`, `eval.log`), the rebuilt outlines (`shapes_tol5.pkl`, `.log`) and the figures of the
step-10,000 save and of the finished run, both against ghost10's step 8,000 and ghost11.
`v2/probe_fig.py` takes `FRAMES=10` to leave frame 11 out.

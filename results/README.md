# Results

One folder per run, as the run wrote it under `outputs/`: the composed config and the overrides
(`.hydra/`), the log (`cli.log`), the scores (`metrics.json`, `audit.json`, `trajectory.json`,
`front_velocity.json`) and, where there is one, the report's data (`report/`). Only text files of
3 MB or less are here: no checkpoints, field arrays or figures.

Paths inside the files are as the runs wrote them, shortened: the repository's root is written `.`,
the home folder `~`, and a temporary folder `<scratch>`. Runs made on Modal start from
`/root/navier-net`.

## The paper's run

`ghost15-15-s0` is the run the paper reports (`paper/flow-reversal`), at step 12,000.
`ghost15-15-s0-step5000` is its first part, kept aside before the drained part was switched on.
`tests/test_paper_run.py` holds the default recipe to both saved configs.

The run was made in three launches on one H100 (steps 3,001 to 5,000, 5,001 to 7,000 and 7,001 to
12,000; the second was stopped at 7,125 and the third resumed from 7,000). Its warm-up, steps 1 to
3,000, was taken from `ghost8-15-s0`. The launch scripts, overrides and checks are in
`studies/drain-loss/ghost15/`.

The saves and the processed data are not in the repository. Each save was also kept as
`studies/drain-loss/ghost15/step<N>/ckpt_step<N>.pt`, which the paper's scripts read. Their sha256:

| File | Size (bytes) | sha256 |
|---|---|---|
| `outputs/ghost15-15-s0/checkpoints/ckpt.pt` (step 12,000) | 8103929 | `acb972c7291e2442d56fd7a046c54abbb4f72d7dff32d38b64d7081f6fda9540` |
| `studies/drain-loss/ghost15/step7000/ckpt_step7000.pt` (step 7,000) | 7994937 | `83c775959b3a28f57ea465726c24adff24b44a3ff4eb6bee5204976b7c5e9743` |
| `outputs/ghost15-15-s0-step5000/checkpoints/ckpt.pt` (step 5,000) | 7950523 | `4f849955130b265d3e463b7466b640555ece72bc88e4ed5530df71988d926aef` |
| `data/processed/Series-1-w300/tensors.npz` | 2463897 | `8d468945cf9bf0873ca845b4c7270ba198ffd65cdabb57437b5ec579f8fa8777` |
| `data/processed/Series-1-w300/outline.npz` | 89408 | `59ffb7e518f0c92d71600be3db062d1c36a76153f2884cb717d293266ed73eb3` |

## The runs, by family

| When | Runs | What they tried |
|---|---|---|
| August 2026 | `run-2026080*`, `highest_t`, `Series-1`, `nose-*`, `root-bench-*`, `pshape-*`, `film-*`, `capfree-*` | The first pipeline, the nose and root shapes, the film, the free cap and the pressure-driven shape |
| 14 to 23 October | `asym-probe-*`, `trust-*`, `wpf*`, `exp-sym-*`, `apex-*`, `scale-*`, `walls*` | The trusted-fields benchmark: walls, symmetry, the pressure jump, the energy loss |
| 25 to 30 October | `kin4`, `liq10`, `liq100`, `strict4`, `exact4`, `inert*`, `shear*`, `ylpoint`, `speed*`, `prof`, `prep-f8` | Exact continuity, zero shear, the liquid's inertia, the GPU's speed |
| 5 to 7 November | `fitted-a-*`, `thermal-a-*`, `ghost-smoke*`, `ghost1` to `ghost3` | The heaters fitted to the growth; the ghost start before the first image |
| 8 to 22 November | `ghost4` to `ghost15` | The outlet extension, the measured outline, the learned inflow and the drained part |

`_warmup/` holds the config of a cached warm-up. `logs/` holds the logs of local runs and of Modal
launches that sat beside the run folders, `scripts/` the two nose-check scripts of August.

Fifteen runs were only on the Modal volume `navier-net-outputs`; their small files were downloaded
from it: `ghost13-15-s0`, `ghost7-smoke`, `ghost8-smoke`, `inert9-s0`, `prof-s0`, `speeda100-s0`,
`speedfast-s0`, `speedh100-s0`, `trust-hk-s0`, `trust-nolap4-s0`, `trust-wpf-s0`, `trust-wpf-s2`,
`trust-wpf-timing`, `trust-wpf2-s1`, `trust-wpf2-s2`.

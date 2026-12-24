# ghost15-15-s0: the drain loss with the inflow free between 14 and 16 mL/h

Built 2026-11-21, not launched. One seed (0), H100 on Modal, code at commit a67c5b7
(feat/depth-drain: the drain's easing reads the learned inflow). The head law is not in it:
it is in `git stash` ("head law (model.depth_head_share) ...") and in
`../headlaw/worktree_backup/head_law_on_a67c5b7.patch`.

## Recipe

- Steps 0 to 3,000: the cached warm-up `_warmup/Series-1-w300/f2fb51c0a6816ae3` (ghost8's,
  reused by ghost10), already copied to `ghost15-15-s0/checkpoints/ckpt.pt` on the volume.
  It was fitted to the dataset file as it was before 2026-11-15 15:42; the runs now use the
  rewritten file, as ghost14 did on top of ghost10. The automatic cache misses for that
  reason and because `physics/mass_balance.py` gained the inflow curve.
- Part 1, steps 3,000 to 5,000: ghost10's settings plus `model.unsteady_inflow=true`,
  band 0.93333 to 1.06667 of 15 mL/h (`overrides_part1.txt`). No average-over-cycle limit:
  the band is narrower than its tolerance.
- Root-law check on the step-5,000 save (`get_step5000.sh`). ghost10 has no step-5,000 save on
  the volume, so the check is on ghost15's own save, against the law ghost14 held (fitted on
  ghost10's step 8,000: -244 Pa at the root tip, near 0 past 60 um).
- Part 2, steps 5,000 to 8,000, and part 3, 8,000 to 10,000: plus the drain (tolerance 5 um,
  price 20 Pa, easing 1) (`overrides_part2.txt`, `overrides_part3.txt`; exactly ghost14's settings
  plus the band and the instant grid).
- Step 8,000: `check8000.sh` (shapes from the 2D forces, drain in Pa, momentum, inflow, two
  figures, frames 1 to 10, against ghost14 at 10,000 and 12,000). Part 3 only if frame 10 is
  better and the rest is reasonable.

## Order

Times are for the speed-up code (about 0.78 s per step on the H100) plus each part's start-up and
its evaluate stage.

1. `launch_part1.sh`: steps 3,000 to 5,000, about 30 min
2. `get_step5000.sh`, look at the root law
3. `launch_part2.sh`: steps 5,000 to 8,000, about 40 min; the run stops there
4. `check8000.sh`: scores and figures against ghost14
5. `launch_part3.sh`: steps 8,000 to 10,000, about 30 min, only if the check is good

## Tests done before launch

- `smoke/`: 3 steps of part 1 from the warm-up save, then 2 of part 2 on the CPU with fewer
  points: both handoffs load (inflow curve fresh at 3,000; optimiser carried and root law
  fitted at the switch). A law fitted 5 physics steps in stays near -60 Pa along the whole
  tail, so the check at 5,000 matters.
- `dryrun/`: the step-8,000 scoring and figures run on arm J's save in place of ghost15.
- `inflow_curve.py` on arm J: 14.86 to 15.13 mL/h after 300 steps.

## Speed-up (2026-11-21, uncommitted in the repo)

The H100 step was 2.9 s, almost none of it the sample points. Measured with `speed/modal_profile.py`
(a few minutes on the H100, from ghost14's final save; results in `speed/gpu_h100*/`):

| code | s per step, H100 |
|---|---|
| before | 2.9 to 3.1 |
| `training.instant_grid` (solves of the liquid's potentials kept per instant) | 1.5 |
| + thermal source and growth closure batched over instants | 0.87 |
| + backward pass to the stepped parameters only | 0.78 |
| + weighted pixel draw off a prebuilt running sum | not re-timed (about 0.08 s less on the profile) |

Both parts now carry `training.instant_grid=2048` (4.9 us between grid instants; frames are 500 us
apart). Everything but the grid gives the same numbers as before (weights equal to 1e-7 after 4
steps, `speed/bw_before`, `speed/bw_after`). Arm K (`../v2/driver8.sh`) is arm F on the new code with
the grid, scored against arm F.

The first profile attempt hit its 30-minute limit with no output (cause not found; the reruns with
a 4-minute cap per pass worked).

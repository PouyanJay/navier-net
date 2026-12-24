#!/bin/zsh
# ghost15-15-s0, part 1: steps 3,000 to 5,000 on an H100, the 14 to 16 mL/h band, no drain.
# Starts from the cached warm-up (ghost8's and ghost10's, step 3,000) already copied to
# ghost15-15-s0/checkpoints/ckpt.pt on the volume. The launcher trains the steps left to
# training.steps=5000, runs the evaluate stage, and downloads the run to outputs/ghost15-15-s0.
# Then: get_step5000.sh (root-law check) before launch_part2.sh.
set -e
HERE=${0:A:h}; REPO=.
cd $REPO
[ -z "$(git status --porcelain src configs)" ] || { echo "src or configs has uncommitted changes; Modal uploads the tree as it is"; exit 1; }
DONE=$(modal volume ls navier-net-outputs ghost15-15-s0/checkpoints | grep -c ckpt.pt || true)
[ "$DONE" = 1 ] || { echo "ghost15-15-s0/checkpoints/ckpt.pt is missing on the volume"; exit 1; }
echo "commit $(git rev-parse --short HEAD)" > $HERE/part1_modal.log
nohup modal run --detach scripts/modal_bench.py --mode bench --seeds 0 --gpu H100 \
  --prefix ghost15-15 --overrides "$(cat $HERE/overrides_part1.txt)" >> $HERE/part1_modal.log 2>&1 &
echo "part 1 launched; log: $HERE/part1_modal.log"

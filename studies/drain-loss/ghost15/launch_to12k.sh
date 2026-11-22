#!/bin/zsh
# ghost15-15-s0: from the volume's latest save (step 7,000, after part 2 was cancelled at 7,125)
# to step 12,000 on an H100, part 2's settings. keep_saves.sh copies each 1,000-step save aside.
set -e
HERE=${0:A:h}; REPO=.
cd $REPO
[ -z "$(git status --porcelain src configs)" ] || { echo "src or configs has uncommitted changes; Modal uploads the tree as it is"; exit 1; }
[ -d outputs/ghost15-15-s0 ] && mv outputs/ghost15-15-s0 outputs/ghost15-15-s0-step5000
echo "commit $(git rev-parse --short HEAD)" > $HERE/to12k_modal.log
nohup modal run --detach scripts/modal_bench.py --mode bench --seeds 0 --gpu H100 \
  --prefix ghost15-15 --overrides "$(cat $HERE/overrides_to12k.txt)" >> $HERE/to12k_modal.log 2>&1 &
echo "launched; log: $HERE/to12k_modal.log"

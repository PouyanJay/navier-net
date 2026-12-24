#!/bin/zsh
# ghost15-15-s0, part 3: steps 8,000 to 10,000 on an H100, the same settings as part 2
# (the root law held since step 5,000). Run only after check8000.sh and the user's word.
set -e
HERE=${0:A:h}; REPO=.
cd $REPO
[ -z "$(git status --porcelain src configs)" ] || { echo "src or configs has uncommitted changes; Modal uploads the tree as it is"; exit 1; }
[ -f $HERE/step8000/eval.json ] || { echo "no step-8,000 check yet (check8000.sh)"; exit 1; }
# The launcher will not unpack over an existing folder: keep part 2's download beside it.
[ -d outputs/ghost15-15-s0 ] && mv outputs/ghost15-15-s0 outputs/ghost15-15-s0-step8000
echo "commit $(git rev-parse --short HEAD)" > $HERE/part3_modal.log
nohup modal run --detach scripts/modal_bench.py --mode bench --seeds 0 --gpu H100 \
  --prefix ghost15-15 --overrides "$(cat $HERE/overrides_part3.txt)" >> $HERE/part3_modal.log 2>&1 &
echo "part 3 launched; log: $HERE/part3_modal.log"

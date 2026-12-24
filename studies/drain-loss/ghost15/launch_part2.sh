#!/bin/zsh
# ghost15-15-s0, part 2: steps 5,000 to 8,000 on an H100, the band plus the drain loss
# (tolerance 5 um, price 20 Pa, easing 1, reading the learned inflow). The root law is fitted
# once at step 5,000 and held. Run only after get_step5000.sh and a look at its root law.
# It stops at step 8,000: check8000.sh, then launch_part3.sh (to 10,000) only if the check is good.
set -e
HERE=${0:A:h}; REPO=.
cd $REPO
[ -z "$(git status --porcelain src configs)" ] || { echo "src or configs has uncommitted changes; Modal uploads the tree as it is"; exit 1; }
STEP=$(.venv/bin/python -c "import json;print(json.load(open('$HERE/root_law_check.json'))['step'])" 2>/dev/null || echo none)
[ "$STEP" = 5000 ] || { echo "no root-law check on the step-5,000 save yet (get_step5000.sh)"; exit 1; }
# The launcher will not unpack over an existing folder: keep part 1's download beside it.
[ -d outputs/ghost15-15-s0 ] && mv outputs/ghost15-15-s0 outputs/ghost15-15-s0-step5000
echo "commit $(git rev-parse --short HEAD)" > $HERE/part2_modal.log
nohup modal run --detach scripts/modal_bench.py --mode bench --seeds 0 --gpu H100 \
  --prefix ghost15-15 --overrides "$(cat $HERE/overrides_part2.txt)" >> $HERE/part2_modal.log 2>&1 &
echo "part 2 launched; log: $HERE/part2_modal.log"

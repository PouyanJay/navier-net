#!/bin/zsh
# After the law-only and price-20 arms finish their 300 steps: bring the old-loss and price-5 arms to step 8,300 too, then score every arm at 8,200 and 8,300.
HERE=${0:A:h}; P=$HERE/probe; REPO=.
until grep -qE "arm done|failed" $P/D/train.log && grep -qE "arm done|failed" $P/C/train.log; do sleep 30; done
Q="training.n_coll=4864 training.n_bc=816"
DR="model.depth_drain=true model.depth_drain_tolerance_um=10.0"
$HERE/run_arm.sh A 2 100 ${=Q} &
$HERE/run_arm.sh B 2 100 ${=Q} ${=DR} model.depth_drain_price_Pa=5.0 &
wait
cd $REPO
for s in 8200 8300; do
  OMP_NUM_THREADS=4 .venv/bin/python $HERE/probe_eval.py $HERE/eval_$s.json $P/B/ckpt_step8100.pt \
    "A_old=$P/A/ckpt_step$s.pt=$P/A" "D_price0=$P/D/ckpt_step$s.pt=$P/D" "B_price5=$P/B/ckpt_step$s.pt=$P/B" "C_price20=$P/C/ckpt_step$s.pt=$P/C" > $HERE/eval_$s.log 2>&1
done
echo done > $P/all_done

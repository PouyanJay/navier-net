#!/bin/zsh
# Rerun of the short test after the restart of 2026-11-19 cleared the first one.
# Same arms, same seed, same quarter of the sample points, 300 steps from ghost10's step-8000 save.
# Two arms at a time (each holds about 8 GB): old loss and price 20 first (the two the figure draws),
# then their outlines, then price 5 and law only, then every arm scored at step 8,300.
HERE=${0:A:h}; P=$HERE/probe; REPO=.
G=$REPO/outputs/ghost10-15-s0/checkpoints/ckpt.pt
Q="training.n_coll=4864 training.n_bc=816"
DR="model.depth_drain=true model.depth_drain_tolerance_um=10.0"
mkdir -p $P

$HERE/run_arm.sh A 3 100 ${=Q} &
$HERE/run_arm.sh C 3 100 ${=Q} ${=DR} model.depth_drain_price_Pa=20.0 &
wait
# the start save is read with an arm's own config
mkdir -p $P/start && cp -R $P/A/.hydra $P/start/
cd $REPO
OMP_NUM_THREADS=6 .venv/bin/python $HERE/probe_shapes.py $HERE/shapes_8300_AC.pkl $P/C/ckpt_step8100.pt \
  "start=$G=$P/start" "A_old=$P/A/ckpt_step8300.pt=$P/A" "C_price20=$P/C/ckpt_step8300.pt=$P/C" > $HERE/shapes_8300_AC.log 2>&1
echo done > $P/AC_done

# the second pair is another hour of load: not on a battery below half
if pmset -g batt | grep -q "Battery Power" && [ "$(pmset -g batt | grep -o '[0-9]*%' | tr -d '%')" -lt 50 ]; then
  echo "battery low: price 5 and law only not run" > $P/second_pair_skipped; exit 0
fi
$HERE/run_arm.sh B 3 100 ${=Q} ${=DR} model.depth_drain_price_Pa=5.0 &
$HERE/run_arm.sh D 3 100 ${=Q} ${=DR} model.depth_drain_price_Pa=0.0 &
wait
cd $REPO
OMP_NUM_THREADS=6 .venv/bin/python $HERE/probe_shapes.py $HERE/shapes_8300.pkl $P/C/ckpt_step8100.pt \
  "start=$G=$P/start" "A_old=$P/A/ckpt_step8300.pt=$P/A" "D_price0=$P/D/ckpt_step8300.pt=$P/D" \
  "B_price5=$P/B/ckpt_step8300.pt=$P/B" "C_price20=$P/C/ckpt_step8300.pt=$P/C" > $HERE/shapes_8300.log 2>&1
OMP_NUM_THREADS=6 .venv/bin/python $HERE/probe_eval.py $HERE/eval_8300.json $P/C/ckpt_step8100.pt \
  "start=$G=$P/start" "A_old=$P/A/ckpt_step8300.pt=$P/A" "D_price0=$P/D/ckpt_step8300.pt=$P/D" \
  "B_price5=$P/B/ckpt_step8300.pt=$P/B" "C_price20=$P/C/ckpt_step8300.pt=$P/C" > $HERE/eval_8300.log 2>&1
echo done > $P/all_done

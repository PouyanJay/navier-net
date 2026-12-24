#!/bin/zsh
# Arms F and G: arm E (tolerance 5 um, price 20) with the price eased by the turnaround the outline forces,
# model.depth_drain_ease = 1 and 3. Same start, seed and quarter of the sample points, 300 steps.
# Then their outlines (before and after the drain at 5 um) and their scores.
HERE=${0:A:h}; P=$HERE/probe; REPO=.
Q="training.n_coll=4864 training.n_bc=816"
DR="model.depth_drain=true model.depth_drain_tolerance_um=5.0 model.depth_drain_price_Pa=20.0"
$HERE/run_arm.sh F 3 100 ${=Q} ${=DR} model.depth_drain_ease=1.0 &
$HERE/run_arm.sh G 3 100 ${=Q} ${=DR} model.depth_drain_ease=3.0 &
wait
cd $REPO
TOL_UM=5 OMP_NUM_THREADS=8 .venv/bin/python $HERE/probe_shapes.py $HERE/shapes_8300_FG_tol5.pkl $P/C/ckpt_step8100.pt \
  "F_ease1=$P/F/ckpt_step8300.pt=$P/F" "G_ease3=$P/G/ckpt_step8300.pt=$P/G" > $HERE/shapes_8300_FG_tol5.log 2>&1
OMP_NUM_THREADS=8 .venv/bin/python $HERE/probe_eval.py $HERE/eval_8300_FG.json $P/C/ckpt_step8100.pt \
  "F_ease1=$P/F/ckpt_step8300.pt=$P/F" "G_ease3=$P/G/ckpt_step8300.pt=$P/G" > $HERE/eval_8300_FG.log 2>&1
echo done > $P/FG_done

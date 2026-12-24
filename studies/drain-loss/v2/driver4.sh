#!/bin/zsh
# Arm E: the new loss at price 20 with the shape tolerance at 5 um (arm C has 10 um). Same start, seed and
# quarter of the sample points as the other arms, 300 steps. Then its outlines at both tolerances and its scores.
HERE=${0:A:h}; P=$HERE/probe; REPO=.
Q="training.n_coll=4864 training.n_bc=816"
$HERE/run_arm.sh E 3 100 ${=Q} model.depth_drain=true model.depth_drain_tolerance_um=5.0 model.depth_drain_price_Pa=20.0
cd $REPO
for T in 5 10; do
  TOL_UM=$T OMP_NUM_THREADS=8 .venv/bin/python $HERE/probe_shapes.py $HERE/shapes_8300_E_tol$T.pkl $P/C/ckpt_step8100.pt \
    "E_tol5_price20=$P/E/ckpt_step8300.pt=$P/E" > $HERE/shapes_8300_E_tol$T.log 2>&1
done
OMP_NUM_THREADS=8 .venv/bin/python $HERE/probe_eval.py $HERE/eval_8300_E.json $P/C/ckpt_step8100.pt \
  "E_tol5_price20=$P/E/ckpt_step8300.pt=$P/E" > $HERE/eval_8300_E.log 2>&1
echo done > $P/E_done

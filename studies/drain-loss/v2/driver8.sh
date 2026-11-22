#!/bin/zsh
# Arm K: arm F again (tolerance 5 um, price 20, easing 1, fixed 15 mL/h) on the speed-up code,
# with training.instant_grid=2048. Same start, seed and quarter of the sample points, 300 steps.
# Scored against arm F (old code, fresh instants): the two should agree within the noise of a short test.
HERE=${0:A:h}; P=$HERE/probe; REPO=.
Q="training.n_coll=4864 training.n_bc=816"
DR="model.depth_drain=true model.depth_drain_tolerance_um=5.0 model.depth_drain_price_Pa=20.0 model.depth_drain_ease=1.0"
date > $P/K_start
$HERE/run_arm.sh K 3 100 ${=Q} ${=DR} training.instant_grid=2048
date > $P/K_trained
cd $REPO
ARMS=("F_ease1=$P/F/ckpt_step8300.pt=$P/F" "K_grid=$P/K/ckpt_step8300.pt=$P/K")
TOL_UM=5 OMP_NUM_THREADS=5 .venv/bin/python $HERE/probe_shapes.py $HERE/shapes_8300_K_tol5.pkl $P/C/ckpt_step8100.pt "${ARMS[@]}" > $HERE/shapes_8300_K_tol5.log 2>&1 &
OMP_NUM_THREADS=5 .venv/bin/python $HERE/probe_eval.py $HERE/eval_8300_K.json $P/C/ckpt_step8100.pt "${ARMS[@]}" > $HERE/eval_8300_K.log 2>&1 &
wait
echo done > $P/K_done

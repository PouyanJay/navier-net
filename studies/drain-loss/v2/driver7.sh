#!/bin/zsh
# Arm J: arm F (tolerance 5 um, price 20, easing 1) with the inflow free in time between
# 14 and 16 mL/h (multiples 0.9333 to 1.0667 of 15). The easing reads the learned inflow.
# Same start (ghost10's step 8,000), seed and quarter of the sample points, 300 steps.
HERE=${0:A:h}; P=$HERE/probe; REPO=.
Q="training.n_coll=4864 training.n_bc=816"
DR="model.depth_drain=true model.depth_drain_tolerance_um=5.0 model.depth_drain_price_Pa=20.0 model.depth_drain_ease=1.0"
IN="model.unsteady_inflow=true model.unsteady_inflow_min=0.93333 model.unsteady_inflow_max=1.06667"
$HERE/run_arm.sh J 3 100 ${=Q} ${=DR} ${=IN}
cd $REPO
ARMS=("F_ease1=$P/F/ckpt_step8300.pt=$P/F" "J_band=$P/J/ckpt_step8300.pt=$P/J")
TOL_UM=5 OMP_NUM_THREADS=5 .venv/bin/python $HERE/probe_shapes.py $HERE/shapes_8300_J_tol5.pkl $P/C/ckpt_step8100.pt "${ARMS[@]}" > $HERE/shapes_8300_J_tol5.log 2>&1 &
OMP_NUM_THREADS=5 .venv/bin/python $HERE/probe_eval.py $HERE/eval_8300_J.json $P/C/ckpt_step8100.pt "${ARMS[@]}" > $HERE/eval_8300_J.log 2>&1 &
wait
echo done > $P/J_done

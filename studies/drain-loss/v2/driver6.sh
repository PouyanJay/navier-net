#!/bin/zsh
# Arms H and I: arm F (tolerance 5 um, price 20, easing 1) plus the head law,
# model.depth_head_share = 1 (no constant) and 0.5. Same start (ghost10's step 8,000),
# seed and quarter of the sample points, 300 steps. Then outlines and scores, with arm F alongside.
HERE=${0:A:h}; P=$HERE/probe; REPO=.
Q="training.n_coll=4864 training.n_bc=816"
DR="model.depth_drain=true model.depth_drain_tolerance_um=5.0 model.depth_drain_price_Pa=20.0 model.depth_drain_ease=1.0"
$HERE/run_arm.sh H 3 100 ${=Q} ${=DR} model.depth_head_share=1.0 &
$HERE/run_arm.sh I 3 100 ${=Q} ${=DR} model.depth_head_share=0.5 &
wait
cd $REPO
ARMS=("F_ease1=$P/F/ckpt_step8300.pt=$P/F" "H_head1=$P/H/ckpt_step8300.pt=$P/H" "I_head05=$P/I/ckpt_step8300.pt=$P/I")
TOL_UM=5 OMP_NUM_THREADS=5 .venv/bin/python $HERE/probe_shapes.py $HERE/shapes_8300_HI_tol5.pkl $P/C/ckpt_step8100.pt "${ARMS[@]}" > $HERE/shapes_8300_HI_tol5.log 2>&1 &
OMP_NUM_THREADS=5 .venv/bin/python $HERE/probe_eval.py $HERE/eval_8300_HI.json $P/C/ckpt_step8100.pt "${ARMS[@]}" > $HERE/eval_8300_HI.log 2>&1 &
wait
echo done > $P/HI_done

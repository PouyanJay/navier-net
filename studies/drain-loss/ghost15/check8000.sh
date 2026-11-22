#!/bin/zsh
# The step-8,000 check of ghost15-15-s0, run once part 2 has stopped at step 8,000.
# 1. keeps a copy of the save on the volume and downloads it with the run's config;
# 2. scores it next to ghost14 at step 10,000 and 12,000 (shapes from the 2D forces, drain in Pa,
#    momentum), at the 5 um tolerance;
# 3. draws ghost14 final against ghost15 (nothing drained) and ghost15 alone (2D against drained),
#    frames 1 to 10;
# 4. reads off the learned inflow at each frame.
set -e
HERE=${0:A:h}; DL=${HERE:h}; V2=$DL/v2; REPO=.
RUN=ghost15-15-s0; OUT=$HERE/step8000
mkdir -p $OUT
cd $OUT
modal volume cp navier-net-outputs $RUN/checkpoints/ckpt.pt $RUN/ckpt_step8000.pt
modal volume get navier-net-outputs $RUN/ckpt_step8000.pt ckpt_step8000.pt --force
modal volume get navier-net-outputs $RUN/.hydra . --force
cd $REPO
DONE=$(.venv/bin/python -c "import torch;print(torch.load('$OUT/ckpt_step8000.pt',map_location='cpu',weights_only=False)['state']['done'])")
[ "$DONE" = 8000 ] || { echo "the save is at step $DONE, not 8000"; exit 1; }
ARMS=("ghost14_10k=$DL/ghost14_mid/ckpt_step10000.pt=$DL/ghost14_mid"
      "ghost14_12k=$DL/ghost14_final/ckpt_step12000.pt=$DL/ghost14_mid"
      "ghost15_8k=$OUT/ckpt_step8000.pt=$OUT")
TOL_UM=5 OMP_NUM_THREADS=5 .venv/bin/python $V2/probe_shapes.py $OUT/shapes_tol5.pkl $DL/ghost14_mid/ckpt_step10000.pt "${ARMS[@]}" > $OUT/shapes_tol5.log 2>&1 &
OMP_NUM_THREADS=5 .venv/bin/python $V2/probe_eval.py $OUT/eval.json $DL/ghost14_mid/ckpt_step10000.pt "${ARMS[@]}" > $OUT/eval.log 2>&1 &
wait
OMP_NUM_THREADS=8 .venv/bin/python $HERE/inflow_curve.py $OUT/ckpt_step8000.pt $OUT $OUT/inflow.json > $OUT/inflow.log 2>&1
FRAMES=10 .venv/bin/python $V2/probe_fig.py $OUT/shapes_tol5.pkl $OUT/ghost14_vs_ghost15_8000_f1to10.png \
  ghost14_12k "ghost14, step 12,000 (fixed 15 mL/h)" ghost15_8k "ghost15, step 8,000 (14 to 16 mL/h)" \
  "Bubble from the 2D edge forces, nothing drained" "ghost14 final against ghost15 at step 8,000"
FRAMES=10 .venv/bin/python $V2/probe_fig.py $OUT/shapes_tol5.pkl $OUT/ghost15_8000_force_balance_f1to10.png \
  ghost15_8k:none "ghost15, 2D forces alone" ghost15_8k:drain "ghost15, drained part taken out" \
  "ghost15 at step 8,000: force balance that shapes the bubble"
grep -v -i warn $OUT/shapes_tol5.log $OUT/eval.log $OUT/inflow.log
echo "check done: $OUT"

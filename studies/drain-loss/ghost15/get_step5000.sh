#!/bin/zsh
# After part 1: keep the step-5,000 save on the volume, download it, and fit the root law to it
# the way part 2 will, next to the law ghost14 held (fitted on ghost10's step 8,000).
set -e
HERE=${0:A:h}; REPO=.; RUN=ghost15-15-s0
mkdir -p $HERE/step5000 && cd $HERE/step5000
modal volume cp navier-net-outputs $RUN/checkpoints/ckpt.pt $RUN/ckpt_step5000.pt
modal volume get navier-net-outputs $RUN/ckpt_step5000.pt ckpt_step5000.pt --force
modal volume get navier-net-outputs $RUN/.hydra . --force
cd $REPO
OMP_NUM_THREADS=8 .venv/bin/python $HERE/inflow_curve.py $HERE/step5000/ckpt_step5000.pt $HERE/step5000 $HERE/step5000/inflow.json 2>&1 | grep -v -i warn
OMP_NUM_THREADS=8 .venv/bin/python $HERE/root_law_check.py $HERE/step5000/ckpt_step5000.pt 2>&1 | grep -v -i warn | tee $HERE/step5000/root_law_check.log

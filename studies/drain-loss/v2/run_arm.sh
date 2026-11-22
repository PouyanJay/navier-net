#!/bin/zsh
# usage: run_arm.sh <arm name> <chunks> <steps per chunk> [extra overrides...]
# Continues ghost10's step-8000 save in <chunks> chunks, keeping a copy of the save after each.
REPO=.
HERE=${0:A:h}
ARM=$1; CHUNKS=$2; STEPS=$3; shift 3
D=$HERE/probe/$ARM
mkdir -p $D/checkpoints
[ -f $D/checkpoints/ckpt.pt ] || cp $REPO/outputs/ghost10-15-s0/checkpoints/ckpt.pt $D/checkpoints/ckpt.pt
cd $REPO
for c in $(seq 1 $CHUNKS); do
  OMP_NUM_THREADS=${ARM_THREADS:-2} .venv/bin/naviernet dataset=Series-1-w300 model=trusted training=trusted training.seed=0 \
    $(cat $HERE/base_overrides.txt) "$@" training.steps=$STEPS training.log_every=20 training.device=cpu \
    paths.output_dir=$D run_name=v2-probe-$ARM stage=train >> $D/train.log 2>&1 || { echo "chunk $c failed" >> $D/train.log; exit 1; }
  DONE=$(.venv/bin/python -c "import torch;print(torch.load('$D/checkpoints/ckpt.pt',map_location='cpu',weights_only=False)['state']['done'])")
  cp $D/checkpoints/ckpt.pt $D/ckpt_step$DONE.pt
  echo "snapshot $DONE" >> $D/train.log
done
echo "arm done" >> $D/train.log

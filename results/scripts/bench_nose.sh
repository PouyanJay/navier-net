#!/bin/zsh
# Nose-shape T6 bench: fresh rooted-recipe baselines vs the freed nose, 3 seeds
# each, plus the physics-only arm (does the 0.944 curvature demand drive a free
# nose WITHOUT supervision -- the probe cap_freedom never got) and the
# halved-supervision arm.
#
# Control = the ROOTED recipe (nucleation_root + root_supervision -- the merged
# winner, PR #53): the honest contemporaneous baseline, re-measured fresh (the
# stale-baseline rule). Attachment/receding stay OFF in every arm: they benched
# outcome-neutral, and leaving them out keeps the nose attribution clean.
set -u
cd ~/Developer/personal/naviernet-nose-bench
export PYTHONPATH=~/Developer/personal/naviernet-nose-bench/src
export OMP_NUM_THREADS=3
BIN=../naviernet/.venv/bin/naviernet

RECIPE=(dataset=Series-1 model=stage_b training=stage_b
  model.hidden=112 model.layers=6 model.fourier_feats=80
  'model.fields=[phi,u,v,s,T,p]'
  model.per_field.p.hidden=149 model.per_field.p.layers=8
  model.per_field.T.hidden=149 model.per_field.T.layers=8
  model.front_geometry=true model.sharp_interface=true
  training.steps=3000 training.lr=0.002 training.lr_halflife=800
  training.n_data=3072 training.n_coll=3072 training.n_bc=512
  training.collocation_time_bins=8 training.holdout_frame=-1
  training.val_fraction=0.1 training.val_strategy=tail
  training.rebalance_every=1500 training.curriculum_steps=0
  training.stage_b_warmup_steps=1500 training.causal_weighting=true
  training.log_every=1000
  model.nucleation_root=true training.root_supervision=true)

FEATURE=(model.nose_shape=true training.nose_supervision=true)
PHYS=(model.nose_shape=true)  # the DOF with NO channel: the jump's own drive
HALF=("${FEATURE[@]}" training.nose_sdf_weight=5.0 training.nose_bluntness_weight=12.5)

run() {
  local name=$1 seed=$2
  shift 2
  echo "[bench] $name starting: $(date)"
  $BIN stage=train run_name=$name "${RECIPE[@]}" training.seed=$seed "$@" > logs_$name.txt 2>&1 \
    && $BIN stage=evaluate run_name=$name "${RECIPE[@]}" training.seed=$seed "$@" >> logs_$name.txt 2>&1
  echo "[bench] $name done ($?): $(date)"
}

# Batch A: one of each core arm first, so a systematic failure shows early.
run nose-bench-ctrl-s0 0 &
run nose-bench-full-s0 0 "${FEATURE[@]}" &
run nose-bench-phys-s0 0 "${PHYS[@]}" &
wait
# Batch B
run nose-bench-ctrl-s1 1 &
run nose-bench-full-s1 1 "${FEATURE[@]}" &
run nose-bench-phys-s1 1 "${PHYS[@]}" &
wait
# Batch C
run nose-bench-ctrl-s2 2 &
run nose-bench-full-s2 2 "${FEATURE[@]}" &
run nose-bench-half-s0 0 "${HALF[@]}" &
wait
# Batch D
run nose-bench-half-s1 1 "${HALF[@]}" &
wait
echo "[bench] ALL DONE: $(date)"

#!/bin/zsh
# Copies ghost15-15-s0's ckpt.pt on the volume to ckpt_step<N>.pt each time the log shows a new save.
HERE=${0:A:h}; L=$HERE/to12k_modal.log; seen=""
while ! grep -qE "downloaded|a seed failed|Traceback" $L; do
  for n in $(grep -oE "checkpoint written .*\(([0-9]+) steps total\)" $L | grep -oE "[0-9]+ steps" | grep -oE "[0-9]+"); do
    case " $seen " in *" $n "*) ;; *) modal volume cp navier-net-outputs ghost15-15-s0/checkpoints/ckpt.pt ghost15-15-s0/ckpt_step$n.pt >/dev/null 2>&1 && echo "kept step $n"; seen="$seen $n";; esac
  done
  sleep 20
done
grep -E "downloaded|a seed failed|Traceback" $L | cut -c1-200

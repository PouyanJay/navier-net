#!/bin/zsh
# Two arms at a time (each holds about 8 GB): old loss and price 5 Pa first, then law only and price 20 Pa.
HERE=${0:A:h}
Q="training.n_coll=4864 training.n_bc=816"
DR="model.depth_drain=true model.depth_drain_tolerance_um=10.0"
$HERE/run_arm.sh A 3 100 ${=Q} &
$HERE/run_arm.sh B 3 100 ${=Q} ${=DR} model.depth_drain_price_Pa=5.0 &
wait
$HERE/run_arm.sh D 3 100 ${=Q} ${=DR} model.depth_drain_price_Pa=0.0 &
$HERE/run_arm.sh C 3 100 ${=Q} ${=DR} model.depth_drain_price_Pa=20.0 &
wait
echo "all arms done"

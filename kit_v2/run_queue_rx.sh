#!/bin/bash
cd "$HOME/abo_replication/kit_v2"
mkdir -p runs_rx
for m in lenz ax sobol random; do for r in suzuki heck buchwald grignard; do for s in 0 1 2 3 4 5 6 7 8 9; do echo "$m $r $s"; done; done; done | xargs -P 12 -L 1 bash -c 'OMP_NUM_THREADS=1 "$HOME/abo_replication/env/bin/python" -W ignore rx.py "$0" "$1" "$2" runs_rx > "runs_rx/log_$0_$1_$2.txt" 2>&1'
echo QUEUE_DONE

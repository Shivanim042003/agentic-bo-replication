#!/bin/sh
# Ax bi-objective baseline queue: longest jobs first, 12 at a time, 1 thread each. Results in runs_ax/.
cd "$HOME/abo_replication/kit_v2" || exit 1
export PATH="$HOME/abo_replication/env/bin:$PATH" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p runs_ax
{
  for s in 0 1 2 3 4; do echo "8 120 $s"; done
  for s in 0 1 2 3 4 5 6 7 8 9; do echo "6 80 $s"; done
  for s in 0 1 2 3 4 5 6 7 8 9; do echo "4 60 $s"; done
  for s in 0 1 2 3 4 5 6 7 8 9; do echo "2 40 $s"; done
  for s in 5 6 7 8 9; do echo "8 120 $s"; done
} > runs_ax/queue.txt
xargs -P 12 -I{} sh -c 'set -- {}; python ax_bo.py $1 $2 $3 runs_ax > runs_ax/log_d$1_s$3.txt 2>&1' < runs_ax/queue.txt

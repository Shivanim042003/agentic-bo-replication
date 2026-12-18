#!/bin/bash
cd "$HOME/abo_replication"
for p in ackley20 ackley10 hartmann6 branin; do for s in 0 1 2 3 4 5 6 7 8 9; do echo "$p $s"; done; done | xargs -P 12 -L 1 bash -c '"$HOME/abo_replication/env/bin/python" -W ignore src_prior/run_lenz_auto.py "$0" "$1" > "logs_prior/log_$0_$1.txt" 2>&1'
echo QUEUE_DONE

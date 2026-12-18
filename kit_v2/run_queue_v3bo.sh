#!/bin/bash
cd "$HOME/abo_replication/kit_v2"
mkdir -p runs_v3_bo
for cfg in "8 120" "6 80" "4 60" "2 40"; do set -- $cfg; for s in 0 1 2 3 4 5 6 7 8 9; do echo "$s $1 $2"; done; done | xargs -P 12 -L 1 bash -c 'OMP_NUM_THREADS=1 "$HOME/abo_replication/env/bin/python" -W ignore run_autopilot_v3.py gp_bo "$0" "$1" "$2" runs_v3_bo > "runs_v3_bo/log_d$1_s$0.txt" 2>&1'
echo QUEUE_DONE

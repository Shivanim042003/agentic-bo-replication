#!/bin/bash
cd "$HOME/abo_replication/src_prior"
export AGENT_MODEL="$HOME/abo_replication/models/qwen2.5-14b-instruct" RUN_TAG=pr MAX_NEW=800 HIST_WINDOW=12
mkdir -p ../logs_prior ../results_prior ../scratch_prior
for s in 0 1 2; do for r in suzuki heck buchwald grignard; do
  [ -f "../results_prior/agentpr_rx_${r}_seed${s}.json" ] && continue
  "$HOME/abo_replication/env/bin/python" run_agent.py rx_$r $s 700 > "../logs_prior/agent_rx_${r}_${s}.txt" 2>&1 || { echo "FAILED rx_$r seed $s"; break 2; }
done; done
echo AGENT_QUEUE_DONE

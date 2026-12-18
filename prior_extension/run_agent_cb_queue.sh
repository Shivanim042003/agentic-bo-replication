#!/bin/bash
cd "$HOME/abo_replication/src_cb"
export AGENT_MODEL="$HOME/abo_replication/models/qwen2.5-14b-instruct" RUN_TAG=cb MAX_NEW=800 HIST_WINDOW=12 SYS_FILE=SYSTEM_CB.md REF_FILE=LENZ_REF_CB.md
mkdir -p ../logs_prior ../results_prior ../scratch_prior
for s in 0 1 2; do for p in gp_bo2 cons_hartmann6 gp_bo4 gp_bo6 gp_bo8; do
  [ -f "../results_prior/agentcb_${p}_seed${s}.json" ] && continue
  "$HOME/abo_replication/env/bin/python" run_agent.py $p $s 700 > "../logs_prior/agent_cb_${p}_${s}.txt" 2>&1 || { echo "FAILED $p seed $s"; break 2; }
done; done
echo CB_QUEUE_DONE
